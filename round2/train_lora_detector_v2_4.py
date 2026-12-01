#!/usr/bin/env python3
"""v2.4 Detector Training & Benchmark: 158d 64-PC Uncapped Head + Full-1280d ESM-2 L16-32 (q,k,v) LoRA.

Motivation (from v2.3 Causal Ablation & Checkpoint Forensics):
  In v2.3, removing `FoldTokenPreprocessor`'s 64-PC whitener (`d_in: 158 -> 2588`) allowed `in_proj`
  (`331k` weights) to memorize fold-idiosyncratic tail directions (`70.1%` cross-fold subspace drift),
  piling ~5% of held-out naturals up against `LayerNorm(128)`'s `+7.95` Cauchy-Schwarz logit wall and
  starving Stage-B LoRA of BCE gradients (`r(full1280, lora) = 0.996`).

v2.4 Design:
  1. Keeps the exact fold-local `158d` representation (`DiffFoldTokenPreprocessor`: 64 whitened natural
     PCs of L24 & L33 + rotation-invariant quadratic off-manifold norms `off24/off33` + 28 `lm_head`/step
     scalars), while LoRA adapters inside ESM-2 `L16..32` (`q_proj, k_proj, v_proj`, leaving `out_proj`
     and `L33` + `lm_head` in ESM-2's native frame) attend over ALL 1,280 dimensions across residue pairs.
  2. `UncappedPerTokenDetector`: Replaces the post-projection `LayerNorm(128)` ceiling with a Pre-LN
     bottleneck + monotone quantile skip (`q_skip: Linear(7 -> 1)`), eliminating the `+7.95` logit wall.
  3. `compute_v24_tail_loss`: Combines label-smoothed BCE (`eps=0.02`) with a microbatch-invariant
     running-quantile (`q98.5` natural ring buffer) asymmetric tail-margin loss that directly optimizes
     `TPR @ 1% FPR` — pushing hard evaders (`PoET-2`, `EvoDiff`, `Dayhoff`) above `q98.5(nat) + margin`
     while suppressing natural right-tail spikes.
  4. Evaluates 8 modes head-to-head on the exact same leak-free Wave-5.5 `Pos+Neg` OOB split:
       - `trim`, `v21_fused`, `v22_posneg_scr` (exact v2.2 champion baseline)
       - `v24_head16_frozen` (16-epoch uncapped 158d head + tail loss on frozen ESM-2)
       - `v24_head5_init` (5-epoch unsaturated 158d warm-start head, exact `lora_B=0` init)
       - `lora_158d_frzhead` (`v24_head5_init` 100% frozen + L16-32 `q,k,v` LoRA on full 1280d)
       - `lora_158d_joint` (gentle 158d token-head co-tuning (`global_proj` frozen) + L16-32 `q,k,v` LoRA)
       - `lora_158d_wise` (WiSE-FT 0.5 weight-space interpolation between `v24_head5_init` & `lora_158d_joint`)
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import gc
import hashlib
import io as _io
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR, parse_fasta  # noqa: E402
from construct_normalizer import strip_construct_tags  # noqa: E402
from train_lora_detector_v2_3 import (  # noqa: E402
    LoRALinear,
    _cast_esm_backbone_cuda,
    _default_esm_loader,
    extract_lora_state_dict,
    inject_esm2_lora,
    load_lora_state_dict,
    patch_esm2_sdpa,
    set_lora_scale_mult,
    set_lora_train_mode,
)

D_EMB = base.D_EMB
D_TOK = base.D_TOK  # 158
AA_TO_ID = base.AA_TO_ID
SEED = base.SEED
L_MAX_TRIM = base.L_MAX_TRIM
ROPE_BUF_N = base.ROPE_BUF_N
ROPE_BUF_C = base.ROPE_BUF_C

V24_MODES: Tuple[str, ...] = (
    "trim",
    "v21_fused",
    "v22_posneg_scr",
    "v24_head16_frozen",
    "v24_head5_init",
    "lora_158d_frzhead",
    "lora_158d_joint",
    "lora_158d_wise",
)


# =============================================================================
# 1. Differentiable 158d `DiffFoldTokenPreprocessor` & `UncappedPerTokenDetector`
# =============================================================================

class DiffFoldTokenPreprocessor(nn.Module):
    """Batched, `NaN`-safe differentiable twin of `base.FoldTokenPreprocessor` (`d_tok = 158`).

    All fold-local statistics (`mu_24, mu_33, M24, W24, SD24, M33, W33, SD33, mu_f158, emb_mean, emb_std`)
    are registered as frozen buffers copied directly from `FoldTokenPreprocessor`, guaranteeing:
      - Zero test-fold or cross-sequence leakage
      - Exact parity (`< 5e-3`) with cached `union_tok` at `lora_B = 0`
      - Clean autograd flow through `proj24/33` (64 whitened PCs), `off24/33` (quadratic L2 residual norm
        over the 1,216 orthogonal dimensions), `lp20` / surprise scalars, and trajectory cosines/steps.
    """

    def __init__(self, n_pcs: int = 64, d_emb: int = D_EMB, d_tok: int = D_TOK, rank_tau: float = 12.0):
        super().__init__()
        self.n_pcs = n_pcs
        self.d_emb = d_emb
        self.d_tok = d_tok
        self.rank_tau = float(rank_tau)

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

    @classmethod
    def from_fold_preprocessor(cls, prep: base.FoldTokenPreprocessor) -> "DiffFoldTokenPreprocessor":
        inst = cls(n_pcs=prep.n_pcs, d_emb=prep.d_emb, d_tok=prep.d_tok)
        inst.load_state_dict({k: v.detach().clone() for k, v in prep.state_dict().items()}, strict=True)
        return inst

    def forward(
        self,
        t24: torch.Tensor,
        t33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Transform `(B, L, 1280)` states + `(B, L, 20)` log-probs -> `(x_tok: (B, L, 158), x_glob: (B, 1280))`."""
        eps = 1e-8
        mask_f = mask.unsqueeze(-1).float()
        t24_f = t24.float()
        t33_f = t33.float()
        lp20_f = lp20.float()
        p20 = torch.exp(lp20_f)

        c24 = t24_f - self.mu_24[aa_ids]
        c33 = t33_f - self.mu_33[aa_ids]

        c24_m = c24 - self.M24
        proj24 = (c24_m @ self.W24) / self.SD24
        recon24 = (proj24 * self.SD24) @ self.W24.T
        off24 = torch.sqrt(torch.sum((c24_m - recon24) ** 2, dim=-1, keepdim=True) + eps) / 20.0

        c33_m = c33 - self.M33
        proj33 = (c33_m @ self.W33) / self.SD33
        recon33 = (proj33 * self.SD33) @ self.W33.T
        off33 = torch.sqrt(torch.sum((c33_m - recon33) ** 2, dim=-1, keepdim=True) + eps) / 20.0

        norm24_raw = torch.sqrt(torch.sum(c24 ** 2, dim=-1, keepdim=True) + eps)
        norm33_raw = torch.sqrt(torch.sum(c33 ** 2, dim=-1, keepdim=True) + eps)
        norm24 = norm24_raw / 25.0
        norm33 = norm33_raw / 25.0
        cos24_33 = torch.sum(c24 * c33, dim=-1, keepdim=True) / (norm24_raw * norm33_raw)

        B, L, _ = t24_f.shape
        if L > 1:
            step = torch.sqrt(torch.sum((c33[:, 1:] - c33[:, :-1]) ** 2, dim=-1, keepdim=True) + eps) / 25.0
            valid_pair = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).float()
            step_clean = step * valid_pair
            delta33 = torch.cat([step_clean[:, :1], step_clean], dim=1)
        else:
            delta33 = torch.zeros((B, L, 1), device=t24_f.device, dtype=torch.float32)

        act_lp = lp20_f.gather(-1, aa_ids.unsqueeze(-1))
        max_lp = lp20_f.max(dim=-1, keepdim=True).values
        margin_lp = act_lp - max_lp
        ent_lp = -torch.sum(p20 * lp20_f, dim=-1, keepdim=True)
        # Straight-through smooth rank indicator: exact `(lp20 > act_lp)` forward parity with
        # `FoldTokenPreprocessor`, plus smooth `not_self * sigmoid(tau * (lp20 - act_lp))` backward gradient!
        hard_gt = (lp20_f > act_lp).to(dtype=lp20_f.dtype)
        not_self = 1.0 - F.one_hot(aa_ids, num_classes=20).to(dtype=lp20_f.dtype)
        soft_gt = not_self * torch.sigmoid((lp20_f - act_lp) * self.rank_tau)
        step_ind = hard_gt + (soft_gt - soft_gt.detach())
        rank_mass = torch.sum(p20 * step_ind, dim=-1, keepdim=True)

        f_tok = torch.cat(
            [
                proj24,
                proj33,
                lp20_f / 5.0,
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
        x_tok = (f_tok - self.mu_f158[aa_ids]) * mask_f
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        emb_trim = (t33_f * mask_f).sum(dim=1) / lengths
        x_global = (emb_trim - self.emb_mean) / self.emb_std
        return x_tok, x_global


class UncappedPerTokenDetector(nn.Module):
    """`158d` Per-Token Detector without the post-bottleneck `LayerNorm` `+7.95` Cauchy-Schwarz ceiling.

    Uses a Pre-LayerNorm bottleneck (`LayerNorm(583) -> Linear(583, 128) -> GELU -> Dropout -> Linear(128, 1)`)
    plus a direct linear residual skip `q_skip: Linear(7 -> 1)` from the 7 scale-invariant token-logit
    distributional quantiles (`s_mean, s_std, top_hi, top_mid, bot_hi, bot_mid, frac_pos`), so stronger
    per-token evidence maps monotonically to higher sequence logits without right-tail pile-up.
    """

    def __init__(
        self,
        d_in: int = D_TOK,
        d_global: int = D_EMB,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.25,
        global_drop_prob: float = 0.50,
    ):
        super().__init__()
        self.d_in = d_in
        self.d_global = d_global
        self.d_model = d_model
        self.n_heads = n_heads
        self.global_drop_prob = float(global_drop_prob)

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
        cat_dim = n_heads * d_model + 7 + g_dim

        self.pre_bn_norm = nn.LayerNorm(cat_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(cat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_head = nn.Linear(d_model, 1)
        self.q_skip = nn.Linear(7, 1)

    def token_parameter_list(self, include_global_proj: bool = False) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not include_global_proj and name.startswith("global_proj."):
                continue
            out.append(p)
        return out

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

        cat_in = self.pre_bn_norm(torch.cat(parts, dim=-1))
        h_seq = self.bottleneck(cat_in)
        s_seq = self.seq_head(h_seq).squeeze(-1) + 0.35 * self.q_skip(q_feats).squeeze(-1)
        return s_seq, h_seq, s_tok


# =============================================================================
# 2. Microbatch-Invariant 1% FPR Tail-Margin + Label-Smoothed BCE Loss
# =============================================================================

class RunningNatQuantileTracker:
    """Sliding ring-buffer tracker of natural training logits (`q98.5`), updated once per optimizer step.

    Makes the 1%-FPR tail-margin objective 100% invariant to `micro_batch_size` (`32` vs `256`), because
    every microbatch inside an accumulation window reads the exact same detached `tau_nat` scalar!
    """

    def __init__(self, maxlen: int = 1536, quantile: float = 0.985, init_tau: float = 2.0):
        self.buf: Deque[float] = collections.deque(maxlen=maxlen)
        self.quantile = float(quantile)
        self.tau: float = float(init_tau)
        self._pending: List[np.ndarray] = []

    def record_microbatch_detached(self, s_seq: torch.Tensor, y: torch.Tensor) -> None:
        nat_m = y < 0.5
        if bool(nat_m.any().item()):
            vals = s_seq.detach()[nat_m].float().cpu().numpy()
            self._pending.append(vals)

    def step_update(self) -> float:
        if self._pending:
            all_v = np.concatenate(self._pending)
            self._pending.clear()
            self.buf.extend(float(x) for x in all_v)
            if len(self.buf) >= 16:
                q_new = float(np.quantile(np.fromiter(self.buf, dtype=np.float32), self.quantile))
                # Smooth EMA blend (`0.7 * prev + 0.3 * empirical`) prevents step-to-step threshold jitter
                self.tau = 0.70 * self.tau + 0.30 * q_new
        return self.tau


def compute_v24_tail_loss(
    s_seq: torch.Tensor,
    s_tok_mean: torch.Tensor,
    y: torch.Tensor,
    tau_nat: float,
    sample_weights: Optional[torch.Tensor] = None,
    label_smooth: float = 0.02,
    tail_weight: float = 0.60,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
) -> torch.Tensor:
    """Combined calibrated BCE + asymmetric 1%-FPR tail-margin objective per example."""
    y_sm = float(label_smooth) + (1.0 - 2.0 * float(label_smooth)) * y
    loss_bce = F.binary_cross_entropy_with_logits(s_seq, y_sm, reduction="none") + 0.25 * (
        F.binary_cross_entropy_with_logits(s_tok_mean, y_sm, reduction="none")
    )

    if tail_weight > 0.0:
        # Synthetics (`y==1`): push above `tau_nat + syn_margin` with smooth slope-1 softplus
        syn_hinge = F.softplus(((float(tau_nat) + float(syn_margin)) - s_seq) * 1.5) / 1.5
        # Naturals (`y==0`): penalize right-tail excursions above `tau_nat - nat_buf` by `nat_tail_mult`
        nat_hinge = F.softplus((s_seq - (float(tau_nat) - float(nat_buf))) * 2.0) / 2.0
        per_tail = y * syn_hinge + (1.0 - y) * (float(nat_tail_mult) * nat_hinge)
        per_ex = loss_bce + float(tail_weight) * per_tail
    else:
        per_ex = loss_bce

    if sample_weights is not None:
        return (per_ex * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)
    return per_ex.mean()


def train_v24_uncapped_head(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: torch.Tensor,
    labels: np.ndarray,
    train_slots: torch.Tensor,
    sample_weights: Optional[np.ndarray] = None,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    token_wd: float = 3e-2,
    global_wd: float = 8e-2,
    global_drop_prob: float = 0.50,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    seed: int = SEED,
) -> Tuple[UncappedPerTokenDetector, float]:
    """Train `UncappedPerTokenDetector` on cached `158d` fold tensors (`union_tok`) in seconds."""
    device = tok_feats.device
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    net = UncappedPerTokenDetector(
        d_in=tok_feats.size(-1),
        d_global=x_global.size(-1),
        d_model=128,
        n_heads=4,
        dropout=0.25,
        global_drop_prob=global_drop_prob,
    ).to(device)

    tok_params = net.token_parameter_list(include_global_proj=False)
    glob_params = list(net.global_proj.parameters()) if net.global_proj is not None else []
    param_groups = [{"params": tok_params, "lr": lr, "weight_decay": token_wd}]
    if glob_params:
        param_groups.append({"params": glob_params, "lr": lr * 0.5, "weight_decay": global_wd})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)

    N = len(train_slots)
    y_t = torch.tensor(labels, device=device, dtype=torch.float32)
    w_t = torch.tensor(sample_weights, device=device, dtype=torch.float32) if sample_weights is not None else None
    tracker = RunningNatQuantileTracker(maxlen=2048, quantile=0.985, init_tau=1.5)

    net.train()
    for _ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(N)).to(device=device, dtype=torch.long)
        for st in range(0, N, batch_size):
            sel = perm[st : st + batch_size]
            rows = train_slots[sel]
            bx = tok_feats[rows].float()
            bm = tok_mask[rows]
            bg = x_global[rows]
            by = y_t[sel]
            bw = w_t[sel] if w_t is not None else None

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
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tracker.step_update()
        sched.step()

    net.eval()
    return net, tracker.tau


# =============================================================================
# 3. Sharded Multi-GPU `RawTokenCache` Extraction (Zero 77 GB Disk Memmap!)
# =============================================================================

@torch.no_grad()
def fit_v24_fold_preprocessor_and_tensors(
    cache: base.RawTokenCache,
    nat_train_indices: np.ndarray,
    embs_trim_all: np.ndarray,
    train_all_indices: np.ndarray,
    target_indices: np.ndarray,
    device: str = "cuda",
) -> Tuple[base.FoldTokenPreprocessor, torch.Tensor, torch.Tensor]:
    """Leak-free fold-local 158d fitting inside `span(B)` (`B24 == B33 == B`), guaranteeing exact
    Euclidean Pythagoras parity (`< 5e-3` fp16) with `DiffFoldTokenPreprocessor` on raw 1280d ESM-2 states!
    """
    prep = base.FoldTokenPreprocessor(n_pcs=64, d_emb=D_EMB, d_tok=D_TOK).to(device)
    nat_tr_t = torch.tensor(nat_train_indices, dtype=torch.long)

    B24_g = cache.B24.to(device).float()  # (1280, K)
    B33_g = cache.B33.to(device).float()  # (1280, K)

    cnt_fold = cache.nat_aa_cnt[nat_tr_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu24_raw = (cache.nat_aa_sum24[nat_tr_t].sum(dim=0) / cnt_fold).to(device).float()
    mu33_raw = (cache.nat_aa_sum33[nat_tr_t].sum(dim=0) / cnt_fold).to(device).float()
    # Project fold AA means into `span(B)` (`B` already contains natural AA means so residual < 0.05%,
    # and exact containment eliminates all `<r_orth, mu_orth>` cross-terms in `off24/33`, `cos24_33`, `delta33`!)
    mu24_in_B = mu24_raw @ B24_g
    mu33_in_B = mu33_raw @ B33_g
    prep.mu_24.copy_(mu24_in_B @ B24_g.T)
    prep.mu_33.copy_(mu33_in_B @ B33_g.T)

    s24 = cache.nat_tok_sample24[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    s33 = cache.nat_tok_sample33[nat_tr_t].reshape(-1, D_EMB).to(device, non_blocking=True).float()
    saa = cache.nat_tok_sample_aa[nat_tr_t].reshape(-1).to(device, non_blocking=True).long()
    valid = saa >= 0
    u24 = (s24[valid] @ B24_g) - mu24_in_B[saa[valid]]  # (N_tok, K)
    u33 = (s33[valid] @ B33_g) - mu33_in_B[saa[valid]]  # (N_tok, K)

    def _fit_in_span_pca(U_tok: torch.Tensor, B_mat: torch.Tensor, n_comp: int = 64) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_u = U_tok.mean(dim=0)  # (K,)
        Uc = U_tok - mean_u.unsqueeze(0)
        K_dim = U_tok.size(1)
        cov = (Uc.T @ Uc) / max(1, Uc.size(0) - 1)
        evals, evecs = torch.linalg.eigh(cov)
        take = min(n_comp, K_dim)
        V_k = evecs[:, -take:].flip(1).contiguous()  # (K, take)
        var = evals[-take:].flip(0).clamp(min=0.0)
        W_full = B_mat @ V_k  # (1280, take), exact orthonormal columns in `span(B_mat)`!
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

    f158_sum = torch.zeros((20, D_TOK), device=device, dtype=torch.float64)
    f158_cnt = torch.zeros(20, device=device, dtype=torch.float64)
    for st_i in range(0, len(nat_train_indices), 512):
        f_b, aa_b, m_b = _chunk_f158(nat_train_indices[st_i : st_i + 512])
        flat_m = m_b.reshape(-1)
        f158_sum.index_add_(0, aa_b.reshape(-1)[flat_m], f_b.reshape(-1, D_TOK)[flat_m].double())
        f158_cnt.index_add_(0, aa_b.reshape(-1)[flat_m], torch.ones_like(aa_b.reshape(-1)[flat_m], dtype=torch.float64))

    mu_f158 = (f158_sum / f158_cnt.clamp(min=1.0).unsqueeze(1)).float()
    prep.mu_f158.copy_(mu_f158)

    n_tgt = len(target_indices)
    out_feats = torch.zeros((n_tgt, L_MAX_TRIM, D_TOK), device=device, dtype=torch.float16)
    out_mask = torch.zeros((n_tgt, L_MAX_TRIM), device=device, dtype=torch.bool)
    for st_i in range(0, n_tgt, 512):
        en_i = min(n_tgt, st_i + 512)
        f_b, aa_b, m_b = _chunk_f158(target_indices[st_i:en_i])
        f_b = torch.where(m_b.unsqueeze(-1), f_b - mu_f158[aa_b], torch.zeros_like(f_b))
        out_feats[st_i:en_i] = f_b.half()
        out_mask[st_i:en_i] = m_b

    return prep, out_feats, out_mask


@torch.no_grad()
def extract_v24_raw_cache(
    all_seqs: List[str],
    n_naturals: int,
    esm_loader_fn: Any = None,
    devices: Optional[Sequence[str]] = None,
    batch_size: int = 80,
    k_basis: int = 256,
    samples_per_nat: int = 20,
    trim_mode: str = "pre_esm",
    crop_jitter_prob: float = 0.35,
    indist_nat_indices: Optional[np.ndarray] = None,
    strip_tags: bool = True,
) -> Tuple[base.RawTokenCache, np.ndarray, List[Tuple[str, str, int]]]:
    """Extract `RawTokenCache` across multiple GPUs using SDPA FlashAttention with ZERO disk memmap."""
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

    # Pass 1: Extract natural AA sums & token samples across `devs` (`n_naturals` views, ~20s on 2 GPUs)
    print(f"[ESM-2 v2.4] Pass 1/2: Extracting {n_naturals} natural token statistics across {devs}...", flush=True)
    nat_aa_sum24 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_sum33 = torch.zeros((n_naturals, 20, D_EMB), dtype=torch.float32)
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample24 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample33 = torch.zeros((n_naturals, samples_per_nat, D_EMB), dtype=torch.float16)
    nat_tok_sample_aa = torch.full((n_naturals, samples_per_nat), -1, dtype=torch.int16)

    nat_order = np.argsort([len(view_specs[i][0]) for i in range(n_naturals)])[::-1]
    nat_shards = [nat_order[w::len(devs)] for w in range(len(devs))]

    models_per_worker: List[Tuple[nn.Module, Any, torch.Tensor, int, int]] = []
    for dev_s in devs:
        with load_lock:
            m_esm, alphabet = esm_loader_fn()
        m_esm.requires_grad_(False)
        m_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(m_esm), dev_s)
        bc = alphabet.get_batch_converter()
        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=dev_s, dtype=torch.long)
        last_layer = len(m_esm.layers)
        mid_layer = min(24, max(1, (last_layer * 24) // 33))
        models_per_worker.append((m_esm, bc, aa_tok_ids, mid_layer, last_layer))

    def _pass1_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        with torch.no_grad():
            m_esm, bc, _aa_tok_ids, mid_layer, last_layer = models_per_worker[w_idx]
            for b_st in range(0, len(idxs), batch_size):
                b_idx = idxs[b_st : b_st + batch_size]
                b_prep = [view_specs[int(i)] for i in b_idx]
                _, _, b_toks = bc([(f"n_{k}", s_esm) for k, (s_esm, _, _) in enumerate(b_prep)])
                b_toks = b_toks.to(dev_s)
                out = m_esm(b_toks, repr_layers=[mid_layer, last_layer], return_contacts=False)
                r24 = out["representations"][mid_layer].float()
                r33 = out["representations"][last_layer].float()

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

    bp24, bp33 = [], []
    for gi in basis_indices:
        n_v = int((nat_tok_sample_aa[gi] >= 0).sum().item())
        if n_v > 0:
            bp24.append(nat_tok_sample24[gi, : min(8, n_v)].float())
            bp33.append(nat_tok_sample33[gi, : min(8, n_v)].float())
    mat24 = torch.cat(bp24, dim=0).to(dev0)
    mat33 = torch.cat(bp33, dim=0).to(dev0)
    # Build a joint orthonormal basis `B_joint` (`B24 == B33`) spanning the InDist AA means AND top PCs
    # of both L24 and L33, so `<c24_B, r33_orth> == <c33_B, r24_orth> == 0` identically!
    b_idx_t = torch.tensor(basis_indices, dtype=torch.long)
    cnt_b = nat_aa_cnt[b_idx_t].sum(dim=0).clamp(min=1.0).unsqueeze(1)
    mu24_b = (nat_aa_sum24[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    mu33_b = (nat_aa_sum33[b_idx_t].sum(dim=0) / cnt_b).to(dev0)
    _, _, Vt24 = torch.linalg.svd(mat24 - mat24.mean(dim=0, keepdim=True), full_matrices=False)
    _, _, Vt33 = torch.linalg.svd(mat33 - mat33.mean(dim=0, keepdim=True), full_matrices=False)
    k_half = max(32, (k_basis - 40) // 2)
    cand_dirs = torch.cat([mu24_b, mu33_b, Vt24[:k_half], Vt33[:k_half]], dim=0).T.contiguous()  # (1280, <=k_basis)
    Q_joint, _ = torch.linalg.qr(cand_dirs, mode="reduced")
    k_eff = min(k_basis, Q_joint.size(1))
    B24_cpu = Q_joint[:, :k_eff].contiguous().cpu()
    B33_cpu = B24_cpu.clone()
    del bp24, bp33, mat24, mat33, Vt24, Vt33, cand_dirs, Q_joint

    # Pass 2: Stream all `N_tot` views directly into `RawTokenCache` CPU tensors (zero disk I/O!)
    print(f"[ESM-2 v2.4] Pass 2/2: Streaming {N_tot} views into k={k_eff} RawTokenCache across {devs}...", flush=True)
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

    all_order = np.argsort([len(view_specs[i][0]) for i in range(N_tot)])[::-1]
    all_shards = [all_order[w::len(devs)] for w in range(len(devs))]

    def _pass2_worker(w_idx: int, dev_s: str, idxs: np.ndarray) -> None:
        with torch.no_grad():
            m_esm, bc, aa_tok_ids, mid_layer, last_layer = models_per_worker[w_idx]
            B24_d = B24_cpu.to(dev_s)
            B33_d = B33_cpu.to(dev_s)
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

    if len(devs) == 1:
        _pass2_worker(0, devs[0], all_shards[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(devs)) as ex:
            for ft in [ex.submit(_pass2_worker, w, devs[w], all_shards[w]) for w in range(len(devs))]:
                ft.result()

    models_per_worker.clear()
    for dev_s in set(devs):
        if dev_s.startswith("cuda"):
            with torch.cuda.device(dev_s):
                torch.cuda.empty_cache()

    print(f"[ESM-2 v2.4] Extracted RawTokenCache ({N_tot} views) in {time.time() - t0:.1f}s.", flush=True)
    raw_cache = base.RawTokenCache(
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
        nat_aa_sum24=nat_aa_sum24,
        nat_aa_sum33=nat_aa_sum33,
        nat_aa_cnt=nat_aa_cnt,
        nat_tok_sample24=nat_tok_sample24,
        nat_tok_sample33=nat_tok_sample33,
        nat_tok_sample_aa=nat_tok_sample_aa,
        crop_view_of=crop_view_of,
        s_int_list=[v[1] for v in view_specs],
    )
    return raw_cache, embs_trim_out, view_specs


# =============================================================================
# 4. End-to-End `ESM2LoRA158Detector`: Full-1280d LoRA L16-32 -> Frozen 158d Prep -> Head
# =============================================================================

class ESM2LoRA158Detector(nn.Module):
    """End-to-end ESM-2 (`L1..15` no-grad + `L16..32` `q,k,v` LoRA + frozen `L33`/`lm_head`)
    -> frozen `DiffFoldTokenPreprocessor` (`158d`) -> `UncappedPerTokenDetector`.
    """

    def __init__(
        self,
        esm_model: nn.Module,
        alphabet: Any,
        prep: DiffFoldTokenPreprocessor,
        head: UncappedPerTokenDetector,
        lora_start_1idx: int = 16,
        lora_end_1idx: int = 32,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.10,
        target_projs: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj"),
        freeze_head_completely: bool = False,
        ckpt_every_n: int = 2,
    ):
        super().__init__()
        self.esm_model = patch_esm2_sdpa(esm_model)
        self.alphabet = alphabet
        self.lora_start_1idx = int(lora_start_1idx)
        self.lora_end_1idx = int(lora_end_1idx)
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.target_projs = tuple(target_projs)
        self.freeze_head_completely = bool(freeze_head_completely)
        self.ckpt_every_n = max(1, int(ckpt_every_n))

        self.lora_modules = inject_esm2_lora(
            self.esm_model,
            start_layer_1idx=self.lora_start_1idx,
            end_layer_1idx=self.lora_end_1idx,
            r=self.lora_r,
            alpha=self.lora_alpha,
            dropout=self.lora_dropout,
            target_projs=self.target_projs,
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
        # Crucial: when the head is 100% frozen (`lora_158d_frzhead`), keep `head` in deterministic `eval()`
        # so 50% random dropout inside a frozen head doesn't inject noise into LoRA's backprop gradients!
        if self.freeze_head_completely:
            self.head.eval()
        else:
            self.head.train(is_train)

    def forward_batch_specs(
        self,
        b_specs: Sequence[Tuple[str, str, int]],
        batch_converter: Any,
        device: str | torch.device,
        use_bf16_autocast: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = len(b_specs)
        _, _, b_toks = batch_converter([(f"x_{i}", sp[0]) for i, sp in enumerate(b_specs)])
        b_toks = b_toks.to(device, non_blocking=True)

        padding_mask = b_toks.eq(self.esm_model.padding_idx)
        attn_pad_mask = padding_mask if bool(padding_mask.any().item()) else None
        amp_enabled = bool(use_bf16_autocast and str(device).startswith("cuda") and torch.cuda.is_bf16_supported())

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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            for li in range(self.split_idx, len(self.esm_model.layers)):
                layer_mod = self.esm_model.layers[li]
                # Checkpoint every `ckpt_every_n`-th upper layer (~9.5 GiB VRAM at mb=32 while 1.7x faster than all-layer ckpt!)
                if use_ckpt and ((li - self.split_idx) % self.ckpt_every_n == 0):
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
            r24_full = r_mid_tbe.transpose(0, 1)
            x_ln = self.esm_model.emb_layer_norm_after(x).transpose(0, 1)
            logits_aa = self.esm_model.lm_head(x_ln).index_select(-1, self.esm_aa_tok_ids)

        lp20_full = F.log_softmax(logits_aa.float(), dim=-1)
        r24_f = r24_full.float()
        r33_f = x_ln.float()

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

        x_tok, x_glob = self.prep(t24_trim, t33_trim, lp20_trim, aa_dev, mask_dev)
        s_seq, _, s_tok = self.head(x_tok, mask_dev, x_glob)
        lengths = mask_dev.sum(dim=1).clamp(min=1).float()
        s_tok_mean = (s_tok * mask_dev.float()).sum(dim=1) / lengths
        return s_seq, s_tok_mean


def train_esm2_lora_158d(
    esm_model: nn.Module,
    alphabet: Any,
    diff_prep: DiffFoldTokenPreprocessor,
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    freeze_head: bool = True,
    lora_start_1idx: int = 16,
    lora_end_1idx: int = 32,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.10,
    target_projs: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj"),
    epochs: int = 5,
    micro_batch_size: int = 32,
    effective_batch_size: int = 256,
    lora_lr: float = 2.0e-4,
    head_lr: float = 2.5e-5,
    lora_wd: float = 0.05,
    head_wd: float = 0.03,
    global_drop_prob: float = 0.55,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    ckpt_every_n: int = 2,
    device: str = "cuda",
    seed: int = SEED,
    log_prefix: str = "",
) -> ESM2LoRA158Detector:
    """Train `ESM2LoRA158Detector` (`freeze_head=True` -> `lora_158d_frzhead`; `False` -> `lora_158d_joint`)."""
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
        # In joint mode, keep `global_proj(1280 -> 64)` frozen so global 1280d shortcut cannot re-emerge,
        # while co-adapting the compact 20k-param 158d per-token path!
        for name, p in head_copy.named_parameters():
            p.requires_grad_(not name.startswith("global_proj."))

    lora_det = ESM2LoRA158Detector(
        esm_model=esm_model,
        alphabet=alphabet,
        prep=diff_prep,
        head=head_copy,
        lora_start_1idx=lora_start_1idx,
        lora_end_1idx=lora_end_1idx,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_projs=target_projs,
        freeze_head_completely=freeze_head,
        ckpt_every_n=ckpt_every_n,
    ).to(device)

    lora_params = [p for m in lora_det.lora_modules for p in m.parameters() if p.requires_grad]
    head_params = [p for p in lora_det.head.parameters() if p.requires_grad]
    assert len(lora_params) > 0, "No trainable LoRA parameters found!"
    if freeze_head:
        assert len(head_params) == 0

    param_groups = [{"params": lora_params, "lr": lora_lr, "weight_decay": lora_wd}]
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": head_wd})
    opt = torch.optim.AdamW(param_groups)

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
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    y_arr = np.asarray(labels, dtype=np.float32)
    w_arr = np.asarray(sample_weights, dtype=np.float32) if sample_weights is not None else None
    batch_converter = alphabet.get_batch_converter()
    tracker = RunningNatQuantileTracker(maxlen=2048, quantile=0.985, init_tau=init_tau_nat)

    mega_size = micro_batch_size * 8
    esm_lens = np.array([len(view_specs[int(vi)][0]) for vi in train_view_indices], dtype=np.int32)
    all_trainable = lora_params + head_params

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

        if log_prefix:
            b_norm = float(sum(m.lora_B.detach().norm().item() for m in lora_det.lora_modules))
            print(
                f"    {log_prefix} ep {ep + 1}/{epochs} | loss={ep_loss_sum / max(1, n_mb):.4f} "
                f"| tau_nat={tracker.tau:+.2f} | sum||lora_B||={b_norm:.3f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    lora_det.set_mode_train(False)
    return lora_det


@torch.no_grad()
def predict_esm2_lora_158d(
    lora_det: ESM2LoRA158Detector,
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
def predict_esm2_lora_158d_wise(
    lora_det: ESM2LoRA158Detector,
    lp_head_sd: Dict[str, torch.Tensor],
    ft_head_sd: Dict[str, torch.Tensor],
    view_specs: Sequence[Tuple[str, str, int]],
    eval_view_indices: np.ndarray,
    wise_alpha: float = 0.5,
    device: str = "cuda",
    batch_size: int = 80,
) -> np.ndarray:
    a = float(wise_alpha)
    ft_backup = {k: v.detach().to(device).clone() for k, v in ft_head_sd.items()}
    interp_sd = {k: ((1.0 - a) * lp_head_sd[k].to(device) + a * ft_backup[k]) for k in ft_backup}
    lora_det.head.load_state_dict(interp_sd, strict=True)
    set_lora_scale_mult(lora_det.esm_model, a)
    try:
        preds = predict_esm2_lora_158d(lora_det, view_specs, eval_view_indices, device=device, batch_size=batch_size)
    finally:
        lora_det.head.load_state_dict(ft_backup, strict=True)
        set_lora_scale_mult(lora_det.esm_model, 1.0)
    return preds


# =============================================================================
# 5. Checkpoint Serialization & Standalone `--predict-fasta` Inference
# =============================================================================

def save_v24_checkpoint(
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
        "format_version": "v2.4",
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
    print(f"[saved] v2.4 checkpoint ({variant}) -> {out_path}", flush=True)


@torch.no_grad()
def score_fasta_with_v24_checkpoint(
    checkpoint_path: Path,
    fasta_path: Path,
    out_tsv: Optional[Path] = None,
    device: str = "cuda",
    batch_size: int = 80,
    esm_loader_fn: Any = None,
) -> List[Dict[str, Any]]:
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
        lora_det = ESM2LoRA158Detector(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=lcfg["start_layer_1idx"],
            lora_end_1idx=lcfg["end_layer_1idx"],
            lora_r=lcfg["r"],
            lora_alpha=lcfg["alpha"],
            lora_dropout=0.0,
            target_projs=tuple(lcfg.get("target_projs", ("q_proj", "k_proj", "v_proj"))),
            freeze_head_completely=True,
        ).to(device)
        load_lora_state_dict(lora_det.esm_model, lsd)
        set_lora_scale_mult(lora_det.esm_model, float(ckpt.get("lora_scale_mult", 1.0)))
    else:
        lora_det = ESM2LoRA158Detector(
            esm_model=esm_model,
            alphabet=alphabet,
            prep=prep,
            head=head,
            lora_start_1idx=len(esm_model.layers),
            lora_end_1idx=len(esm_model.layers),
            lora_r=1,
            lora_alpha=1.0,
            lora_dropout=0.0,
            freeze_head_completely=True,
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
        logits[valid_idx] = predict_esm2_lora_158d(lora_det, specs, valid_idx, device=device, batch_size=batch_size)
    thr_1 = float(ckpt["thresholds"]["logit_1pct_fpr"])
    rows = []
    for i, (hdr, seq) in enumerate(recs):
        lg = float(logits[i])
        if math.isnan(lg):
            prob, pred_flag = float("nan"), 0
        else:
            prob = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, lg))))
            pred_flag = int(lg > thr_1)
        rows.append({"id": hdr.split()[0], "len": len(seq), "logit": lg, "prob": prob, "pred_1pct_fpr": pred_flag})
    if out_tsv is not None:
        out_p = Path(out_tsv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lines = ["id\tlen\tlogit\tprob\tpred_1pct_fpr"] + [
            f"{r['id']}\t{r['len']}\t{r['logit']:.5f}\t{r['prob']:.6f}\t{r['pred_1pct_fpr']}" for r in rows
        ]
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


# =============================================================================
# 6. Single-Split Worker + Parallel Two-GPU LoRA Branch Subworker
# =============================================================================

def _run_lora_branch_job(
    branch_kind: str,
    prep_sd: Dict[str, torch.Tensor],
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    pn_view_indices: np.ndarray,
    pn_labels: np.ndarray,
    pn_weights: Optional[np.ndarray],
    eval_global: np.ndarray,
    args: argparse.Namespace,
    device: str,
    disp_dev: str,
    seed_offset: int,
    label_tag: str,
    esm_loader_fn: Any = None,
) -> Dict[str, Any]:
    """Run either `frzhead` (`lora_158d_frzhead`) or `joint` (`lora_158d_joint` + `lora_158d_wise`) on `device`."""
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    target_projs = tuple(p.strip() for p in args.lora_projs.split(",") if p.strip())
    diff_prep = DiffFoldTokenPreprocessor().to(device)
    diff_prep.load_state_dict({k: v.to(device) for k, v in prep_sd.items()}, strict=True)
    diff_prep.eval()

    esm_m, alphabet = esm_loader_fn()
    esm_m = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_m), device)

    is_frz = branch_kind == "frzhead"
    tag_mode = "lora_158d_frzhead" if is_frz else "lora_158d_joint"
    seed_b = SEED + (1510 if is_frz else 1710) + seed_offset

    lora_det = train_esm2_lora_158d(
        esm_model=esm_m,
        alphabet=alphabet,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau_nat,
        view_specs=view_specs,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
        freeze_head=is_frz,
        lora_start_1idx=args.lora_start_layer,
        lora_end_1idx=args.lora_end_layer,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_projs=target_projs,
        epochs=args.lora_epochs,
        micro_batch_size=args.lora_micro_batch,
        effective_batch_size=args.train_batch_size,
        lora_lr=args.lora_lr,
        head_lr=args.lora_head_lr,
        global_drop_prob=args.lora_global_drop_prob,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        ckpt_every_n=args.ckpt_every_n,
        device=device,
        seed=seed_b,
        log_prefix=f"[{label_tag} {tag_mode} {disp_dev}]",
    )

    out_lg: Dict[str, np.ndarray] = {}
    head_sd_cpu = {k: v.detach().cpu().clone() for k, v in lora_det.head.state_dict().items()}
    lora_sd_cpu = extract_lora_state_dict(lora_det.esm_model)

    if len(eval_global) > 0:
        out_lg[tag_mode] = predict_esm2_lora_158d(
            lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size
        )
        if not is_frz:
            out_lg["lora_158d_wise"] = predict_esm2_lora_158d_wise(
                lora_det,
                lp_head_sd=init_head_sd,
                ft_head_sd=head_sd_cpu,
                view_specs=view_specs,
                eval_view_indices=eval_global,
                wise_alpha=args.wise_alpha,
                device=device,
                batch_size=args.eval_batch_size,
            )

    del lora_det, esm_m
    if str(device).startswith("cuda"):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    return {"logits": out_lg, "head_sd": head_sd_cpu, "lora_sd": lora_sd_cpu}


def fit_and_eval_v24_split(
    raw_cache: base.RawTokenCache,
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
    esm_loader_fn: Any = None,
    display_device: Optional[str] = None,
    secondary_phys_gpu: Optional[str] = None,
    work_dir: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Leak-free fitting and evaluation of all 8 v2.4 modes on one split.

    When `secondary_phys_gpu` is provided (e.g. during a single-fold pilot on a >=2-GPU node),
    `lora_158d_frzhead` and `lora_158d_joint` execute concurrently on separate physical GPUs!
    """
    t_split = time.time()
    disp_dev = display_device or split_device
    out_logits: Dict[str, np.ndarray] = {}
    tr_global, y_tr = base.augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)

    # 1. `trim` linear baseline
    if len(eval_global) > 0:
        sc_trim = StandardScaler().fit(embs_trim_all[tr_global])
        clf_trim = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=SEED)
        clf_trim.fit(sc_trim.transform(embs_trim_all[tr_global]), y_tr)
        out_logits["trim"] = clf_trim.decision_function(sc_trim.transform(embs_trim_all[eval_global])).astype(np.float32)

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
        assert forbidden_test_views.isdisjoint(pool_all_views.tolist()), f"{label_tag}: test view leaked into mining pool!"
        assert forbidden_test_views.isdisjoint(tr_global.tolist()), f"{label_tag}: test view leaked into tr_global!"

    concat_u = np.concatenate([tr_global, eval_global, pool_all_views])
    _, first_pos = np.unique(concat_u, return_index=True)
    union_idx = concat_u[np.sort(first_pos)].astype(np.int64)

    slot_of_global = np.full(len(embs_trim_all), -1, dtype=np.int64)
    slot_of_global[union_idx] = np.arange(len(union_idx), dtype=np.int64)
    tr_slots_t = torch.tensor(slot_of_global[tr_global], device=split_device, dtype=torch.long)
    ev_slots_t = torch.tensor(slot_of_global[eval_global], device=split_device, dtype=torch.long)

    t_frz = time.time()
    prep_158, union_tok, union_mask = base.fit_fold_preprocessor_and_build_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
        seed=SEED,
    )
    emb_u_s = (
        torch.tensor(embs_trim_all[union_idx], device=split_device, dtype=torch.float32) - prep_158.emb_mean
    ) / prep_158.emb_std

    # 2. `v21_fused`
    net_v21 = base.train_pertoken_detector(
        union_tok,
        union_mask,
        emb_u_s,
        y_tr,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob,
        seed=SEED,
        train_slots=tr_slots_t,
    )
    if len(eval_global) > 0:
        out_logits["v21_fused"] = base.predict_logits(net_v21, union_tok, union_mask, emb_u_s, slots=ev_slots_t)

    # Leak-free Wave-5.5 `Pos+Neg` OOB mining (shared across ALL v2.2 & v2.4 modes!)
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
        global_drop_prob=args.v22_global_drop_prob,
        hard_nat_top_frac=args.hard_nat_top_frac,
        hard_nat_rel_weight=args.hard_nat_weight,
        aux_nat_elig_by_stratum=aux_nat_elig_by_stratum,
        posneg_rel_weight=args.posneg_nat_weight,
        seed=SEED + 500 + seed_offset,
    )
    if w55_split.posneg_slots is not None and w55_split.posneg_labels is not None and w55_split.posneg_weights is not None:
        pn_slots, pn_labels, pn_weights = w55_split.posneg_slots, w55_split.posneg_labels, w55_split.posneg_weights
    else:
        pn_slots, pn_labels, pn_weights = w55_split.slots, w55_split.labels, w55_split.weights

    pn_view_indices = union_idx[pn_slots]
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(pn_view_indices.tolist()), f"{label_tag}: test view leaked into posneg!"

    # 3. `v22_posneg_scr` (v2.2 16-epoch champion baseline)
    sl_pn_t = torch.tensor(pn_slots, device=split_device, dtype=torch.long)
    net_v22_pn = base.train_pertoken_detector(
        union_tok,
        union_mask,
        emb_u_s,
        pn_labels,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        global_drop_prob=args.v22_global_drop_prob,
        seed=SEED + 810 + seed_offset,
        sample_weights=pn_weights,
        init_state_dict=None,
        train_slots=sl_pn_t,
    )
    if len(eval_global) > 0:
        out_logits["v22_posneg_scr"] = base.predict_logits(net_v22_pn, union_tok, union_mask, emb_u_s, slots=ev_slots_t)

    # Free v2.2 `union_tok` (~15 GB on 70k views) BEFORE allocating `union_tok_v24` so 24 GB GPUs never exceed 16 GB!
    del union_tok, union_mask, emb_u_s, net_v21, net_v22_pn
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    # 4 & 5: Build exact span-consistent 158d fold tensors for v2.4 (`DiffFoldTokenPreprocessor` == `union_tok_v24`!)
    prep_v24, union_tok_v24, union_mask_v24 = fit_v24_fold_preprocessor_and_tensors(
        raw_cache,
        nat_train_indices=nat_tr_local,
        embs_trim_all=embs_trim_all,
        train_all_indices=tr_global,
        target_indices=union_idx,
        device=split_device,
    )
    emb_u_v24 = (
        torch.tensor(embs_trim_all[union_idx], device=split_device, dtype=torch.float32) - prep_v24.emb_mean
    ) / prep_v24.emb_std

    # 4. `v24_head16_frozen` (16-epoch uncapped 158d head + tail-margin loss on frozen ESM-2)
    net_v24_16, _ = train_v24_uncapped_head(
        union_tok_v24,
        union_mask_v24,
        emb_u_v24,
        pn_labels,
        train_slots=sl_pn_t,
        sample_weights=pn_weights,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        lr=args.head_warmup_lr,
        global_drop_prob=args.lora_global_drop_prob,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        seed=SEED + 1010 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v24_head16_frozen"] = base.predict_logits(net_v24_16, union_tok_v24, union_mask_v24, emb_u_v24, slots=ev_slots_t)
    head16_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v24_16.state_dict().items()}

    # 5. `v24_head5_init` (unsaturated 5-epoch warm-start head = exact `lora_B=0` init for Stage B!)
    net_v24_init, init_tau_nat = train_v24_uncapped_head(
        union_tok_v24,
        union_mask_v24,
        emb_u_v24,
        pn_labels,
        train_slots=sl_pn_t,
        sample_weights=pn_weights,
        epochs=args.head_warmup_epochs,
        batch_size=args.train_batch_size,
        lr=args.head_warmup_lr,
        global_drop_prob=args.lora_global_drop_prob,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        seed=SEED + 1210 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v24_head5_init"] = base.predict_logits(net_v24_init, union_tok_v24, union_mask_v24, emb_u_v24, slots=ev_slots_t)

    prep_sd_cpu = {k: v.detach().cpu().clone() for k, v in prep_v24.state_dict().items()}
    init_head_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v24_init.state_dict().items()}

    del union_tok_v24, union_mask_v24, emb_u_v24, net_v24_16, net_v24_init
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    print(
        f"  [{label_tag} on {disp_dev}] Fitted frozen 158d baselines (v21/v22/v24_head16/v24_head5_init, "
        f"init_tau={init_tau_nat:+.2f}) in {time.time() - t_frz:.1f}s; starting L{args.lora_start_layer}-{args.lora_end_layer} "
        f"({args.lora_projs}) LoRA branches...",
        flush=True,
    )

    # 6, 7, 8: Run `lora_158d_frzhead` and `lora_158d_joint` (+ `wise`)!
    # If `secondary_phys_gpu` is available (e.g. single-fold pilot on >=2 GPUs), spawn `joint` on GPU 2 in parallel!
    if secondary_phys_gpu is not None and esm_loader_fn is None and work_dir is not None:
        sub_bundle_p = work_dir / f"{label_tag}_joint_subbundle.pt"
        sub_out_p = work_dir / f"{label_tag}_joint_subout.pt"
        is_cpu_sub = str(secondary_phys_gpu) == "cpu"
        disp_sub = "cpu:1" if is_cpu_sub else f"cuda:{secondary_phys_gpu}"
        torch.save(
            {
                "branch_kind": "joint",
                "prep_sd": prep_sd_cpu,
                "init_head_sd": init_head_sd_cpu,
                "init_tau_nat": float(init_tau_nat),
                "view_specs": list(view_specs),
                "pn_view_indices": pn_view_indices,
                "pn_labels": pn_labels,
                "pn_weights": pn_weights,
                "eval_global": eval_global,
                "args_dict": vars(args),
                "disp_dev": disp_sub,
                "force_cpu": is_cpu_sub,
                "seed_offset": seed_offset,
                "label_tag": label_tag,
                "out_path": str(sub_out_p),
            },
            sub_bundle_p,
        )
        sub_env = {**os.environ}
        if not is_cpu_sub:
            sub_env["CUDA_VISIBLE_DEVICES"] = str(secondary_phys_gpu)
        sub_proc = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--lora-subworker-pt", str(sub_bundle_p)],
            env=sub_env,
        )
        try:
            res_frz = _run_lora_branch_job(
                branch_kind="frzhead",
                prep_sd=prep_sd_cpu,
                init_head_sd=init_head_sd_cpu,
                init_tau_nat=init_tau_nat,
                view_specs=view_specs,
                pn_view_indices=pn_view_indices,
                pn_labels=pn_labels,
                pn_weights=pn_weights,
                eval_global=eval_global,
                args=args,
                device=split_device,
                disp_dev=disp_dev,
                seed_offset=seed_offset,
                label_tag=label_tag,
                esm_loader_fn=esm_loader_fn,
            )
            rc_sub = sub_proc.wait()
            if rc_sub != 0 or not sub_out_p.is_file():
                raise RuntimeError(f"Parallel joint LoRA subworker on GPU {secondary_phys_gpu} failed (rc={rc_sub})")
            res_jnt = torch.load(sub_out_p, map_location="cpu", weights_only=False)
        finally:
            if sub_proc.poll() is None:
                sub_proc.kill()
            sub_bundle_p.unlink(missing_ok=True)
            sub_out_p.unlink(missing_ok=True)
    else:
        res_frz = _run_lora_branch_job(
            branch_kind="frzhead",
            prep_sd=prep_sd_cpu,
            init_head_sd=init_head_sd_cpu,
            init_tau_nat=init_tau_nat,
            view_specs=view_specs,
            pn_view_indices=pn_view_indices,
            pn_labels=pn_labels,
            pn_weights=pn_weights,
            eval_global=eval_global,
            args=args,
            device=split_device,
            disp_dev=disp_dev,
            seed_offset=seed_offset,
            label_tag=label_tag,
            esm_loader_fn=esm_loader_fn,
        )
        res_jnt = _run_lora_branch_job(
            branch_kind="joint",
            prep_sd=prep_sd_cpu,
            init_head_sd=init_head_sd_cpu,
            init_tau_nat=init_tau_nat,
            view_specs=view_specs,
            pn_view_indices=pn_view_indices,
            pn_labels=pn_labels,
            pn_weights=pn_weights,
            eval_global=eval_global,
            args=args,
            device=split_device,
            disp_dev=disp_dev,
            seed_offset=seed_offset,
            label_tag=label_tag,
            esm_loader_fn=esm_loader_fn,
        )

    out_logits.update(res_frz["logits"])
    out_logits.update(res_jnt["logits"])

    # Diagnostic correlation check vs `v24_head5_init` (`lora_B = 0`) to prove LoRA actively adapted representations!
    r_frz_init = float("nan")
    r_jnt_init = float("nan")
    if len(eval_global) > 10:
        r_frz_init = float(np.corrcoef(out_logits["v24_head5_init"], out_logits["lora_158d_frzhead"])[0, 1])
        r_jnt_init = float(np.corrcoef(out_logits["v24_head5_init"], out_logits["lora_158d_joint"])[0, 1])

    meta: Dict[str, Any] = {
        "n_mined_syn": int(w55_split.n_mined_syn_canon),
        "n_mined_aux_nat": int(w55_split.n_mined_aux_nat_canon),
        "thr_oob_q99": float(w55_split.thr_oob_q99),
        "init_tau_nat": float(init_tau_nat),
        "r_frz_vs_init": r_frz_init,
        "r_joint_vs_init": r_jnt_init,
        "elapsed_sec": float(time.time() - t_split),
        "preprocessor_state_dict": prep_sd_cpu,
        "head16_state_dict": head16_sd_cpu,
        "head5_init_state_dict": init_head_sd_cpu,
        "frzhead_lora_state_dict": res_frz["lora_sd"],
        "joint_head_state_dict": res_jnt["head_sd"],
        "joint_lora_state_dict": res_jnt["lora_sd"],
    }
    print(
        f"  [{label_tag} on {disp_dev}] Completed all 8 v2.4 modes in {meta['elapsed_sec']:.1f}s "
        f"(r_frz_init={r_frz_init:.4f}, r_joint_init={r_jnt_init:.4f})",
        flush=True,
    )
    return out_logits, meta


# =============================================================================
# 7. Orchestrator: Pilot (`--folds 0`) or Full 5-Fold + Mini-LOAO + FinalProd
# =============================================================================

def _resolve_visible_gpu_id(dev_s: str) -> str:
    idx = int(dev_s.split(":", 1)[1])
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [p.strip() for p in cvd.split(",") if p.strip()]
        if 0 <= idx < len(parts):
            return parts[idx]
    return str(idx)


def run_v24_pipeline(args: argparse.Namespace, esm_loader_fn: Any = None) -> Dict[str, Any]:
    if args.lora_subworker_pt:
        b = torch.load(args.lora_subworker_pt, map_location="cpu", weights_only=False)
        sub_args = argparse.Namespace(**b["args_dict"])
        dev_sub = "cpu" if b.get("force_cpu") else ("cuda:0" if torch.cuda.is_available() else str(sub_args.device))
        res = _run_lora_branch_job(
            branch_kind=b["branch_kind"],
            prep_sd=b["prep_sd"],
            init_head_sd=b["init_head_sd"],
            init_tau_nat=b["init_tau_nat"],
            view_specs=b["view_specs"],
            pn_view_indices=b["pn_view_indices"],
            pn_labels=b["pn_labels"],
            pn_weights=b["pn_weights"],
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
            base.load_aux_natural_mining_pool(
                aux_nat_path, cap_per_stratum=args.aux_nat_cap_per_stratum, extra_seen=seen_plus_w55
            )
            if w55_pools
            else {}
        )
        aux_nat_strata_names = list(aux_nat_pools.keys())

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
    work_dir = raw_cache_dir.parent / "_v24_worker_tasks"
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
        # Default: 1 worker per physical GPU (zero GPU contention -> 2.5x faster epochs!)
        worker_slots = list(extract_devs)
    else:
        extract_devs = [args.device]
        worker_slots = [args.device]

    def _execute_split_task(
        task_spec: Dict[str, Any],
        rc: base.RawTokenCache,
        embs_arr: np.ndarray,
        vspecs: Sequence[Tuple[str, str, int]],
        run_args: argparse.Namespace,
        dev_w: str,
        disp_dev: str,
        out_npz: Path,
        sec_phys_gpu: Optional[str] = None,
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
            lg_dict, meta = fit_and_eval_v24_split(
                raw_cache=rc,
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
                secondary_phys_gpu=sec_phys_gpu,
                work_dir=work_dir,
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
            lg_dict, meta = fit_and_eval_v24_split(
                raw_cache=rc,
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
                secondary_phys_gpu=sec_phys_gpu,
                work_dir=work_dir,
            )
            for k_rm in list(meta.keys()):
                if k_rm.endswith("_state_dict"):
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

            _, meta = fit_and_eval_v24_split(
                raw_cache=rc,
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
                secondary_phys_gpu=sec_phys_gpu,
                work_dir=work_dir,
            )
            torch.save({"meta": meta, "n_anchor_syn": int(len(syn_full))}, out_npz)
        else:
            raise ValueError(f"Unknown worker task kind={kind!r}")

    if is_worker:
        loaded_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=None, load_s_int=False)
        if loaded_pair is None:
            raise RuntimeError(f"Worker failed to load RawTokenCache from {raw_cache_dir}")
        raw_cache, embs_trim_all = loaded_pair
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        task_spec = json.loads(Path(args.worker_task_json).read_text(encoding="utf-8"))
        dev_w = str(task_spec["device"])
        disp_dev = str(task_spec.get("display_device") or dev_w)
        out_npz = Path(task_spec["out_npz"])
        _execute_split_task(task_spec, raw_cache, embs_trim_all, view_specs, args, dev_w, disp_dev, out_npz)
        return {}

    print(
        f"=== PerTokenDetector v2.4 BENCHMARK: 158d Uncapped Head + Tail-Margin Loss + L{args.lora_start_layer}-{args.lora_end_layer} ({args.lora_projs}) LoRA "
        f"(folds={selected_folds}, extract_gpus={extract_devs}, worker_slots={worker_slots}) ===",
        flush=True,
    )

    h_sig = hashlib.sha256()
    h_sig.update(f"v24|{len(all_seqs)}|{len(nat.seqs)}|{args.crop_jitter_prob:.4f}".encode("utf-8"))
    if all_seqs:
        h_sig.update(all_seqs[0].encode("ascii", errors="ignore"))
        h_sig.update(all_seqs[-1].encode("ascii", errors="ignore"))
    cache_sig = h_sig.hexdigest()[:24]

    reused_pair = base.load_raw_token_cache_dir(raw_cache_dir, sig=cache_sig, load_s_int=False) if args.reuse_raw_cache else None
    if reused_pair is not None:
        raw_cache, embs_trim_all = reused_pair
        view_specs, _ = base.plan_two_view_inputs(
            all_seqs, trim_mode="pre_esm", crop_jitter_prob=args.crop_jitter_prob, seed=SEED, strip_tags=True
        )
        print(f"[ESM-2 v2.4] Reused verified RawTokenCache ({len(view_specs)} views) from {raw_cache_dir}", flush=True)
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

    print(
        f"\n[Schedule] Running {len(all_tasks)} split task(s) (folds={selected_folds}"
        f"{' + FinalProd' if not args.skip_final_prod else ''}"
        f"{f' + {len(mini_arches)} Mini-LOAO ({mini_arches})' if mini_arches else ''}) across {worker_slots}...",
        flush=True,
    )

    task_outputs: Dict[str, Path] = {}
    if use_subprocs:
        if reused_pair is None:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
        del raw_cache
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
                    json.dumps({**tsk, "device": inner_dev, "display_device": dev_s, "out_npz": str(t_out)}),
                    encoding="utf-8",
                )
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()),
                    "--natural-fasta", str(nat_fasta_path),
                    "--raw-cache-dir", str(raw_cache_dir),
                    "--crop-jitter-prob", str(args.crop_jitter_prob),
                    "--v22-global-drop-prob", str(args.v22_global_drop_prob),
                    "--lora-global-drop-prob", str(args.lora_global_drop_prob),
                    "--wave55-holdout-frac", str(args.wave55_holdout_frac),
                    "--wave55-mine-margin", str(args.wave55_mine_margin),
                    "--aux-nat-cap-per-stratum", str(args.aux_nat_cap_per_stratum),
                    "--hard-nat-top-frac", str(args.hard_nat_top_frac),
                    "--hard-nat-weight", str(args.hard_nat_weight),
                    "--posneg-nat-weight", str(args.posneg_nat_weight),
                    "--n-folds", str(N_FOLDS),
                    "--epochs", str(args.epochs),
                    "--oob-epochs", str(args.oob_epochs),
                    "--head-warmup-epochs", str(args.head_warmup_epochs),
                    "--head-warmup-lr", str(args.head_warmup_lr),
                    "--tail-loss-weight", str(args.tail_loss_weight),
                    "--label-smooth", str(args.label_smooth),
                    "--train-batch-size", str(args.train_batch_size),
                    "--eval-batch-size", str(args.eval_batch_size),
                    "--lora-start-layer", str(args.lora_start_layer),
                    "--lora-end-layer", str(args.lora_end_layer),
                    "--lora-projs", str(args.lora_projs),
                    "--lora-r", str(args.lora_r),
                    "--lora-alpha", str(args.lora_alpha),
                    "--lora-dropout", str(args.lora_dropout),
                    "--lora-epochs", str(args.lora_epochs),
                    "--lora-micro-batch", str(args.lora_micro_batch),
                    "--lora-lr", str(args.lora_lr),
                    "--lora-head-lr", str(args.lora_head_lr),
                    "--ckpt-every-n", str(args.ckpt_every_n),
                    "--wise-alpha", str(args.wise_alpha),
                    "--worker-task-json", str(t_json),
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
        if args.save_raw_cache and reused_pair is None and esm_loader_fn is None:
            if raw_cache_dir.exists():
                shutil.rmtree(raw_cache_dir)
            base.save_raw_token_cache_dir(raw_cache_dir, cache_sig, raw_cache, embs_trim_all)
        dev0 = extract_devs[0]
        # In 1-task pilot mode on a >=2-worker setup, run `frzhead` on slot 0 and `joint` on slot 1 simultaneously!
        sec_gpu = None
        if len(worker_slots) >= 2:
            if worker_slots[1].startswith("cuda:"):
                sec_gpu = _resolve_visible_gpu_id(worker_slots[1])
            elif worker_slots[1] == "cpu":
                sec_gpu = "cpu"
        for tsk in all_tasks:
            tname = tsk["name"]
            t_out = work_dir / f"{tname}.pt"
            _execute_split_task(tsk, raw_cache, embs_trim_all, view_specs, args, dev0, dev0, t_out, sec_phys_gpu=sec_gpu)
            task_outputs[tname] = t_out

    # -------------------------------------------------------------------------
    # Aggregate Evaluated Part-B Fold(s), Wave-5.5 Stress-Test, Subgroup FPR & Z-Match
    # -------------------------------------------------------------------------
    s_int_locked = [view_specs[i][1] for i in range(n_locked_benchmark)]
    Z_trim_all = base.compute_z24_features(s_int_locked, embs_trim_all[:n_locked_benchmark])

    res_b: Dict[str, Dict[str, List[float]]] = {m: defaultdict(list) for m in V24_MODES}
    res_b_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in V24_MODES} for c in clean_names
    }
    res_w55_cells: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        c: {m: defaultdict(list) for m in V24_MODES} for c in w55_cell_names
    }

    oof_logits: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in V24_MODES}
    oof_fold_thr: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in V24_MODES}
    oof_fold_idx = np.full(n_locked_benchmark, -1, dtype=np.int32)
    w55_ens_logits: Dict[str, np.ndarray] = {m: np.zeros(len(w55_all_eval_global), dtype=np.float32) for m in V24_MODES}
    fold_ckpt_entries: List[Dict[str, Any]] = []
    fold_corrs: List[Tuple[int, float, float]] = []

    w55_eval_slices: List[Tuple[str, int, int]] = []
    cur_we = 0
    for cname in w55_cell_names:
        k_e = len(w55_eval_offsets[cname])
        if k_e > 0:
            w55_eval_slices.append((cname, cur_we, cur_we + k_e))
            cur_we += k_e

    n_eval_folds = max(1, len(selected_folds))
    for fi in selected_folds:
        fold_payload = torch.load(task_outputs[f"partb_fold_{fi}"], map_location="cpu", weights_only=False)
        all_lg = fold_payload["logits"]
        fold_meta = fold_payload["meta"]
        fold_corrs.append((fi, fold_meta["r_frz_vs_init"], fold_meta["r_joint_vs_init"]))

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

        for m in V24_MODES:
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
                w55_ens_logits[m] += lg_w55_ev / float(n_eval_folds)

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
            for cname, st_c, en_c, _te_local in cell_slices:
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
                "head16_state_dict": fold_meta["head16_state_dict"],
                "head5_init_state_dict": fold_meta["head5_init_state_dict"],
                "frzhead_lora_state_dict": fold_meta["frzhead_lora_state_dict"],
                "joint_head_state_dict": fold_meta["joint_head_state_dict"],
                "joint_lora_state_dict": fold_meta["joint_lora_state_dict"],
                "r_frz_vs_init": fold_meta["r_frz_vs_init"],
                "r_joint_vs_init": fold_meta["r_joint_vs_init"],
            }
        )

    mini_loao_res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for arch_s in mini_arches:
        lp = torch.load(task_outputs[f"loao_{arch_s}"], map_location="cpu", weights_only=False)
        lg_l = lp["logits"]
        te_cells = lp["te_cells"]
        n_syn_l = sum(len(syn_folds[c][0][1]) for c in te_cells)
        mini_loao_res[arch_s] = {}
        for m in V24_MODES:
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

    cand_modes = ("v24_head16_frozen", "lora_158d_frzhead", "lora_158d_joint", "lora_158d_wise")
    scored_v24 = []
    for cm in cand_modes:
        cb_p = float(np.mean(res_b[cm]["cell_bal_tpr_1pct_pool"]))
        dm_f = float(np.nanmean(res_b[cm]["fpr_dark_at_indist1"]))
        ex_f = float(np.nanmean(res_b[cm]["fpr_domains_at_indist1"]))
        ok_f = (np.isnan(dm_f) or dm_f <= 0.025) and (np.isnan(ex_f) or ex_f <= 0.025)
        scored_v24.append(((1 if ok_f else 0, cb_p), cm))
    scored_v24.sort(key=lambda x: x[0], reverse=True)
    winner_mode = scored_v24[0][1]

    lora_cfg = {
        "start_layer_1idx": int(args.lora_start_layer),
        "end_layer_1idx": int(args.lora_end_layer),
        "r": int(args.lora_r),
        "alpha": float(args.lora_alpha),
        "dropout": float(args.lora_dropout),
        "target_projs": [p.strip() for p in args.lora_projs.split(",") if p.strip()],
    }

    ckpt_out = Path(args.checkpoint_out)
    # Save checkpoints from `final_prod` when run, or from Fold 0 in pilot mode so `--predict-fasta` always works!
    src_meta = None
    if not args.skip_final_prod and "final_prod" in task_outputs:
        fp = torch.load(task_outputs["final_prod"], map_location="cpu", weights_only=False)
        src_meta = fp["meta"]
    elif fold_ckpt_entries:
        src_meta = fold_ckpt_entries[0]

    if src_meta is not None:
        a_w = float(args.wise_alpha)
        wise_head_sd = {
            k: (1.0 - a_w) * src_meta["head5_init_state_dict"][k] + a_w * src_meta["joint_head_state_dict"][k]
            for k in src_meta["joint_head_state_dict"]
        }
        p_h16 = ckpt_out.with_name(f"{ckpt_out.stem}_head16_frozen{ckpt_out.suffix}")
        p_frz = ckpt_out.with_name(f"{ckpt_out.stem}_lora_frzhead{ckpt_out.suffix}")
        p_jnt = ckpt_out.with_name(f"{ckpt_out.stem}_lora_joint{ckpt_out.suffix}")
        p_wis = ckpt_out.with_name(f"{ckpt_out.stem}_lora_wise{ckpt_out.suffix}")

        save_v24_checkpoint(
            p_h16, "v24_head16_frozen", src_meta["preprocessor_state_dict"], src_meta["head16_state_dict"],
            thresholds=_nat_thresholds_for("v24_head16_frozen"), metadata={"folds_evaluated": selected_folds},
        )
        save_v24_checkpoint(
            p_frz, "lora_158d_frzhead", src_meta["preprocessor_state_dict"], src_meta["head5_init_state_dict"],
            thresholds=_nat_thresholds_for("lora_158d_frzhead"), metadata={"folds_evaluated": selected_folds},
            lora_state_dict=src_meta["frzhead_lora_state_dict"], lora_config=lora_cfg, wise_scale_mult=1.0,
        )
        save_v24_checkpoint(
            p_jnt, "lora_158d_joint", src_meta["preprocessor_state_dict"], src_meta["joint_head_state_dict"],
            thresholds=_nat_thresholds_for("lora_158d_joint"), metadata={"folds_evaluated": selected_folds},
            lora_state_dict=src_meta["joint_lora_state_dict"], lora_config=lora_cfg, wise_scale_mult=1.0,
        )
        save_v24_checkpoint(
            p_wis, "lora_158d_wise", src_meta["preprocessor_state_dict"], wise_head_sd,
            thresholds=_nat_thresholds_for("lora_158d_wise"), metadata={"folds_evaluated": selected_folds},
            lora_state_dict=src_meta["joint_lora_state_dict"], lora_config=lora_cfg, wise_scale_mult=a_w,
        )
        win_map = {
            "v24_head16_frozen": p_h16,
            "lora_158d_frzhead": p_frz,
            "lora_158d_joint": p_jnt,
            "lora_158d_wise": p_wis,
        }
        shutil.copy2(win_map[winner_mode], ckpt_out)
        print(f"[Select v2.4 Winner] Selected `{winner_mode}` -> {ckpt_out}", flush=True)

    if args.fold_checkpoints_out:
        f_out = Path(args.fold_checkpoints_out)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.4_folds",
                "selected_winner": winner_mode,
                "evaluated_folds": selected_folds,
                "lora_config": lora_cfg,
                "wise_alpha": float(args.wise_alpha),
                "folds": fold_ckpt_entries,
            },
            f_out,
        )
        print(f"[saved] v2.4 fold checkpoints -> {f_out}", flush=True)

    if args.oof_out:
        oof_p = Path(args.oof_out)
        oof_p.parent.mkdir(parents=True, exist_ok=True)
        m_cols = []
        for m in V24_MODES:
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
            for m in V24_MODES:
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
        w_hdr = ["cell", "arch", "conditioning", "local_idx", "global_idx", "raw_len", "int_len"] + [
            f"ens_logit_{m}" for m in V24_MODES
        ]
        w_lines = ["\t".join(w_hdr)]
        for cname, st_we, _en_we in w55_eval_slices:
            wp = w55_pools[cname]
            for k_i, gi in enumerate(w55_eval_offsets[cname]):
                pos_we = st_we + k_i
                row_w = [
                    cname, wp.arch, wp.conditioning, str(k_i), str(int(gi)),
                    str(len(all_seqs[int(gi)])), str(len(view_specs[int(gi)][1])),
                ] + [f"{float(w55_ens_logits[m][pos_we]):.5f}" for m in V24_MODES]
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

    corr_str = ", ".join(f"F{fi}: r(frz,init)={rf:.3f} r(jnt,init)={rj:.3f}" for fi, rf, rj in fold_corrs)
    rep: List[str] = []
    rep.append("=" * 150)
    rep.append(
        f"PER-TOKEN DETECTOR v2.4 REPORT: 158D UNCAPPED HEAD + 1% FPR TAIL LOSS + ESM-2 L{args.lora_start_layer}-{args.lora_end_layer} ({args.lora_projs}) LoRA"
    )
    rep.append("=" * 150)
    rep.append(
        f"  Protocol: folds={selected_folds}/{N_FOLDS}, head_warmup={args.head_warmup_epochs}ep (tail_w={args.tail_loss_weight}, smooth={args.label_smooth}), "
        f"LoRA=L{args.lora_start_layer}-{args.lora_end_layer} ({args.lora_projs}, r={args.lora_r}, ep={args.lora_epochs}, lr={args.lora_lr}, head_lr={args.lora_head_lr})"
    )
    rep.append(f"  LoRA Adaptation Movement vs `lora_B=0` init: {corr_str} | Winner={winner_mode}")
    rep.append("")
    rep.append(f"1. HEADLINE PART B: CELL-BALANCED (31 CELLS) & OPERATING POINTS (FOLDS={selected_folds}):")
    rep.append(
        f"  {'Mode':<20} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | {'FoldSD':>6} | {'CB@1%InD':>8} | "
        f"{'CB@1%Post':>9} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Z-Match':>7} | {'Nat R2':>7}"
    )
    rep.append("  " + "-" * 124)
    for m in V24_MODES:
        fsd = float(np.std(res_b[m]["cell_bal_tpr_1pct_pool"])) * 100.0
        rep.append(
            f"  {m:<20} | {mv(m,'cell_bal_auroc'):8.3f} | {mv(m,'pauroc_2pct'):7.4f} | "
            f"{mv(m,'cell_bal_tpr_1pct_pool')*100:8.2f}% | {fsd:5.2f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:7.2f}% | {fpct(mv(m,'cell_bal_tpr_1pct_post'),9)} | "
            f"{fpct(mv(m,'cell_bal_tpr_1pct_dark'),9)} | {fpct(mv(m,'cell_bal_tpr_1pct_domains'),8)} | "
            f"{mv(m,'z_matched_auroc'):7.3f} | {mv(m,'oos_r2_nat')*100:+6.1f}%"
        )

    rep.append("")
    rep.append("1b. LOGIT CALIBRATION & RIGHT-TAIL SPREAD AUDIT (EVALUATED OOF FOLDS — VERIFYING NO +7.95 LOGIT WALL):")
    rep.append(
        f"  {'Mode':<20} | {'Nat q50':>8} | {'Nat q95':>8} | {'Nat q99':>8} | {'Nat Max':>8} | "
        f"{'Syn q25':>8} | {'Syn q50':>8} | {'Syn q75':>8} | {'SynMax':>8} | {'q50-q99':>8}"
    )
    rep.append("  " + "-" * 116)
    for m in V24_MODES:
        nat_oof = oof_logits[m][nat_global_idx]
        syn_oof = oof_logits[m][len(nat.seqs) : n_locked_benchmark]
        nv = nat_oof[~np.isnan(nat_oof)]
        sv = syn_oof[~np.isnan(syn_oof)]
        if len(nv) > 0 and len(sv) > 0:
            nq50, nq95, nq99, nmax = np.quantile(nv, [0.50, 0.95, 0.99, 1.0])
            sq25, sq50, sq75, smax = np.quantile(sv, [0.25, 0.50, 0.75, 1.0])
            rep.append(
                f"  {m:<20} | {nq50:+8.2f} | {nq95:+8.2f} | {nq99:+8.2f} | {nmax:+8.2f} | "
                f"{sq25:+8.2f} | {sq50:+8.2f} | {sq75:+8.2f} | {smax:+8.2f} | {sq50 - nq99:+8.2f}"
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
        for m in V24_MODES:
            w_tpr = mv(m, "w55_cell_bal_tpr_1pct_pool")
            rep.append(
                f"  {m:<20} | {mv(m,'w55_cell_bal_auroc'):12.3f} | {w_tpr*100:16.2f}% | {(1.0-w_tpr)*100:16.2f}% | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_indist')*100:15.2f}% | {mv(m,'w55_tpr_1pct_pool')*100:12.2f}%"
            )
        rep.append("")
        rep.append("2b. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT FNR @ 1% POOL FPR (SORTED HARDEST -> EASIEST BY `lora_158d_joint`):")
        rep.append(
            f"  {'W5.5 Holdout Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N_ev':>4} | {'v2.2 FNR':>8} | "
            f"{'v24_H16':>8} | {'v24_Init':>8} | {'LoRA_Frz':>8} | {'LoRA_Jnt':>8} | {'LoRA_WiS':>8}"
        )
        rep.append("  " + "-" * 124)
        w55_rows = []
        for cname, st_we, en_we in w55_eval_slices:
            fnr_j = 1.0 - float(np.mean(res_w55_cells[cname]["lora_158d_joint"]["tpr_1pct_pool"]))
            w55_rows.append((fnr_j, cname, en_we - st_we))
        w55_rows.sort(key=lambda x: -x[0])
        for _, cname, n_ev_c in w55_rows:
            wp = w55_pools[cname]
            vals_w = [
                (1.0 - float(np.mean(res_w55_cells[cname][mk]["tpr_1pct_pool"]))) * 100.0
                for mk in ("v22_posneg_scr", "v24_head16_frozen", "v24_head5_init", "lora_158d_frzhead", "lora_158d_joint", "lora_158d_wise")
            ]
            rep.append(
                f"  {cname:<25} | {wp.arch:<11} | {wp.conditioning:<9} | {n_ev_c:4d} | "
                + " | ".join(f"{v:7.1f}%" for v in vals_w)
            )

    rep.append("")
    rep.append("3. SUBGROUP FALSE POSITIVE, CONSTRUCT-CROP & THRESHOLD AUDIT:")
    rep.append(
        f"  {'Mode':<20} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | {'ExDom@Pool1%':>12} | "
        f"{'AA-Out@1%':>9} | {'E+K+A@1%':>8} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'Mean q99':>9}"
    )
    rep.append("  " + "-" * 128)
    for m in V24_MODES:
        q99_m = mv(m, "fold_q99_pool")
        rep.append(
            f"  {m:<20} | {mv(m,'fpr_dark_at_indist1')*100:9.2f}% | {mv(m,'fpr_post_at_indist1')*100:9.2f}% | "
            f"{fpct(mv(m,'fpr_domains_at_indist1'),11)} | {fpct(mv(m,'fpr_domains_at_pool1'),12)} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:8.2f}% | {mv(m,'fpr_eka_at_pool1')*100:7.2f}% | "
            f"{fpct(mv(m,'crop_nat_fpr_pool1'),10)} | {fpct(mv(m,'crop_syn_tpr_pool1'),10)} | {q99_m:+8.2f}"
        )

    if mini_loao_res:
        rep.append("")
        rep.append("4. HEADLINE HARD-EVADER MINI-LOAO (UNSEEN ARCHITECTURE ZERO-SHOT TRANSFER, FOLD 0):")
        loao_show = ("v22_posneg_scr", "v24_head16_frozen", "v24_head5_init", "lora_158d_frzhead", "lora_158d_joint", "lora_158d_wise")
        hdr_l = f"  {'Held-Out Arch':<16} | " + " | ".join(f"{m[:18]:>18}" for m in loao_show)
        rep.append(hdr_l)
        rep.append("  " + "-" * (len(hdr_l) - 2))
        for arch_s in mini_arches:
            cols_l = [
                f"{mini_loao_res[arch_s][m]['auroc']:.3f} ({mini_loao_res[arch_s][m]['tpr_1pct_pool']*100:4.1f}%)"
                for m in loao_show
            ]
            rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>18}" for c in cols_l))

    rep.append("")
    rep.append("5. PER-CELL FNR @ 1% POOL FPR (= EVASION RATE, SORTED HARDEST -> EASIEST BY `lora_158d_joint`):")
    rep.append(
        f"  {'Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N':>4} | {'v2.2 FNR':>8} | "
        f"{'v24_H16':>8} | {'v24_Init':>8} | {'LoRA_Frz':>8} | {'LoRA_Jnt':>8} | {'LoRA_WiS':>8}"
    )
    rep.append("  " + "-" * 124)
    cell_rows = [
        (1.0 - float(np.mean(res_b_cells[c]["lora_158d_joint"]["tpr_1pct_pool"])), c) for c in clean_names
    ]
    cell_rows.sort(key=lambda x: -x[0])
    for _, cname in cell_rows:
        sp = cells[cname].spec
        vals_c = [
            (1.0 - float(np.mean(res_b_cells[cname][mk]["tpr_1pct_pool"]))) * 100.0
            for mk in ("v22_posneg_scr", "v24_head16_frozen", "v24_head5_init", "lora_158d_frzhead", "lora_158d_joint", "lora_158d_wise")
        ]
        rep.append(
            f"  {cname:<25} | {sp.arch:<11} | {sp.conditioning:<9} | {len(cells[cname].seqs):4d} | "
            + " | ".join(f"{v:7.1f}%" for v in vals_c)
        )

    rep.append("")
    rep.append(f"Completed in {time.time() - t_start:.1f}s.")
    report_text = "\n".join(rep) + "\n"
    print("\n" + report_text, flush=True)

    rep_out = Path(args.report_out)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(report_text, encoding="utf-8")

    shutil.rmtree(work_dir, ignore_errors=True)
    return {"winner_mode": winner_mode, "res_b": res_b, "mini_loao": mini_loao_res}


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train & benchmark PerTokenDetector v2.4 (158d Uncapped Head + ESM-2 L16-32 q,k,v LoRA).")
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
    ap.add_argument("--v22-global-drop-prob", type=float, default=0.30)
    ap.add_argument("--lora-global-drop-prob", type=float, default=0.55)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds", type=str, default=None, help="Comma-separated fold indices to run (e.g. '0' for fast pilot, None for all 0..n_folds-1)")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--oob-epochs", type=int, default=8)
    ap.add_argument("--head-warmup-epochs", type=int, default=5)
    ap.add_argument("--head-warmup-lr", type=float, default=1.2e-3)
    ap.add_argument("--tail-loss-weight", type=float, default=0.60)
    ap.add_argument("--label-smooth", type=float, default=0.02)
    ap.add_argument("--lora-start-layer", type=int, default=16)
    ap.add_argument("--lora-end-layer", type=int, default=32)
    ap.add_argument("--lora-projs", type=str, default="q_proj,k_proj,v_proj")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.10)
    ap.add_argument("--lora-epochs", type=int, default=5)
    ap.add_argument("--lora-micro-batch", type=int, default=32)
    ap.add_argument("--lora-lr", type=float, default=2.0e-4)
    ap.add_argument("--lora-head-lr", type=float, default=2.5e-5)
    ap.add_argument("--ckpt-every-n", type=int, default=2)
    ap.add_argument("--wise-alpha", type=float, default=0.50)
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
    ap.add_argument("--raw-cache-dir", type=str, default="/root/plm_gen/_v24_raw_cache")
    ap.add_argument("--checkpoint-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_4.pt"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--fold-checkpoints-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_4_folds.pt"))
    ap.add_argument("--oof-out", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_4.tsv"))
    ap.add_argument("--w55-stress-out", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_4.tsv"))
    ap.add_argument("--report-out", type=str, default=str(REPO_ROOT / "round2" / "train_lora_detector_v2_4_report.txt"))
    ap.add_argument("--worker-task-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--lora-subworker-pt", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--predict-fasta", type=str, default=None)
    ap.add_argument("--predict-out", "--out-tsv", dest="predict_out", type=str, default=None)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        ckpt_p = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_out)
        score_fasta_with_v24_checkpoint(
            checkpoint_path=ckpt_p,
            fasta_path=Path(args.predict_fasta),
            out_tsv=Path(args.predict_out) if args.predict_out else None,
            device=args.device,
            batch_size=args.eval_batch_size,
        )
        return
    run_v24_pipeline(args)


if __name__ == "__main__":
    main()
