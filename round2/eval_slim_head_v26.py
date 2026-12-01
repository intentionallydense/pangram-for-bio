#!/usr/bin/env python3
"""Apples-to-apples Stage-A (+ optional Stage-B LoRA) shootout of the pruned ~40k `SlimPerTokenDetector`
against the 230k `UncappedPerTokenDetector` (`v26_head16_frozen`) on the exact `v2.6` dataset.

What this script isolates (zero data/loss confounds — identical `v2.6` Fold-0, Wave-5.5, Wave-6, & LOAO splits):
  1. `v26_head16_frozen`  (230.2k params): Exact v2.6 baseline (`158d` + `1280d x_global`, 4-head attn + LN(583) + q_skip)
  2. `cut1_no_xglobal`    (148.1k params): Same `UncappedPerTokenDetector` on `158d` with `x_global` deleted (`d_global=0`)
  3. `cut2_clean152`      (147.3k params): Same `UncappedPerTokenDetector` (`d_global=0`) on `152d` clean token slice
                                           (drops `margin_lp`, `rank_mass`, `off24`, `off33`, `norm24`, `norm33`)
  4. `slim_158d`          ( 40.9k params): `SlimPerTokenDetector` (`d_model=112`, `k=5+25` depthwise conv + 4d monotonic
                                           `s_tok` pool) on all `158d` token features
  5. `slim_152d_pool3`    ( 40.2k params): `SlimPerTokenDetector` on `152d` clean features + `[mean, lse_0.7, lse_2.0]`
  6. `slim_152d_pool4`    ( 40.2k params): `SlimPerTokenDetector` on `152d` clean features + `[mean, lse_0.7, lse_2.0, win25_lse]`

Also evaluates 4-architecture Mini-LOAO (`PoET-2`, `EvoDiff`, `Dayhoff`, `ProtMamba` strictly held out across
Part-B, Wave-5.5, and Wave-6) on the exact same in-RAM `RawTokenCache`, and compares side-by-side against saved
`v2.6` reference predictions (`v26_head16_frozen`, `lora_r32_qkv_wise`, `lora_r32_qkv_ffn_bestep`).
"""
from __future__ import annotations

import argparse
import csv
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_pertoken_detector as base  # noqa: E402
import train_lora_detector_v2_4 as v24  # noqa: E402
import train_lora_detector_v2_6 as v26  # noqa: E402

SEED = base.SEED
D_EMB = base.D_EMB
D_TOK_158 = base.D_TOK

# Indices in 158d `DiffFoldTokenPreprocessor` kept by the clean 152d slice:
#   [0:64]    proj24     (64d)
#   [64:128]  proj33     (64d)
#   [128:148] lp20 / 5.0 (20d)
#   [148]     act_lp / 3 (1d)
#   -- drop [149] margin_lp / 3
#   [150]     ent_lp / 2.5 (1d)
#   -- drop [151] rank_mass (straight-through step)
#   -- drop [152:156] off24, off33, norm24, norm33 (unsigned norm scalars)
#   [156]     cos24_33   (1d)
#   [157]     delta33    (1d)
SLIM_152_INDICES: Tuple[int, ...] = tuple(
    list(range(0, 149)) + [150, 156, 157]
)
D_TOK_SLIM = len(SLIM_152_INDICES)
assert D_TOK_SLIM == 152, f"Expected 152 slim token dims, got {D_TOK_SLIM}"


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(1e-4, float(y))))


class SlimDiffFoldTokenPreprocessor(nn.Module):
    """Clean `152d` differentiable token preprocessor with zero `x_global`, zero unsigned norms
    (`off24/off33/norm24/norm33`), and zero straight-through `rank_mass`.

    Uses PCA-initialized `Linear(1280 -> 64, bias=False)` modules (`proj24_lin`, `proj33_lin`) so
    Stage A matches `DiffFoldTokenPreprocessor[..., SLIM_152_INDICES]` to `< 1e-6`, while Stage-B
    LoRA can optionally unfreeze `proj24_lin` / `proj33_lin` at a small LR.
    """

    def __init__(self, n_pcs: int = 64, d_emb: int = D_EMB):
        super().__init__()
        self.n_pcs = int(n_pcs)
        self.d_emb = int(d_emb)
        self.d_tok = 2 * self.n_pcs + 24  # 152

        self.register_buffer("mu_24", torch.zeros(20, d_emb))
        self.register_buffer("mu_33", torch.zeros(20, d_emb))
        self.register_buffer("M24", torch.zeros(d_emb))
        self.register_buffer("M33", torch.zeros(d_emb))
        self.register_buffer("mu_f152", torch.zeros(20, self.d_tok))

        self.proj24_lin = nn.Linear(d_emb, n_pcs, bias=False)
        self.proj33_lin = nn.Linear(d_emb, n_pcs, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_fold_preprocessor(cls, prep_158: nn.Module) -> "SlimDiffFoldTokenPreprocessor":
        sd = prep_158.state_dict()
        inst = cls(n_pcs=sd["W24"].size(1), d_emb=sd["W24"].size(0))
        with torch.no_grad():
            inst.mu_24.copy_(sd["mu_24"].float())
            inst.mu_33.copy_(sd["mu_33"].float())
            inst.M24.copy_(sd["M24"].float())
            inst.M33.copy_(sd["M33"].float())
            w24_eff = (sd["W24"].float() / sd["SD24"].float().unsqueeze(0)).T.contiguous()
            w33_eff = (sd["W33"].float() / sd["SD33"].float().unsqueeze(0)).T.contiguous()
            inst.proj24_lin.weight.copy_(w24_eff)
            inst.proj33_lin.weight.copy_(w33_eff)
            idx_t = torch.tensor(SLIM_152_INDICES, dtype=torch.long, device=sd["mu_f158"].device)
            inst.mu_f152.copy_(sd["mu_f158"].float().index_select(1, idx_t))
        for p in inst.parameters():
            p.requires_grad_(False)
        return inst

    def set_projection_trainable(self, trainable: bool) -> None:
        for p in self.proj24_lin.parameters():
            p.requires_grad_(trainable)
        for p in self.proj33_lin.parameters():
            p.requires_grad_(trainable)

    def forward(
        self,
        t24: torch.Tensor,
        t33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        eps = 1e-8
        t24_f = t24.float()
        t33_f = t33.float()
        lp20_f = lp20.float()
        mask_f = mask.unsqueeze(-1).float()
        p20 = torch.exp(lp20_f)

        c24 = t24_f - self.mu_24[aa_ids]
        c33 = t33_f - self.mu_33[aa_ids]

        proj24 = self.proj24_lin(c24 - self.M24)
        proj33 = self.proj33_lin(c33 - self.M33)

        norm24_raw = torch.sqrt(torch.sum(c24 ** 2, dim=-1, keepdim=True) + eps)
        norm33_raw = torch.sqrt(torch.sum(c33 ** 2, dim=-1, keepdim=True) + eps)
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
        ent_lp = -torch.sum(p20 * lp20_f, dim=-1, keepdim=True)

        f_tok = torch.cat(
            [
                proj24,
                proj33,
                lp20_f / 5.0,
                act_lp / 3.0,
                ent_lp / 2.5,
                cos24_33,
                delta33,
            ],
            dim=-1,
        )
        x_tok = (f_tok - self.mu_f152[aa_ids]) * mask_f
        return x_tok, None


class SlimPerTokenDetector(nn.Module):
    """Pruned ~40k-parameter single-bottleneck residue + segment detector.

    Deletes:
      - `x_global` / `global_proj` (82k params — family-shortcut bias)
      - 4-head gated attention + `LayerNorm(583)` + `bottleneck` + `0.35 * q_skip` (110k params)
      - Non-monotonic / scaffold-penalizing quantiles (`s_std`, `bot_hi`, `bot_mid`, `frac_pos`)

    Keeps a single 100% residue-attributable path:
      x_tok -> Linear+LN+GELU -> Dual Depthwise Conv1d (k=5 motif + k=25 segment) -> Uncapped 2-layer Token MLP
            -> s_tok (B, L) -> Monotonic shift-equivariant pooling ([s_mean, lse_0.7, lse_2.0, optional win25_lse])
            -> s_seq (B,)
    """

    def __init__(
        self,
        d_in: int = D_TOK_SLIM,
        d_model: int = 112,
        dropout: float = 0.20,
        seg_kernel: int = 25,
        use_win25_pool: bool = True,
    ):
        super().__init__()
        assert seg_kernel % 2 == 1 and seg_kernel >= 5
        self.d_in = int(d_in)
        self.d_global = 0
        self.d_model = int(d_model)
        self.seg_kernel = int(seg_kernel)
        self.use_win25_pool = bool(use_win25_pool)

        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dw_conv5 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=5, padding=2, groups=self.d_model
        )
        self.dw_conv_seg = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.seg_kernel,
            padding=self.seg_kernel // 2,
            groups=self.d_model,
        )
        self.pw_conv = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        d_mid = max(32, self.d_model // 2)
        self.tok_head = nn.Sequential(
            nn.Linear(self.d_model, d_mid),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_mid, 1),
        )

        init_weights = [0.40, 0.25, 0.15, 0.20] if self.use_win25_pool else [0.45, 0.35, 0.20]
        self.n_pool = len(init_weights)
        self.pool_raw_w = nn.Parameter(torch.tensor([_inv_softplus(w) for w in init_weights], dtype=torch.float32))
        self.pool_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def pool_weights_detached(self) -> List[float]:
        return [float(x) for x in F.softplus(self.pool_raw_w.detach()).cpu().tolist()]

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del x_global  # intentionally unused: zero global family shortcut
        mask_f = mask.unsqueeze(-1).float()
        h = self.in_proj(x_tok) * mask_f
        h_t = h.transpose(1, 2)
        h_conv = (self.dw_conv5(h_t) + self.dw_conv_seg(h_t)).transpose(1, 2) * mask_f
        h = h + self.pw_conv(h_conv) * mask_f

        s_tok = self.tok_head(h).squeeze(-1)

        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        log_len = torch.log(lengths)
        s_mean = (s_tok * mask.float()).sum(dim=1, keepdim=True) / lengths

        s_pos = s_tok.masked_fill(~mask, -1e4)
        lse_mid = (torch.logsumexp(s_pos * 0.7, dim=1, keepdim=True) - log_len) / 0.7
        lse_hi = (torch.logsumexp(s_pos * 2.0, dim=1, keepdim=True) - log_len) / 2.0

        if self.use_win25_pool:
            pad_w = self.seg_kernel // 2
            m_1d = mask.float().unsqueeze(1)
            s_1d = (s_tok * mask.float()).unsqueeze(1)
            # Sum via avg_pool1d(..., count_include_pad=True) cancels constant kernel factor cleanly
            win_num = F.avg_pool1d(s_1d, kernel_size=self.seg_kernel, stride=1, padding=pad_w, count_include_pad=True)
            win_den = F.avg_pool1d(m_1d, kernel_size=self.seg_kernel, stride=1, padding=pad_w, count_include_pad=True)
            s_win = (win_num / win_den.clamp(min=1e-6)).squeeze(1)
            s_win_pos = s_win.masked_fill(~mask, -1e4)
            win_lse = (torch.logsumexp(s_win_pos * 1.5, dim=1, keepdim=True) - log_len) / 1.5
            p_feats = torch.cat([s_mean, lse_mid, lse_hi, win_lse], dim=-1)
        else:
            p_feats = torch.cat([s_mean, lse_mid, lse_hi], dim=-1)

        w_pos = F.softplus(self.pool_raw_w)
        s_seq = torch.matmul(p_feats, w_pos) + self.pool_bias
        return s_seq, p_feats, s_tok


def count_trainable_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters() if p.requires_grad)


def train_slim_head_cpu_stream(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    labels: np.ndarray,
    train_slots: torch.Tensor | np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    col_indices: Optional[Sequence[int]] = None,
    d_model: int = 112,
    dropout: float = 0.20,
    seg_kernel: int = 25,
    use_win25_pool: bool = True,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-2,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    nat_quantile: float = 0.985,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
    device: Optional[str | torch.device] = None,
    seed: int = SEED,
) -> Tuple[SlimPerTokenDetector, float]:
    """VRAM-safe CPU-streaming trainer for `SlimPerTokenDetector` matching `train_v26_uncapped_head`'s
    exact shuffle RNG, `RunningNatQuantileTracker`, and `compute_v24_tail_loss` objective.
    """
    dev_t = torch.device(device) if device is not None else tok_feats.device
    src_dev = tok_feats.device

    torch.manual_seed(seed)
    if dev_t.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    col_idx_dev = (
        torch.tensor(list(col_indices), dtype=torch.long, device=dev_t)
        if col_indices is not None
        else None
    )
    d_in = len(col_indices) if col_indices is not None else int(tok_feats.size(-1))

    net = SlimPerTokenDetector(
        d_in=d_in,
        d_model=d_model,
        dropout=dropout,
        seg_kernel=seg_kernel,
        use_win25_pool=use_win25_pool,
    ).to(dev_t)

    decay_params: List[nn.Parameter] = []
    nodecay_params: List[nn.Parameter] = []
    pool_params: List[nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("pool_raw_w", "pool_bias"):
            pool_params.append(p)
        elif p.ndim <= 1 or name.endswith(".bias") or ".1." in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)

    param_groups = [
        {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
        {"params": nodecay_params, "lr": lr, "weight_decay": 0.0},
        {"params": pool_params, "lr": lr * 2.5, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)

    slots_src = torch.as_tensor(train_slots, dtype=torch.long, device=src_dev)
    N = int(slots_src.numel())
    y_t = torch.tensor(labels, device=dev_t, dtype=torch.float32)
    w_t = torch.tensor(sample_weights, device=dev_t, dtype=torch.float32) if sample_weights is not None else None
    tracker = v24.RunningNatQuantileTracker(maxlen=2048, quantile=nat_quantile, init_tau=1.5)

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
            if col_idx_dev is not None:
                bx = bx.index_select(-1, col_idx_dev)
            bm = tok_mask[rows].to(device=dev_t, non_blocking=True)
            by = y_t[sel_dev]
            bw = w_t[sel_dev] if w_t is not None else None

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, None)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths

            tracker.record_microbatch_detached(s_seq, by)
            loss = v24.compute_v24_tail_loss(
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


def train_uncapped_ablation_cpu_stream(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: Optional[torch.Tensor],
    labels: np.ndarray,
    train_slots: torch.Tensor | np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    col_indices: Optional[Sequence[int]] = None,
    use_global: bool = True,
    epochs: int = 16,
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
) -> Tuple[v24.UncappedPerTokenDetector, float]:
    """Train `UncappedPerTokenDetector` with optional `d_global=0` (`cut1_no_xglobal`) and optional
    `col_indices=SLIM_152_INDICES` (`cut2_clean152`). When `use_global=True` and `col_indices=None`,
    reproduces `v26.train_v26_uncapped_head` (`v26_head16_frozen`) bit-for-bit!
    """
    dev_t = torch.device(device) if device is not None else tok_feats.device
    src_dev = tok_feats.device

    torch.manual_seed(seed)
    if dev_t.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.RandomState(seed)

    col_idx_dev = (
        torch.tensor(list(col_indices), dtype=torch.long, device=dev_t)
        if col_indices is not None
        else None
    )
    d_in = len(col_indices) if col_indices is not None else int(tok_feats.size(-1))
    d_glob = int(x_global.size(-1)) if (use_global and x_global is not None) else 0

    net = v24.UncappedPerTokenDetector(
        d_in=d_in,
        d_global=d_glob,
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
    tracker = v24.RunningNatQuantileTracker(maxlen=2048, quantile=nat_quantile, init_tau=1.5)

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
            if col_idx_dev is not None:
                bx = bx.index_select(-1, col_idx_dev)
            bm = tok_mask[rows].to(device=dev_t, non_blocking=True)
            bg = (
                x_global[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
                if (d_glob > 0 and x_global is not None)
                else None
            )
            by = y_t[sel_dev]
            bw = w_t[sel_dev] if w_t is not None else None

            opt.zero_grad(set_to_none=True)
            s_seq, _, s_tok = net(bx, bm, bg)
            lengths = bm.sum(dim=1).clamp(min=1).float()
            s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths

            tracker.record_microbatch_detached(s_seq, by)
            loss = v24.compute_v24_tail_loss(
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


@torch.no_grad()
def predict_head_cpu_stream(
    net: nn.Module,
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    x_global: Optional[torch.Tensor],
    slots: np.ndarray,
    col_indices: Optional[Sequence[int]] = None,
    batch_size: int = 512,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    net.eval()
    dev_t = torch.device(device)
    src_dev = tok_feats.device
    slots_src = torch.as_tensor(slots, dtype=torch.long, device=src_dev)
    col_idx_dev = (
        torch.tensor(list(col_indices), dtype=torch.long, device=dev_t)
        if col_indices is not None
        else None
    )
    N = int(slots_src.numel())
    if N == 0:
        return np.empty(0, dtype=np.float32)
    out = np.zeros(N, dtype=np.float32)
    for st in range(0, N, batch_size):
        en = min(N, st + batch_size)
        rows = slots_src[st:en]
        bx = tok_feats[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
        if col_idx_dev is not None:
            bx = bx.index_select(-1, col_idx_dev)
        bm = tok_mask[rows].to(device=dev_t, non_blocking=True)
        bg = (
            x_global[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
            if (x_global is not None and getattr(net, "d_global", 0) > 0)
            else None
        )
        s_seq, _, _ = net(bx, bm, bg)
        out[st:en] = s_seq.float().cpu().numpy()
    return out


def fit_and_score_all_heads_on_split(
    raw_cache: base.RawTokenCache,
    embs_trim_all: np.ndarray,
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
    save_ckpt_bundle: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build the exact `v2.6` Stage-A training split + CPU-resident `158d` token tensor once,
    then fit all 6 frozen head variants on the identical sequences, weights, and RNG seeds!
    """
    t0 = time.time()
    tr_global, y_tr = base.augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)
    if all_wave6_views:
        assert all_wave6_views.isdisjoint(eval_global.tolist()), f"{label_tag}: Wave-6 leaked into eval_global!"
        assert all_wave6_views.isdisjoint(tr_global.tolist()), f"{label_tag}: Wave-6 leaked into tr_global!"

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
        assert forbidden_test_views.isdisjoint(pool_all_views.tolist()), f"{label_tag}: test/held-arch view in pool!"
        assert forbidden_test_views.isdisjoint(tr_global.tolist()), f"{label_tag}: test/held-arch view in tr_global!"

    concat_u = np.concatenate([tr_global, eval_global, pool_all_views])
    _, first_pos = np.unique(concat_u, return_index=True)
    union_idx = concat_u[np.sort(first_pos)].astype(np.int64)

    slot_of_global = np.full(len(embs_trim_all), -1, dtype=np.int64)
    slot_of_global[union_idx] = np.arange(len(union_idx), dtype=np.int64)
    tr_slots_np = slot_of_global[tr_global]
    ev_slots_np = slot_of_global[eval_global]

    # Step 1: OOB teacher (`net_v21`) + exact `V26ExpandedSplitBundle`
    prep_158, union_tok_cpu, union_mask_cpu = v26.fit_fold_preprocessor_cpu_tensors(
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

    net_v21 = v26.train_pertoken_detector_cpu_stream(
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

    split_bundle = v26.build_v26_expanded_posneg_and_oob_split(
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

    v26_pn_views = union_idx[split_bundle.v26_pn_slots]
    oob_val_all = np.concatenate([split_bundle.oob_val_nat_global, split_bundle.oob_val_syn_global])
    if forbidden_test_views is not None:
        assert forbidden_test_views.isdisjoint(v26_pn_views.tolist()), f"{label_tag}: test/held-arch view in v26_posneg!"
        assert forbidden_test_views.isdisjoint(oob_val_all.tolist()), f"{label_tag}: test/held-arch view in OOB val!"

    del union_tok_cpu, union_mask_cpu, emb_u_cpu, net_v21, prep_158
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    # Step 2: Materialize exact v2.6 in-span 158d tensors on CPU
    prep_v26, union_tok_v26_cpu, union_mask_v26_cpu = v26.fit_v26_fold_preprocessor_and_tensors(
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

    base_seed = SEED + 1010 + seed_offset
    common_kw = dict(
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        lr=args.head_warmup_lr,
        tail_weight=args.tail_loss_weight,
        label_smooth=args.label_smooth,
        nat_quantile=0.985,
        syn_margin=0.80,
        nat_tail_mult=3.5,
        device=split_device,
        seed=base_seed,
    )

    logits_out: Dict[str, np.ndarray] = {}
    param_counts: Dict[str, int] = {}
    pool_summaries: Dict[str, Dict[str, Any]] = {}
    saved_states: Dict[str, Any] = {}

    oob_nat_slots = slot_of_global[split_bundle.oob_val_nat_global] if len(split_bundle.oob_val_nat_global) > 0 else np.empty(0, dtype=np.int64)
    oob_syn_slots = slot_of_global[split_bundle.oob_val_syn_global] if len(split_bundle.oob_val_syn_global) > 0 else np.empty(0, dtype=np.int64)
    oob_metrics_by_mode: Dict[str, Dict[str, float]] = {}

    def _eval_and_record(m_key: str, net_m: nn.Module, cols: Optional[Sequence[int]], use_g: bool) -> None:
        t_ev = time.time()
        param_counts[m_key] = count_trainable_params(net_m)
        xg = emb_u_v26_cpu if use_g else None
        logits_out[m_key] = predict_head_cpu_stream(
            net_m, union_tok_v26_cpu, union_mask_v26_cpu, xg, slots=ev_slots_np, col_indices=cols, device=split_device
        )
        if len(oob_nat_slots) > 0 and len(oob_syn_slots) > 0:
            sn = predict_head_cpu_stream(
                net_m, union_tok_v26_cpu, union_mask_v26_cpu, xg, slots=oob_nat_slots, col_indices=cols, device=split_device
            )
            ss = predict_head_cpu_stream(
                net_m, union_tok_v26_cpu, union_mask_v26_cpu, xg, slots=oob_syn_slots, col_indices=cols, device=split_device
            )
            oob_m = v26.compute_oob_val_metrics(sn, ss, split_bundle.oob_val_syn_cell_ids)
        else:
            oob_m = {}
        oob_metrics_by_mode[m_key] = oob_m
        if isinstance(net_m, SlimPerTokenDetector):
            pool_summaries[m_key] = {
                "pool_weights": net_m.pool_weights_detached(),
                "pool_bias": float(net_m.pool_bias.detach().cpu().item()),
            }
        if save_ckpt_bundle:
            saved_states[m_key] = {k: v.detach().cpu().clone() for k, v in net_m.state_dict().items()}
        oob_str = (
            f"oob_tpr1={oob_m['oob_tpr1']*100:5.2f}% oob_q99={oob_m['oob_nat_q99']:+.2f}"
            if oob_m
            else "oob=n/a"
        )
        print(
            f"    [{label_tag}] {m_key:<20} | params={param_counts[m_key]:7,d} | {oob_str} | eval={time.time()-t_ev:.1f}s",
            flush=True,
        )

    # 1. Exact v2.6 baseline (`230,224` params)
    net_base, _ = train_uncapped_ablation_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        emb_u_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=None,
        use_global=True,
        global_drop_prob=args.lora_global_drop_prob,
        **common_kw,
    )
    _eval_and_record("v26_head16_repro", net_base, cols=None, use_g=True)
    del net_base

    # 2. Cut #1 only: delete `x_global` (`148,112` params)
    net_c1, _ = train_uncapped_ablation_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        None,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=None,
        use_global=False,
        **common_kw,
    )
    _eval_and_record("cut1_no_xglobal", net_c1, cols=None, use_g=False)
    del net_c1

    # 3. Cut #1 + Cut #2/#3: `152d` clean slice without `off/norm/rank_mass/margin_lp` (`147,344` params)
    net_c2, _ = train_uncapped_ablation_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        None,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=SLIM_152_INDICES,
        use_global=False,
        **common_kw,
    )
    _eval_and_record("cut2_clean152", net_c2, cols=SLIM_152_INDICES, use_g=False)
    del net_c2

    # 4. Slim head (`~40.9k` params) on full `158d` token features
    net_s158, _ = train_slim_head_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=None,
        d_model=args.slim_d_model,
        dropout=args.slim_dropout,
        seg_kernel=args.slim_seg_kernel,
        use_win25_pool=True,
        **common_kw,
    )
    _eval_and_record("slim_158d_pool4", net_s158, cols=None, use_g=False)
    del net_s158

    # 5. Slim head (`~40.2k` params) on `152d` clean features + 3-stat pool `[mean, lse_0.7, lse_2.0]`
    net_s152_p3, _ = train_slim_head_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=SLIM_152_INDICES,
        d_model=args.slim_d_model,
        dropout=args.slim_dropout,
        seg_kernel=args.slim_seg_kernel,
        use_win25_pool=False,
        **common_kw,
    )
    _eval_and_record("slim_152d_pool3", net_s152_p3, cols=SLIM_152_INDICES, use_g=False)
    del net_s152_p3

    # 6. Slim head (`~40.2k` params) on `152d` clean features + 4-stat pool (`+win25_lse`)
    net_s152_p4, _ = train_slim_head_cpu_stream(
        union_tok_v26_cpu,
        union_mask_v26_cpu,
        split_bundle.v26_pn_labels,
        train_slots=split_bundle.v26_pn_slots,
        sample_weights=split_bundle.v26_pn_weights,
        col_indices=SLIM_152_INDICES,
        d_model=args.slim_d_model,
        dropout=args.slim_dropout,
        seg_kernel=args.slim_seg_kernel,
        use_win25_pool=True,
        **common_kw,
    )
    _eval_and_record("slim_152d_pool4", net_s152_p4, cols=SLIM_152_INDICES, use_g=False)
    del net_s152_p4

    slim_prep = SlimDiffFoldTokenPreprocessor.from_fold_preprocessor(prep_v26)
    prep_slim_sd = {k: v.detach().cpu().clone() for k, v in slim_prep.state_dict().items()} if save_ckpt_bundle else {}
    prep_158_sd = {k: v.detach().cpu().clone() for k, v in prep_v26.state_dict().items()} if save_ckpt_bundle else {}

    del union_tok_v26_cpu, union_mask_v26_cpu, emb_u_v26_cpu, prep_v26, slim_prep
    gc.collect()
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    print(f"  [{label_tag}] Completed 6-head Stage-A shootout in {time.time() - t0:.1f}s.", flush=True)
    return logits_out, {
        "param_counts": param_counts,
        "oob_metrics": oob_metrics_by_mode,
        "pool_summaries": pool_summaries,
        "saved_states": saved_states,
        "prep_slim_sd": prep_slim_sd,
        "prep_158_sd": prep_158_sd,
        "n_train_views": int(len(v26_pn_views)),
        "n_neg_canon": int(split_bundle.n_total_neg_canon_v26),
        "n_w55_mined": int(split_bundle.n_mined_w55_v26),
        "n_w6_mined": int(split_bundle.n_mined_w6_v26),
    }


def load_ref_tsv_scores(
    oof_tsv: Path,
    w55_tsv: Path,
    col_name: str,
    n_total_eval_space: int,
    n_locked_benchmark: int,
) -> Optional[np.ndarray]:
    if not oof_tsv.is_file() or not w55_tsv.is_file():
        return None
    arr = np.full(n_total_eval_space, np.nan, dtype=np.float32)
    with oof_tsv.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        if rdr.fieldnames is None or col_name not in rdr.fieldnames:
            return None
        for row in rdr:
            gi = int(row["global_idx"])
            v = row[col_name]
            if v and v != "nan" and gi < n_total_eval_space:
                arr[gi] = float(v)
    with w55_tsv.open("r", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        if rdr.fieldnames is None or col_name not in rdr.fieldnames:
            return None
        for idx_r, row in enumerate(rdr):
            v = row[col_name]
            pos = n_locked_benchmark + idx_r
            if v and v != "nan" and pos < n_total_eval_space:
                arr[pos] = float(v)
    return arr


def build_argparser() -> argparse.ArgumentParser:
    ap = v26.build_argparser()
    ap.description = "Apples-to-apples Stage-A shootout: 230k UncappedPerTokenDetector vs ~40k SlimPerTokenDetector on v2.6 data."
    ap.add_argument("--slim-d-model", type=int, default=112)
    ap.add_argument("--slim-dropout", type=float, default=0.20)
    ap.add_argument("--slim-seg-kernel", type=int, default=25)
    ap.add_argument(
        "--v26-ref-oof",
        type=str,
        default=str(REPO_ROOT / "round2" / "oof_predictions_v2_6.tsv"),
    )
    ap.add_argument(
        "--v26-ref-w55",
        type=str,
        default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_6.tsv"),
    )
    ap.add_argument(
        "--slim-report-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "eval_slim_head_v26_report.txt"),
    )
    ap.add_argument(
        "--slim-preds-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "slim_head_v26_predictions.tsv"),
    )
    ap.add_argument(
        "--slim-ckpt-out",
        type=str,
        default=str(REPO_ROOT / "round2" / "checkpoints" / "slim_head_v26_fold0.pt"),
    )
    return ap


def run_slim_head_shootout(args: argparse.Namespace) -> None:
    t_start = time.time()
    nat_fasta_path = Path(args.natural_fasta) if args.natural_fasta else None
    wave5_dir = Path(args.wave5_dir) if args.wave5_dir else None
    if wave5_dir is not None and not wave5_dir.is_absolute():
        wave5_dir = REPO_ROOT / wave5_dir
    wave55_dir = Path(args.wave55_dir) if args.wave55_dir else None
    if wave55_dir is not None and not wave55_dir.is_absolute():
        wave55_dir = REPO_ROOT / wave55_dir
    aux_nat_path = v26.resolve_aux_natural_fasta(args.aux_natural_fasta)
    wave6_dir = v26.resolve_wave6_dir(args.wave6_dir)
    caps_by_stratum, fallback_cap = v26.parse_aux_nat_caps(args.aux_nat_caps, args.aux_nat_fallback_cap)

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta_path, wave5_dir=wave5_dir)
    clean_names = list(cells.keys())
    dropped_w3 = base.filter_wave3_near_nat_90(cells)
    print(
        f"[SlimShootout] {len(clean_names)} clean Part-B synthetic cells "
        f"({sum(len(cells[n].seqs) for n in clean_names)} seqs, dropped_w3={dropped_w3}) + {len(nat.seqs)} naturals",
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
    w55_eval_local_slices: Dict[str, np.ndarray] = {}
    cur_w55_eval = n_locked_benchmark
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        w55_mine_offsets[cname] = np.arange(cur, cur + len(wp.mine_seqs), dtype=np.int64)
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_eval_offsets[cname] = np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64)
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)
        if len(wp.eval_seqs) > 0:
            w55_eval_local_slices[cname] = np.arange(cur_w55_eval, cur_w55_eval + len(wp.eval_seqs), dtype=np.int64)
            cur_w55_eval += len(wp.eval_seqs)
    n_eval_ref_space = cur_w55_eval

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

    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        extract_devs = (
            [f"cuda:{i}" for i in range(max(1, min(args.num_gpus, n_gpus)))]
            if args.num_gpus > 0
            else [f"cuda:{i}" for i in range(max(1, n_gpus))]
        )
        primary_dev = extract_devs[0]
    else:
        extract_devs = [args.device]
        primary_dev = args.device

    indist_idx = np.asarray(nat.stratum_indices.get("Pre2021_InDist", []), dtype=np.int64)
    raw_cache, embs_trim_all, _view_specs = v24.extract_v24_raw_cache(
        all_seqs,
        n_naturals=len(nat.seqs),
        devices=extract_devs,
        batch_size=args.extract_batch_size,
        k_basis=256,
        samples_per_nat=20,
        trim_mode="pre_esm",
        crop_jitter_prob=args.crop_jitter_prob,
        indist_nat_indices=indist_idx if len(indist_idx) > 0 else None,
        strip_tags=True,
    )

    N_FOLDS = int(args.n_folds)
    fold_scale_cv = (N_FOLDS - 1) / float(N_FOLDS)
    nat_folds = base.get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    syn_folds = base.per_cell_folds(cells, clean_names, n_folds=N_FOLDS, seed=SEED)
    crop_map = raw_cache.crop_view_of

    all_w6_views: set[int] = set()
    if wave6_offsets:
        w6_all_g = np.concatenate([wave6_offsets[c] for c in wave6_cell_names if len(wave6_offsets[c]) > 0])
        if len(w6_all_g) > 0:
            w6_crops = crop_map[w6_all_g][crop_map[w6_all_g] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
            all_w6_views = set(int(x) for x in np.concatenate([w6_all_g, w6_crops]).tolist())

    def _unselected_partb(allowed_cells: Sequence[str], tr_sub_map: Dict[str, np.ndarray], picked_syn_g: np.ndarray) -> Dict[str, np.ndarray]:
        picked_set = set(int(x) for x in picked_syn_g.tolist())
        out_u: Dict[str, np.ndarray] = {}
        for cname in allowed_cells:
            cand_g = cell_global_offsets[cname][tr_sub_map[cname]]
            rem = np.array([int(g) for g in cand_g if int(g) not in picked_set], dtype=np.int64)
            if len(rem) > 0:
                out_u[cname] = rem
        return out_u

    def _anchor_counts(anchor_syn_g: np.ndarray) -> Dict[str, int]:
        anc_set = set(int(x) for x in anchor_syn_g.tolist())
        return {cname: int(sum(1 for g in cell_global_offsets[cname] if int(g) in anc_set)) for cname in clean_names}

    def _build_elig_dicts(fold_scale: float, exclude_arch: Optional[str], anchor_counts: Dict[str, int]):
        w55_v22 = {
            c: (w55_mine_offsets[c], max(1, int(round(w55_pools[c].mined_cap_full * fold_scale))))
            for c in w55_cell_names
            if exclude_arch is None or w55_pools[c].arch != exclude_arch
        }
        v22_cap = max(1, int(round(float(args.aux_nat_v22_cap_per_stratum) * fold_scale)))
        aux_v22 = (
            {s: (aux_nat_offsets[s], v22_cap) for s in aux_nat_strata_names if s in base.AUX_NAT_STRATA_ORDER}
            if aux_nat_pools
            else None
        )
        if aux_v22 is not None and not aux_v22:
            aux_v22 = {s: (aux_nat_offsets[s], v22_cap) for s in aux_nat_strata_names}

        w55_active = [c for c in w55_cell_names if exclude_arch is None or w55_pools[c].arch != exclude_arch]
        w6_active = [c for c in wave6_cell_names if exclude_arch is None or wave6_pools[c].arch != exclude_arch]
        w55_caps_5a, w6_caps_5a = v26.compute_v26_syn_cell_budgets(
            w55_avail_by_cell={c: len(w55_mine_offsets[c]) for c in w55_active},
            w6_avail_by_cell={c: len(wave6_offsets[c]) for c in w6_active},
            anchor_counts_by_cell=anchor_counts,
            fold_scale=fold_scale,
            total_caps_full=v26.DEFAULT_V26_SYN_CELL_TOTAL_CAPS_FULL,
            w55_oob_frac=float(args.oob_val_w55_frac),
            w6_cli_cap_per_cell=int(args.wave6_cap_per_cell),
        )
        w55_v26 = {c: (w55_mine_offsets[c], int(w55_caps_5a.get(c, 0))) for c in w55_active}
        w6_v26 = {c: (wave6_offsets[c], int(w6_caps_5a.get(c, 0))) for c in w6_active}
        aux_v26 = (
            {s: (aux_nat_offsets[s], max(1, int(round(aux_nat_pools[s].mined_cap_full * fold_scale)))) for s in aux_nat_strata_names}
            if aux_nat_pools
            else None
        )
        return w55_v22, aux_v22, w55_v26, w6_v26, aux_v26

    # --- 1. Fold-0 Part-B + Wave-5.5 Head Shootout ---
    fi = 0
    nat_tr0, nat_te0 = nat_folds[fi]
    rng_f0 = np.random.RandomState(SEED + 7 * fi)
    tr_sub0 = {n: syn_folds[n][fi][0] for n in clean_names}
    syn_tr0_global = base.sample_weighted_cell_indices(
        clean_names, cells, cell_global_offsets, 0, rng_f0, subset_indices=tr_sub0, sampling_mode="tiered", n_folds=N_FOLDS
    )
    unsel_pb0 = _unselected_partb(clean_names, tr_sub0, syn_tr0_global)
    tr0_global = np.concatenate([syn_tr0_global, nat_global_idx[nat_tr0]])
    y_tr0 = np.r_[np.ones(len(syn_tr0_global)), np.zeros(len(nat_tr0))]

    syn_te0_by_cell = {c: cell_global_offsets[c][syn_folds[c][fi][1]] for c in clean_names}
    syn_te0_all = np.concatenate([syn_te0_by_cell[c] for c in clean_names])
    nat_te0_global = nat_global_idx[nat_te0]

    syn_te0_crops = crop_map[syn_te0_all][crop_map[syn_te0_all] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
    nat_te0_crops = crop_map[nat_te0_global][crop_map[nat_te0_global] >= 0] if crop_map is not None else np.empty(0, dtype=np.int64)
    w55_ev_crops = (
        crop_map[w55_all_eval_global][crop_map[w55_all_eval_global] >= 0]
        if (crop_map is not None and len(w55_all_eval_global) > 0)
        else np.empty(0, dtype=np.int64)
    )
    forbidden_te0 = set(
        np.concatenate([syn_te0_all, nat_te0_global, syn_te0_crops, nat_te0_crops, w55_all_eval_global, w55_ev_crops]).tolist()
    )
    eval_f0_global = np.concatenate([syn_te0_all, nat_te0_global, w55_all_eval_global])
    w55_v22_0, aux_v22_0, w55_v26_0, w6_v26_0, aux_v26_0 = _build_elig_dicts(
        fold_scale_cv, exclude_arch=None, anchor_counts=_anchor_counts(syn_tr0_global)
    )

    print("\n=== [1/2] Running Fold-0 Stage-A Head Shootout (6 Frozen Heads on Identical v2.6 Data) ===", flush=True)
    f0_logits, f0_meta = fit_and_score_all_heads_on_split(
        raw_cache=raw_cache,
        embs_trim_all=embs_trim_all,
        nat_global_idx=nat_global_idx,
        nat_tr_local=nat_tr0,
        tr_global_base=tr0_global,
        y_tr_base=y_tr0,
        anchor_syn_global=syn_tr0_global,
        unselected_partb_tr_by_cell=unsel_pb0,
        eval_global=eval_f0_global,
        w55_elig_v22=w55_v22_0,
        aux_elig_v22=aux_v22_0,
        w55_elig_v26=w55_v26_0,
        wave6_elig_v26=w6_v26_0,
        aux_elig_v26=aux_v26_0,
        all_wave6_views=all_w6_views,
        forbidden_test_views=forbidden_te0,
        args=args,
        split_device=primary_dev,
        seed_offset=fi,
        label_tag="PartB-Fold0",
        save_ckpt_bundle=True,
    )

    # Save Fold-0 checkpoint bundle (both `slim_152d_pool3` and `slim_152d_pool4` + `SlimDiffFoldTokenPreprocessor`)
    if args.slim_ckpt_out:
        ckpt_p = Path(args.slim_ckpt_out)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.6_slim_shootout",
                "slim_152_indices": list(SLIM_152_INDICES),
                "slim_d_model": int(args.slim_d_model),
                "slim_seg_kernel": int(args.slim_seg_kernel),
                "param_counts": f0_meta["param_counts"],
                "pool_summaries": f0_meta["pool_summaries"],
                "oob_metrics": f0_meta["oob_metrics"],
                "prep_slim_state_dict": f0_meta["prep_slim_sd"],
                "prep_158_state_dict": f0_meta["prep_158_sd"],
                "head_state_dicts": f0_meta["saved_states"],
            },
            ckpt_p,
        )
        print(f"[saved] Fold-0 slim shootout checkpoint bundle -> {ckpt_p}", flush=True)

    # --- 2. 4-Architecture Mini-LOAO Shootout ---
    loao_archs = (
        [a.strip() for a in args.mini_loao_archs.split(",") if a.strip()]
        if not args.skip_loao
        else []
    )
    loao_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    if loao_archs:
        print(f"\n=== [2/2] Running Fold-0 Mini-LOAO Head Shootout across Unseen Generators: {loao_archs} ===", flush=True)
        for held_arch in loao_archs:
            tr_cells_l = [n for n in clean_names if cells[n].spec.arch != held_arch]
            te_cells_l = [n for n in clean_names if cells[n].spec.arch == held_arch]
            if not te_cells_l:
                continue
            rng_l = np.random.RandomState(SEED + 100 * fi)
            tr_sub_l = {n: syn_folds[n][fi][0] for n in tr_cells_l}
            syn_tr_l = base.sample_weighted_cell_indices(
                tr_cells_l, cells, cell_global_offsets, 0, rng_l, subset_indices=tr_sub_l, sampling_mode="tiered", n_folds=N_FOLDS
            )
            unsel_pb_l = _unselected_partb(tr_cells_l, tr_sub_l, syn_tr_l)
            tr_global_l = np.concatenate([syn_tr_l, nat_global_idx[nat_tr0]])
            y_tr_l = np.r_[np.ones(len(syn_tr_l)), np.zeros(len(nat_tr0))]

            syn_te_by_cell_l = {c: cell_global_offsets[c][syn_folds[c][fi][1]] for c in te_cells_l}
            syn_te_l = np.concatenate([syn_te_by_cell_l[c] for c in te_cells_l])
            w55_te_cells_l = [c for c in w55_cell_names if w55_pools[c].arch == held_arch and len(w55_eval_offsets[c]) > 0]
            w55_te_l = (
                np.concatenate([w55_eval_offsets[c] for c in w55_te_cells_l])
                if w55_te_cells_l
                else np.empty(0, dtype=np.int64)
            )
            eval_l = np.concatenate([syn_te_l, nat_te0_global, w55_te_l])

            forb_parts: List[np.ndarray] = [
                np.concatenate([cell_global_offsets[c] for c in te_cells_l]),
                nat_te0_global,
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
            w55_v22_l, aux_v22_l, w55_v26_l, w6_v26_l, aux_v26_l = _build_elig_dicts(
                fold_scale_cv, exclude_arch=held_arch, anchor_counts=_anchor_counts(syn_tr_l)
            )

            lg_l, _ = fit_and_score_all_heads_on_split(
                raw_cache=raw_cache,
                embs_trim_all=embs_trim_all,
                nat_global_idx=nat_global_idx,
                nat_tr_local=nat_tr0,
                tr_global_base=tr_global_l,
                y_tr_base=y_tr_l,
                anchor_syn_global=syn_tr_l,
                unselected_partb_tr_by_cell=unsel_pb_l,
                eval_global=eval_l,
                w55_elig_v22=w55_v22_l,
                aux_elig_v22=aux_v22_l,
                w55_elig_v26=w55_v26_l,
                wave6_elig_v26=w6_v26_l,
                aux_elig_v26=aux_v26_l,
                all_wave6_views=all_w6_views,
                forbidden_test_views=forbidden_l,
                args=args,
                split_device=primary_dev,
                seed_offset=fi,
                label_tag=f"LOAO-{held_arch}",
                save_ckpt_bundle=False,
            )

            te_strata_l = np.array([nat.strata[int(li)] for li in nat_te0])
            n_syn_pb_l = len(syn_te_l)
            n_nat_l = len(nat_te0_global)
            loao_results[held_arch] = {}
            for m_key, s_vec in lg_l.items():
                nat_s = s_vec[n_syn_pb_l : n_syn_pb_l + n_nat_l]
                thr_p = float(np.quantile(nat_s, 0.99))
                thr_i = float(np.quantile(nat_s[te_strata_l == "Pre2021_InDist"], 0.99))
                c_aucs, c_p, c_i = [], [], []
                off_c = 0
                for c in te_cells_l:
                    k_c = len(syn_te_by_cell_l[c])
                    sc = s_vec[off_c : off_c + k_c]
                    off_c += k_c
                    c_aucs.append(float(roc_auc_score(np.r_[np.ones(k_c), np.zeros(n_nat_l)], np.r_[sc, nat_s])))
                    c_p.append(float(np.mean(sc > thr_p)))
                    c_i.append(float(np.mean(sc > thr_i)))
                w_p, w_i = [], []
                off_w = n_syn_pb_l + n_nat_l
                for c in w55_te_cells_l:
                    k_w = len(w55_eval_offsets[c])
                    sw = s_vec[off_w : off_w + k_w]
                    off_w += k_w
                    w_p.append(float(np.mean(sw > thr_p)))
                    w_i.append(float(np.mean(sw > thr_i)))
                loao_results[held_arch][m_key] = {
                    "pb_auroc": float(np.mean(c_aucs)),
                    "pb_tpr1_pool": float(np.mean(c_p)),
                    "pb_tpr1_ind": float(np.mean(c_i)),
                    "w55_tpr1_pool": float(np.mean(w_p)) if w_p else float("nan"),
                    "w55_tpr1_ind": float(np.mean(w_i)) if w_i else float("nan"),
                }

    # --- 3. Assemble Eval Score Matrix & Side-by-Side v2.6 Reference Modes ---
    trained_modes = [
        ("v26_head16_repro", "1. v26_head16_repro (230k, 158d+glob)"),
        ("cut1_no_xglobal", "2. cut1_no_xglobal  (148k, 158d)"),
        ("cut2_clean152", "3. cut2_clean152    (147k, 152d)"),
        ("slim_158d_pool4", "4. slim_158d_pool4  ( 41k, 158d)"),
        ("slim_152d_pool3", "5. slim_152d_pool3  ( 40k, 152d)"),
        ("slim_152d_pool4", "6. slim_152d_pool4  ( 40k, 152d)"),
    ]

    # Map `eval_f0_global` (`[syn_te0_all, nat_te0_global, w55_all_eval_global]`) into `n_eval_ref_space`
    n_syn0 = len(syn_te0_all)
    n_nat0 = len(nat_te0_global)
    n_w55_ev = len(w55_all_eval_global)
    w55_local_concat = (
        np.concatenate([w55_eval_local_slices[c] for c in w55_cell_names if c in w55_eval_local_slices])
        if w55_eval_local_slices
        else np.empty(0, dtype=np.int64)
    )

    scores_ref_space: Dict[str, np.ndarray] = {}
    for m_key, _ in trained_modes:
        arr = np.full(n_eval_ref_space, np.nan, dtype=np.float32)
        vec = f0_logits[m_key]
        arr[syn_te0_all] = vec[:n_syn0]
        arr[nat_te0_global] = vec[n_syn0 : n_syn0 + n_nat0]
        if n_w55_ev > 0:
            arr[w55_local_concat] = vec[n_syn0 + n_nat0 :]
        scores_ref_space[m_key] = arr

    ref_oof_p = Path(args.v26_ref_oof)
    ref_w55_p = Path(args.v26_ref_w55)
    mode_order: List[Tuple[str, str]] = []
    for ref_col, ref_lbl in (
        ("v26_head16_frozen", "Ref: v26_head16_frozen (saved TSV)"),
        ("lora_r32_qkv_wise", "Ref: v26 lora_r32_qkv_wise"),
        ("lora_r32_qkv_ffn_bestep", "Ref: v26 lora_r32_qkv_ffn* (Win)"),
    ):
        loaded = load_ref_tsv_scores(ref_oof_p, ref_w55_p, ref_col, n_eval_ref_space, n_locked_benchmark)
        if loaded is not None and not np.any(np.isnan(loaded[nat_te0_global])):
            scores_ref_space[ref_col] = loaded
            mode_order.append((ref_col, ref_lbl))
    mode_order.extend(trained_modes)

    # Save Fold-0 + Wave-5.5 predictions TSV for downstream analysis
    if args.slim_preds_out:
        pred_p = Path(args.slim_preds_out)
        pred_p.parent.mkdir(parents=True, exist_ok=True)
        tsv_cols = [m for m, _ in trained_modes]
        with pred_p.open("w", encoding="utf-8", newline="") as fh:
            wr = csv.writer(fh, delimiter="\t")
            wr.writerow(["split", "global_idx", "source", "arch", "conditioning", *tsv_cols])
            for li in nat_te0:
                gi = int(nat_global_idx[int(li)])
                wr.writerow(["partb_nat_f0", gi, nat.strata[int(li)], "Natural", "natural", *[f"{scores_ref_space[m][gi]:.6f}" for m in tsv_cols]])
            for c in clean_names:
                sp = cells[c].spec
                for gi in syn_te0_by_cell[c]:
                    gi_i = int(gi)
                    wr.writerow(["partb_syn_f0", gi_i, c, sp.arch, sp.conditioning, *[f"{scores_ref_space[m][gi_i]:.6f}" for m in tsv_cols]])
            for c in w55_cell_names:
                if c not in w55_eval_local_slices:
                    continue
                wp = w55_pools[c]
                for loc_i, gi in zip(w55_eval_local_slices[c], w55_eval_offsets[c]):
                    wr.writerow(["w55_holdout", int(gi), c, wp.arch, wp.conditioning, *[f"{scores_ref_space[m][int(loc_i)]:.6f}" for m in tsv_cols]])
        print(f"[saved] Fold-0 + Wave-5.5 slim predictions TSV -> {pred_p}", flush=True)

    # --- 4. Format Comprehensive Comparison Report ---
    te_strata = np.array([nat.strata[int(li)] for li in nat_te0])
    lines: List[str] = []
    lines.append("=" * 164)
    lines.append("SLIM DETECTOR HEAD STAGE-A SHOOTOUT ON EXACT v2.6 DATA (FOLD-0 PART-B + UNSEEN WAVE-5.5 + 4-ARCH MINI-LOAO)")
    lines.append("=" * 164)
    lines.append(
        f"  Data Split: v26_neg_canon={f0_meta['n_neg_canon']} + w55_mined={f0_meta['n_w55_mined']} + "
        f"w6_mined={f0_meta['n_w6_mined']} ({f0_meta['n_train_views']} total training views; Frozen ESM2-650M)"
    )
    if "v26_head16_frozen" in scores_ref_space:
        max_diff_repro = float(
            np.max(np.abs(scores_ref_space["v26_head16_repro"][nat_te0_global] - scores_ref_space["v26_head16_frozen"][nat_te0_global]))
        )
        lines.append(f"  Control Parity Check (`v26_head16_repro` vs saved `v26_head16_frozen`): max |diff| on Fold-0 Nat = {max_diff_repro:.4f}")
    lines.append("")

    lines.append("0. PARAMETER COUNT & LEARNED MONOTONIC POOLING WEIGHTS:")
    for m_key, m_lbl in trained_modes:
        p_cnt = f0_meta["param_counts"].get(m_key, 0)
        pct = 100.0 * p_cnt / max(1, f0_meta["param_counts"]["v26_head16_repro"])
        ps = f0_meta["pool_summaries"].get(m_key)
        p_str = (
            f" | pool_w={[round(w, 3) for w in ps['pool_weights']]} bias={ps['pool_bias']:+.3f}"
            if ps
            else ""
        )
        lines.append(f"  {m_lbl:<38} : {p_cnt:8,d} params ({pct:5.1f}% of v2.6 head){p_str}")
    lines.append("")

    lines.append("1. HEADLINE FOLD-0 PART-B (31 CELLS) & UNSEEN WAVE-5.5 STRESS-TEST (13 CELLS):")
    hdr1 = (
        f"  {'Model / Ablation Arm':<38} | {'Params':>7} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | "
        f"{'CB@1%InD':>8} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Dk@InD1%':>8} | "
        f"{'W55 AUC':>7} | {'W55@1%P':>7} | {'W55@1%I':>7}"
    )
    lines.append(hdr1)
    lines.append("  " + "-" * (len(hdr1) - 2))

    per_pb_pool: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}
    per_pb_ind: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}
    per_w55_pool: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}
    per_w55_ind: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}

    for m_key, m_lbl in mode_order:
        s_all = scores_ref_space[m_key]
        nat_s = s_all[nat_te0_global]
        syn_pb_all = np.concatenate([s_all[syn_te0_by_cell[c]] for c in clean_names])

        thr_pool = float(np.quantile(nat_s, 0.99))
        thr_ind = float(np.quantile(nat_s[te_strata == "Pre2021_InDist"], 0.99))
        thr_dark = float(np.quantile(nat_s[te_strata == "DarkMatter_Metagenomic"], 0.99))
        thr_dom = float(np.quantile(nat_s[te_strata == "Excised_Domains"], 0.99))
        dk_fpr_ind1 = float(np.mean(nat_s[te_strata == "DarkMatter_Metagenomic"] > thr_ind))
        pauc2 = float(
            roc_auc_score(np.r_[np.ones(len(syn_pb_all)), np.zeros(len(nat_s))], np.r_[syn_pb_all, nat_s], max_fpr=0.02)
        )

        c_aucs, c_p, c_i, c_dk, c_dm = [], [], [], [], []
        for c in clean_names:
            sc = s_all[syn_te0_by_cell[c]]
            c_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sc)), np.zeros(len(nat_s))], np.r_[sc, nat_s])))
            tp = float(np.mean(sc > thr_pool))
            ti = float(np.mean(sc > thr_ind))
            per_pb_pool[m_key][c] = tp
            per_pb_ind[m_key][c] = ti
            c_p.append(tp)
            c_i.append(ti)
            c_dk.append(float(np.mean(sc > thr_dark)))
            c_dm.append(float(np.mean(sc > thr_dom)))

        w_aucs, w_p, w_i = [], [], []
        for c in w55_cell_names:
            if c not in w55_eval_local_slices:
                continue
            sw = s_all[w55_eval_local_slices[c]]
            w_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sw)), np.zeros(len(nat_s))], np.r_[sw, nat_s])))
            tpw = float(np.mean(sw > thr_pool))
            tiw = float(np.mean(sw > thr_ind))
            per_w55_pool[m_key][c] = tpw
            per_w55_ind[m_key][c] = tiw
            w_p.append(tpw)
            w_i.append(tiw)

        p_cnt = f0_meta["param_counts"].get(m_key)
        p_col = f"{p_cnt/1e3:6.1f}k" if p_cnt is not None else "   ref "
        lines.append(
            f"  {m_lbl:<38} | {p_col:>7} | {np.mean(c_aucs):8.3f} | {pauc2:7.4f} | {np.mean(c_p)*100:8.2f}% | "
            f"{np.mean(c_i)*100:7.2f}% | {np.mean(c_dk)*100:8.1f}% | {np.mean(c_dm)*100:7.1f}% | "
            f"{dk_fpr_ind1*100:7.2f}% | {np.mean(w_aucs):7.3f} | {np.mean(w_p)*100:6.2f}% | {np.mean(w_i)*100:6.2f}%"
        )

    lines.append("")
    lines.append("2. LOGIT CALIBRATION & NATURAL SUBGROUP THRESHOLD ALIGNMENT (FOLD-0 EVAL):")
    hdr2 = (
        f"  {'Model / Ablation Arm':<38} | {'Nat q50':>7} | {'Nat q99':>7} | {'InD q99':>7} | {'Dark q99':>8} | "
        f"{'Post q99':>8} | {'Dom q99':>7} | {'Nat Max':>7} | {'Syn q50':>7} | {'Syn Max':>7}"
    )
    lines.append(hdr2)
    lines.append("  " + "-" * (len(hdr2) - 2))
    for m_key, m_lbl in mode_order:
        s_all = scores_ref_space[m_key]
        nat_s = s_all[nat_te0_global]
        syn_pb_all = np.concatenate([s_all[syn_te0_by_cell[c]] for c in clean_names])
        lines.append(
            f"  {m_lbl:<38} | {np.quantile(nat_s, 0.50):+7.2f} | {np.quantile(nat_s, 0.99):+7.2f} | "
            f"{np.quantile(nat_s[te_strata == 'Pre2021_InDist'], 0.99):+7.2f} | "
            f"{np.quantile(nat_s[te_strata == 'DarkMatter_Metagenomic'], 0.99):+8.2f} | "
            f"{np.quantile(nat_s[te_strata == 'Post2021_Temporal'], 0.99):+8.2f} | "
            f"{np.quantile(nat_s[te_strata == 'Excised_Domains'], 0.99):+7.2f} | "
            f"{np.max(nat_s):+7.2f} | {np.quantile(syn_pb_all, 0.50):+7.2f} | {np.max(syn_pb_all):+7.2f}"
        )

    # Section 3: Conditioning-group TPR (@ 1% Pool FPR and @ 1% Pre2021_InDist FPR)
    spot_modes = [
        *(
            [("lora_r32_qkv_ffn_bestep", "v26_LoRA*")]
            if "lora_r32_qkv_ffn_bestep" in scores_ref_space
            else []
        ),
        ("v26_head16_repro", "v26_230k"),
        ("cut1_no_xglobal", "cut1_noGlob"),
        ("cut2_clean152", "cut2_152d"),
        ("slim_158d_pool4", "slim_158d"),
        ("slim_152d_pool3", "slim_152_p3"),
        ("slim_152d_pool4", "slim_152_p4"),
    ]
    lines.append("")
    lines.append("3. CONDITIONING-GROUP BREAKDOWN — TPR @ 1% POOL FPR (AND @ 1% Pre2021_InDist FPR IN PARENS):")
    hdr3 = f"  {'Eval Split / Conditioning':<28} | {'#Cells':>6} | " + " | ".join(f"{lbl:>15}" for _, lbl in spot_modes)
    lines.append(hdr3)
    lines.append("  " + "-" * (len(hdr3) - 2))
    for cg in ("homolog", "structure", "uncond", "ec_tag"):
        sub = [c for c in clean_names if cells[c].spec.conditioning == cg]
        vals = [
            f"{np.mean([per_pb_pool[mk][c] for c in sub])*100:5.1f}% ({np.mean([per_pb_ind[mk][c] for c in sub])*100:4.1f}%)"
            for mk, _ in spot_modes
        ]
        lines.append(f"  {'Part-B ' + cg:<28} | {len(sub):6d} | " + " | ".join(f"{v:>15}" for v in vals))
    lines.append("  " + "-" * (len(hdr3) - 2))
    for cg in ("homolog", "structure", "uncond", "ec_tag"):
        sub = [c for c in w55_cell_names if c in w55_eval_local_slices and w55_pools[c].conditioning == cg]
        if not sub:
            continue
        vals = [
            f"{np.mean([per_w55_pool[mk][c] for c in sub])*100:5.1f}% ({np.mean([per_w55_ind[mk][c] for c in sub])*100:4.1f}%)"
            for mk, _ in spot_modes
        ]
        lines.append(f"  {'Wave-5.5 ' + cg:<28} | {len(sub):6d} | " + " | ".join(f"{v:>15}" for v in vals))

    # Section 4: Per-cell Wave-5.5 hard-evader TPR @ 1% Pool FPR
    lines.append("")
    lines.append("4. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT TPR @ 1% POOL FPR (HIGHER = BETTER):")
    hdr4 = f"  {'W5.5 Holdout Cell':<24} | {'Cond':<9} | {'N_ev':>4} | " + " | ".join(f"{lbl:>11}" for _, lbl in spot_modes)
    lines.append(hdr4)
    lines.append("  " + "-" * (len(hdr4) - 2))
    sorted_w55 = sorted(
        [c for c in w55_cell_names if c in w55_eval_local_slices],
        key=lambda c: per_w55_pool["v26_head16_repro"][c],
    )
    for c in sorted_w55:
        n_ev = len(w55_eval_local_slices[c])
        vals = [f"{per_w55_pool[mk][c]*100:10.1f}%" for mk, _ in spot_modes]
        lines.append(f"  {c:<24} | {w55_pools[c].conditioning:<9} | {n_ev:4d} | " + " | ".join(vals))

    # Section 5: 4-Architecture Mini-LOAO Unseen-Generator Transfer
    if loao_results:
        loao_modes = [
            ("v26_head16_repro", "v26_230k"),
            ("cut1_no_xglobal", "cut1_noGlob"),
            ("cut2_clean152", "cut2_152d"),
            ("slim_158d_pool4", "slim_158d"),
            ("slim_152d_pool3", "slim_152_p3"),
            ("slim_152d_pool4", "slim_152_p4"),
        ]
        lines.append("")
        lines.append("5. FOLD-0 4-ARCH MINI-LOAO UNSEEN-GENERATOR TRANSFER — PART-B CB TPR @ 1% POOL (AND @ 1% InD):")
        hdr5 = f"  {'Held-Out Arch':<18} | " + " | ".join(f"{lbl:>15}" for _, lbl in loao_modes)
        lines.append(hdr5)
        lines.append("  " + "-" * (len(hdr5) - 2))
        for arch_nm, m_map in loao_results.items():
            vals = [
                f"{m_map[mk]['pb_tpr1_pool']*100:5.1f}% ({m_map[mk]['pb_tpr1_ind']*100:4.1f}%)"
                for mk, _ in loao_modes
            ]
            lines.append(f"  {arch_nm:<18} | " + " | ".join(f"{v:>15}" for v in vals))
        lines.append("  " + "-" * (len(hdr5) - 2))
        mean_vals = [
            f"{np.mean([loao_results[a][mk]['pb_tpr1_pool'] for a in loao_results])*100:5.1f}% "
            f"({np.mean([loao_results[a][mk]['pb_tpr1_ind'] for a in loao_results])*100:4.1f}%)"
            for mk, _ in loao_modes
        ]
        lines.append(f"  {'4-Arch Mean (PB)':<18} | " + " | ".join(f"{v:>15}" for v in mean_vals))

        w55_archs = [a for a in loao_results if not math.isnan(loao_results[a]["v26_head16_repro"]["w55_tpr1_pool"])]
        if w55_archs:
            mean_w55 = [
                f"{np.mean([loao_results[a][mk]['w55_tpr1_pool'] for a in w55_archs])*100:5.1f}% "
                f"({np.mean([loao_results[a][mk]['w55_tpr1_ind'] for a in w55_archs])*100:4.1f}%)"
                for mk, _ in loao_modes
            ]
            lines.append(f"  {'4-Arch Mean (W5.5)':<18} | " + " | ".join(f"{v:>15}" for v in mean_w55))

    lines.append("")
    lines.append(f"Total runtime: {time.time() - t_start:.1f}s.")
    report_txt = "\n".join(lines) + "\n"
    if args.slim_report_out:
        out_p = Path(args.slim_report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report_txt, encoding="utf-8")
        print(f"[saved] Slim head shootout report -> {out_p}", flush=True)
    print("\n" + report_txt, flush=True)


def main() -> None:
    args = build_argparser().parse_args()
    run_slim_head_shootout(args)


if __name__ == "__main__":
    main()
