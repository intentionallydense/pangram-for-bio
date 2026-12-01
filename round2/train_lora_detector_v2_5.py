#!/usr/bin/env python3
"""v2.5 Detector Training & Benchmark: High-Rank (r=32) Attention + FFN (`fc1, fc2`) ESM-2 LoRA.

Direct Apples-to-Apples Progression From v2.4 (`lora_158d_joint`, r=8 `q,k,v` L16-32 -> 47.79% Part B / 34.28% W5.5):
  Checkpoint forensics on `pertoken_detector_v2_4_folds.pt` revealed three concrete bottlenecks:
    1. Rank saturation at `r=8`: normalized singular values `[1.00, 0.52, 0.37, 0.30, 0.27, 0.24, 0.21, 0.18]`
       (`erank = 6.27 / 8.0`, `S_8 / S_1 = 0.183`) and loss still falling `-0.04/ep` at epoch 5/5.
    2. Missing nonlinear FFN capacity: `q,k,v` attention only takes linear combinations of neighbor values;
       `fc1 (1280->5120) -> GELU -> fc2 (5120->1280)` holds 2/3 of ESM-2's weights and computes nonlinear
       cross-channel motif conjunctions, while `out_proj` mixes across all 20 attention heads.
    3. Near-miss `[5% FPR, 1% FPR]` threshold gap: 25-29% of `EvoDiff`, `PoET-2`, and `Dayhoff` sequences
       already beat 5% FPR (`+1.41`) but parked around `+2.0..+3.2` below test 1% FPR (`+3.41`) because
       training `tau_nat` (`q98.5 = +1.81`) + `syn_margin = 0.80` relaxed above `+2.61`.

Unconfounded 3-Arm Ablation Ladder (on the exact same Fold-0 split, seeds, & `v2.4` baselines):
  - Baselines & Controls: `trim`, `v21_fused`, `v22_posneg_scr`, `v24_head16_frozen`, `v24_head5_init`,
    plus `v24_lora_r8_qkv` (loaded directly from `oof_predictions_v2_4.tsv` when present for side-by-side comparison).
  - Arm 1 (`lora_r32_qkv`): Exact `v2.4` setup (`L16-32`, `q,k,v`, `5 ep`, `q98.5/margin=0.80`), ONLY `r: 8 -> 32`
    (`alpha=32`, rsLoRA scale `1.0` vs `v2.4`'s `2.0`). Isolates pure rank `8 -> 32`.
  - Arm 2 (`lora_r32_qkv_ffn` + `_wise`): Exact Arm 1 setup (`L16-32`, `5 ep`, `q98.5/margin=0.80`, `r=32`), ONLY
    adding `out_proj + fc1 + fc2` (`ffn_lr=1.2e-4`, `ffn_drop=0.15`, `ffn_wd=0.08`). Isolates pure `+FFN + out_proj`.
  - Arm 3 (`lora_r32_ffn_plus` + `_wise`): `L14-32` `q,k,v,out + fc1,fc2` (`r=32`, `6 ep`, `head_lr=5e-5`) +
    near-miss tail-margin calibration (`q99.2`, `syn_margin=1.65`, `nat_tail_mult=4.2`, initialized from `v25_head5_init`).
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
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from train_lora_detector_v2_3 import (  # noqa: E402
    LoRALinear,
    _cast_esm_backbone_cuda,
    _default_esm_loader,
    extract_lora_state_dict,
    load_lora_state_dict,
    patch_esm2_sdpa,
    set_lora_scale_mult,
    set_lora_train_mode,
)
from train_lora_detector_v2_4 import (  # noqa: E402
    DiffFoldTokenPreprocessor,
    RunningNatQuantileTracker,
    UncappedPerTokenDetector,
    _resolve_visible_gpu_id,
    compute_v24_tail_loss,
    extract_v24_raw_cache,
    fit_v24_fold_preprocessor_and_tensors,
)

D_EMB = base.D_EMB
D_TOK = base.D_TOK  # 158
AA_TO_ID = base.AA_TO_ID
SEED = base.SEED
ROPE_BUF_N = base.ROPE_BUF_N
ROPE_BUF_C = base.ROPE_BUF_C

ATTN_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
FFN_PROJS: Tuple[str, ...] = ("fc1", "fc2")
ALL_V25_PROJS: Tuple[str, ...] = ATTN_PROJS + FFN_PROJS


# =============================================================================
# 1. Attention + FFN (`fc1, fc2`) LoRA Injection & `ESM2LoRA158DetectorV25`
# =============================================================================

def inject_esm2_lora_v25(
    esm_model: nn.Module,
    start_layer_1idx: int = 16,
    end_layer_1idx: int = 32,
    r: int = 32,
    alpha: float = 32.0,
    attn_dropout: float = 0.10,
    ffn_dropout: float = 0.15,
    target_projs: Sequence[str] = ALL_V25_PROJS,
) -> Tuple[List[LoRALinear], List[LoRALinear]]:
    """Freeze 100% of `esm_model` and wrap selected attention (`self_attn.*`) and FFN (`fc1, fc2`)
    projections across 1-indexed `layers[start_layer_1idx - 1 : end_layer_1idx]` with FP32-master `LoRALinear`.
    Returns `(attn_lora_modules, ffn_lora_modules)`.
    """
    for p in esm_model.parameters():
        p.requires_grad_(False)

    n_layers = len(esm_model.layers)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    attn_mods: List[LoRALinear] = []
    ffn_mods: List[LoRALinear] = []

    for li in range(st0, en0):
        layer = esm_model.layers[li]
        mha = layer.self_attn
        mha.enable_torch_version = False
        for pname in target_projs:
            if pname in ATTN_PROJS:
                parent, drop_p, bucket = mha, attn_dropout, attn_mods
            elif pname in FFN_PROJS:
                parent, drop_p, bucket = layer, ffn_dropout, ffn_mods
            else:
                raise ValueError(f"Unsupported ESM-2 LoRA target projection {pname!r}; expected {ALL_V25_PROJS}")

            mod = getattr(parent, pname)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                bucket.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=drop_p)
                setattr(parent, pname, wrapped)
                bucket.append(wrapped)
            else:
                raise TypeError(f"Unexpected module type on layer {li + 1} {pname}: {type(mod)}")
    return attn_mods, ffn_mods


class ESM2LoRA158DetectorV25(nn.Module):
    """End-to-end ESM-2 (`L1..start-1` no-grad + `L_start..L_end` Attn & FFN LoRA + frozen `L33`/`lm_head`)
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
        lora_r: int = 32,
        lora_alpha: float = 32.0,
        attn_dropout: float = 0.10,
        ffn_dropout: float = 0.15,
        target_projs: Sequence[str] = ALL_V25_PROJS,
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
        self.attn_dropout = float(attn_dropout)
        self.ffn_dropout = float(ffn_dropout)
        self.target_projs = tuple(target_projs)
        self.freeze_head_completely = bool(freeze_head_completely)
        self.ckpt_every_n = max(1, int(ckpt_every_n))

        self.attn_lora_modules, self.ffn_lora_modules = inject_esm2_lora_v25(
            self.esm_model,
            start_layer_1idx=self.lora_start_1idx,
            end_layer_1idx=self.lora_end_1idx,
            r=self.lora_r,
            alpha=self.lora_alpha,
            attn_dropout=self.attn_dropout,
            ffn_dropout=self.ffn_dropout,
            target_projs=self.target_projs,
        )
        self.lora_modules: List[LoRALinear] = self.attn_lora_modules + self.ffn_lora_modules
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


# =============================================================================
# 2. Configurable Head Warmup + Differential Attn/FFN LoRA Training & Eval
# =============================================================================

def train_v25_uncapped_head(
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
    global_drop_prob: float = 0.55,
    tail_weight: float = 0.60,
    label_smooth: float = 0.02,
    nat_quantile: float = 0.985,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
    seed: int = SEED,
) -> Tuple[UncappedPerTokenDetector, float]:
    """Train `UncappedPerTokenDetector` on cached `158d` fold tensors (`union_tok_v24`).
    When called with `nat_quantile=0.985, syn_margin=0.80, nat_tail_mult=3.5`, reproduces `v24_head5_init` bit-for-bit!
    """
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
    tracker = RunningNatQuantileTracker(maxlen=2048, quantile=nat_quantile, init_tau=1.5)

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


def train_esm2_lora_v25(
    esm_model: nn.Module,
    alphabet: Any,
    diff_prep: DiffFoldTokenPreprocessor,
    init_head_sd: Dict[str, torch.Tensor],
    init_tau_nat: float,
    view_specs: Sequence[Tuple[str, str, int]],
    train_view_indices: np.ndarray,
    labels: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    freeze_head: bool = False,
    lora_start_1idx: int = 16,
    lora_end_1idx: int = 32,
    lora_r: int = 32,
    lora_alpha: float = 32.0,
    attn_dropout: float = 0.10,
    ffn_dropout: float = 0.15,
    target_projs: Sequence[str] = ALL_V25_PROJS,
    epochs: int = 5,
    micro_batch_size: int = 32,
    effective_batch_size: int = 256,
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
) -> ESM2LoRA158DetectorV25:
    """Train `ESM2LoRA158DetectorV25` with separate attention vs. FFN LoRA LR/weight-decay/dropout groups."""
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

    lora_det = ESM2LoRA158DetectorV25(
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

        if log_prefix:
            b_attn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.attn_lora_modules))
            b_ffn = float(sum(m.lora_B.detach().norm().item() for m in lora_det.ffn_lora_modules))
            print(
                f"    {log_prefix} ep {ep + 1}/{epochs} | loss={ep_loss_sum / max(1, n_mb):.4f} "
                f"| tau_nat={tracker.tau:+.2f} | ||B_attn||={b_attn:.2f} ||B_ffn||={b_ffn:.2f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    lora_det.set_mode_train(False)
    return lora_det


@torch.no_grad()
def predict_esm2_lora_v25(
    lora_det: ESM2LoRA158DetectorV25,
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
def predict_esm2_lora_v25_wise(
    lora_det: ESM2LoRA158DetectorV25,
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
        preds = predict_esm2_lora_v25(lora_det, view_specs, eval_view_indices, device=device, batch_size=batch_size)
    finally:
        lora_det.head.load_state_dict(ft_backup, strict=True)
        set_lora_scale_mult(lora_det.esm_model, 1.0)
    return preds


@torch.no_grad()
def summarize_lora_spectrum(lora_sd: Dict[str, torch.Tensor], scale: float) -> Dict[str, float]:
    """Compute exact singular-value effective rank (`erank`), tail ratios (`S_8/S_1`, `S_end/S_1`),
    and Frobenius update norms separately for attention vs. FFN LoRA adapters!
    """
    eranks, s8_r, send_r = [], [], []
    attn_norms, ffn_norms = [], []
    r_found = 0
    for key in sorted(lora_sd.keys()):
        if not key.endswith(".lora_A"):
            continue
        pref = key[: -len(".lora_A")]
        A = lora_sd[key].float()
        B = lora_sd[f"{pref}.lora_B"].float()
        r_found = A.size(0)
        _, Rb = torch.linalg.qr(B, mode="reduced")
        _, Ra = torch.linalg.qr(A.T, mode="reduced")
        sv = torch.linalg.svdvals(Rb @ Ra.T).numpy() * float(scale)
        frob = float(np.sqrt(np.sum(sv ** 2)))
        if ".self_attn." in pref:
            attn_norms.append(frob)
        else:
            ffn_norms.append(frob)
        if sv[0] > 1e-8:
            p = sv / max(1e-8, float(sv.sum()))
            eranks.append(float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))))
            s8_r.append(float(sv[min(7, len(sv) - 1)] / sv[0]))
            send_r.append(float(sv[-1] / sv[0]))
    return {
        "r": float(r_found),
        "erank": float(np.mean(eranks)) if eranks else 0.0,
        "s8_over_s1": float(np.mean(s8_r)) if s8_r else 0.0,
        "send_over_s1": float(np.mean(send_r)) if send_r else 0.0,
        "mean_frob_attn": float(np.mean(attn_norms)) if attn_norms else 0.0,
        "mean_frob_ffn": float(np.mean(ffn_norms)) if ffn_norms else 0.0,
    }


# =============================================================================
# 3. Checkpoint Serialization & Standalone `--predict-fasta` Inference
# =============================================================================

def save_v25_checkpoint(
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
        "format_version": "v2.5",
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
    print(f"[saved] v2.5 checkpoint ({variant}) -> {out_path}", flush=True)


@torch.no_grad()
def score_fasta_with_v25_checkpoint(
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
        lora_det = ESM2LoRA158DetectorV25(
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
            target_projs=tuple(lcfg.get("target_projs", ALL_V25_PROJS)),
            freeze_head_completely=True,
        ).to(device)
        load_lora_state_dict(lora_det.esm_model, lsd)
        set_lora_scale_mult(lora_det.esm_model, float(ckpt.get("lora_scale_mult", 1.0)))
    else:
        lora_det = ESM2LoRA158DetectorV25(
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
        logits[valid_idx] = predict_esm2_lora_v25(lora_det, specs, valid_idx, device=device, batch_size=batch_size)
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
# 4. Factorial 3-Arm Spec & Multi-GPU Parallel Subworker Orchestration
# =============================================================================

@dataclass(frozen=True)
class V25ArmSpec:
    arm_key: str             # "qkv", "ffn", "plus"
    mode_name: str           # primary mode name in report
    wise_mode_name: Optional[str]
    init_head_key: str       # "v24_head5_init" or "v25_head5_init"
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


def build_v25_arm_specs(args: argparse.Namespace) -> List[V25ArmSpec]:
    """Build the unconfounded v2.5 ablation arms selected by `--lora-arms` (default: `qkv,ffn,plus`)."""
    wanted = [x.strip() for x in args.lora_arms.split(",") if x.strip()]
    n_layers_cap = int(args.lora_end_layer)
    st_v24 = int(args.lora_v24_start_layer)
    st_plus = int(args.lora_plus_start_layer)
    r_val = int(args.lora_r)
    alpha_val = float(args.lora_alpha)

    catalog: Dict[str, V25ArmSpec] = {
        # Arm 1: Pure `r=8 -> r=32` upgrade on the EXACT v2.4 setup (`L16-32`, `q,k,v`, `5 ep`, `q98.5/margin=0.80`)
        "qkv": V25ArmSpec(
            arm_key="qkv",
            mode_name="lora_r32_qkv",
            wise_mode_name=None,
            init_head_key="v24_head5_init",
            start_layer_1idx=st_v24,
            end_layer_1idx=n_layers_cap,
            target_projs=("q_proj", "k_proj", "v_proj"),
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.v24_lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            head_lr=float(args.v24_lora_head_lr),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=2110,
        ),
        # Arm 2: Pure `+ FFN (fc1, fc2) + out_proj` upgrade on the EXACT Arm-1 / v2.4 loss & epoch budget!
        "ffn": V25ArmSpec(
            arm_key="ffn",
            mode_name="lora_r32_qkv_ffn",
            wise_mode_name="lora_r32_qkv_ffn_wise",
            init_head_key="v24_head5_init",
            start_layer_1idx=st_v24,
            end_layer_1idx=n_layers_cap,
            target_projs=ALL_V25_PROJS,
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.v24_lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            head_lr=float(args.v24_lora_head_lr),
            nat_quantile=0.985,
            syn_margin=0.80,
            nat_tail_mult=3.5,
            seed_base=2310,
        ),
        # Arm 3: Full v2.5 (`L14-32`, `q,k,v,out + fc1,fc2`, `r=32`, `6 ep`, `head_lr=5e-5`, `q99.2/margin=1.65` near-miss fix)
        "plus": V25ArmSpec(
            arm_key="plus",
            mode_name="lora_r32_ffn_plus",
            wise_mode_name="lora_r32_ffn_plus_wise",
            init_head_key="v25_head5_init",
            start_layer_1idx=st_plus,
            end_layer_1idx=n_layers_cap,
            target_projs=ALL_V25_PROJS,
            lora_r=r_val,
            lora_alpha=alpha_val,
            epochs=int(args.plus_lora_epochs),
            attn_lr=float(args.attn_lora_lr),
            ffn_lr=float(args.ffn_lora_lr),
            head_lr=float(args.plus_lora_head_lr),
            nat_quantile=float(args.plus_nat_quantile),
            syn_margin=float(args.plus_syn_margin),
            nat_tail_mult=float(args.plus_nat_tail_mult),
            seed_base=2510,
        ),
    }
    specs = []
    for k in wanted:
        if k not in catalog:
            raise ValueError(f"Unknown --lora-arms entry {k!r}; choose from {list(catalog.keys())}")
        specs.append(catalog[k])
    if not specs:
        raise ValueError("--lora-arms must specify at least one arm")
    return specs


def _run_v25_arm_job(
    arm_dict: Dict[str, Any],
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
    if esm_loader_fn is None:
        esm_loader_fn = _default_esm_loader

    arm = V25ArmSpec(**arm_dict)
    diff_prep = DiffFoldTokenPreprocessor().to(device)
    diff_prep.load_state_dict({k: v.to(device) for k, v in prep_sd.items()}, strict=True)
    diff_prep.eval()

    esm_m, alphabet = esm_loader_fn()
    esm_m = _cast_esm_backbone_cuda(patch_esm2_sdpa(esm_m), device)

    lora_det = train_esm2_lora_v25(
        esm_model=esm_m,
        alphabet=alphabet,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau_nat,
        view_specs=view_specs,
        train_view_indices=pn_view_indices,
        labels=pn_labels,
        sample_weights=pn_weights,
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

    out_lg: Dict[str, np.ndarray] = {}
    head_sd_cpu = {k: v.detach().cpu().clone() for k, v in lora_det.head.state_dict().items()}
    lora_sd_cpu = extract_lora_state_dict(lora_det.esm_model)
    spec_summary = summarize_lora_spectrum(lora_sd_cpu, scale=arm.lora_alpha / max(1, arm.lora_r))

    if len(eval_global) > 0:
        out_lg[arm.mode_name] = predict_esm2_lora_v25(
            lora_det, view_specs, eval_global, device=device, batch_size=args.eval_batch_size
        )
        if arm.wise_mode_name is not None:
            out_lg[arm.wise_mode_name] = predict_esm2_lora_v25_wise(
                lora_det,
                lp_head_sd=init_head_sd,
                ft_head_sd=head_sd_cpu,
                view_specs=view_specs,
                eval_view_indices=eval_global,
                wise_alpha=args.wise_alpha,
                device=device,
                batch_size=args.eval_batch_size,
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

    del lora_det, esm_m
    if str(device).startswith("cuda"):
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    return {
        "arm_key": arm.arm_key,
        "mode_name": arm.mode_name,
        "wise_mode_name": arm.wise_mode_name,
        "init_head_key": arm.init_head_key,
        "logits": out_lg,
        "head_sd": head_sd_cpu,
        "lora_sd": lora_sd_cpu,
        "lora_cfg": lora_cfg,
        "spectrum": spec_summary,
    }


def fit_and_eval_v25_split(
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
    parallel_arm_slots: Optional[Sequence[str]] = None,
    work_dir: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit exact v2.2/v2.4 baselines + run all selected v2.5 LoRA arms (in parallel across `parallel_arm_slots`!)."""
    t_split = time.time()
    disp_dev = display_device or split_device
    out_logits: Dict[str, np.ndarray] = {}
    tr_global, y_tr = base.augment_with_crop_views(tr_global_base, y_tr_base, raw_cache.crop_view_of)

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

    del union_tok, union_mask, emb_u_s, net_v21, net_v22_pn
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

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

    # Exact v2.4 16-epoch no-LoRA equivalent (`v24_head16_frozen`)
    net_v24_16, _ = train_v25_uncapped_head(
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
        nat_quantile=0.985,
        syn_margin=0.80,
        nat_tail_mult=3.5,
        seed=SEED + 1010 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v24_head16_frozen"] = base.predict_logits(net_v24_16, union_tok_v24, union_mask_v24, emb_u_v24, slots=ev_slots_t)
    head16_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v24_16.state_dict().items()}

    # Exact v2.4 5-epoch warm-start (`v24_head5_init`, bit-for-bit identical seed & loss to v2.4!)
    net_v24_init, tau_v24_init = train_v25_uncapped_head(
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
        nat_quantile=0.985,
        syn_margin=0.80,
        nat_tail_mult=3.5,
        seed=SEED + 1210 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v24_head5_init"] = base.predict_logits(net_v24_init, union_tok_v24, union_mask_v24, emb_u_v24, slots=ev_slots_t)
    v24_init_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v24_init.state_dict().items()}

    # Matched 5-epoch warm-start for Arm 3 (`v25_head5_init`, using `plus` near-miss tail-margin calibration!)
    net_v25_init, tau_v25_init = train_v25_uncapped_head(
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
        nat_quantile=args.plus_nat_quantile,
        syn_margin=args.plus_syn_margin,
        nat_tail_mult=args.plus_nat_tail_mult,
        seed=SEED + 1410 + seed_offset,
    )
    if len(eval_global) > 0:
        out_logits["v25_head5_init"] = base.predict_logits(net_v25_init, union_tok_v24, union_mask_v24, emb_u_v24, slots=ev_slots_t)
    v25_init_sd_cpu = {k: v.detach().cpu().clone() for k, v in net_v25_init.state_dict().items()}

    prep_sd_cpu = {k: v.detach().cpu().clone() for k, v in prep_v24.state_dict().items()}
    init_heads_by_key = {
        "v24_head5_init": (v24_init_sd_cpu, float(tau_v24_init)),
        "v25_head5_init": (v25_init_sd_cpu, float(tau_v25_init)),
    }

    del union_tok_v24, union_mask_v24, emb_u_v24, net_v24_16, net_v24_init, net_v25_init
    if str(split_device).startswith("cuda"):
        with torch.cuda.device(split_device):
            torch.cuda.empty_cache()

    arm_specs = build_v25_arm_specs(args)
    print(
        f"  [{label_tag} on {disp_dev}] Fitted frozen 158d controls in {time.time() - t_frz:.1f}s "
        f"(tau_v24={tau_v24_init:+.2f}, tau_v25={tau_v25_init:+.2f}); launching {len(arm_specs)} v2.5 LoRA arm(s): "
        f"{[a.mode_name for a in arm_specs]}...",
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

        def _run_arm_subproc(arm: V25ArmSpec) -> Dict[str, Any]:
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
                        "pn_view_indices": pn_view_indices,
                        "pn_labels": pn_labels,
                        "pn_weights": pn_weights,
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
                    raise RuntimeError(f"v2.5 LoRA subworker {arm.mode_name} on {disp_sub} failed (rc={proc.returncode})")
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
            res_a = _run_v25_arm_job(
                arm_dict=arm.__dict__,
                prep_sd=prep_sd_cpu,
                init_head_sd=ih_sd,
                init_tau_nat=ih_tau,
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
            arm_results[arm.arm_key] = res_a

    corrs: Dict[str, float] = {}
    spectra: Dict[str, Dict[str, float]] = {}
    for arm in arm_specs:
        res_a = arm_results[arm.arm_key]
        out_logits.update(res_a["logits"])
        spectra[arm.mode_name] = res_a["spectrum"]
        if len(eval_global) > 10:
            corrs[arm.mode_name] = float(np.corrcoef(out_logits[arm.init_head_key], out_logits[arm.mode_name])[0, 1])

    meta: Dict[str, Any] = {
        "n_mined_syn": int(w55_split.n_mined_syn_canon),
        "n_mined_aux_nat": int(w55_split.n_mined_aux_nat_canon),
        "thr_oob_q99": float(w55_split.thr_oob_q99),
        "elapsed_sec": float(time.time() - t_split),
        "corrs_vs_init": corrs,
        "spectra": spectra,
        "preprocessor_state_dict": prep_sd_cpu,
        "head16_state_dict": head16_sd_cpu,
        "v24_head5_init_state_dict": v24_init_sd_cpu,
        "v25_head5_init_state_dict": v25_init_sd_cpu,
        "arms": {
            k: {
                "mode_name": v["mode_name"],
                "wise_mode_name": v["wise_mode_name"],
                "init_head_key": v["init_head_key"],
                "head_sd": v["head_sd"],
                "lora_sd": v["lora_sd"],
                "lora_cfg": v["lora_cfg"],
                "spectrum": v["spectrum"],
            }
            for k, v in arm_results.items()
        },
    }
    print(
        f"  [{label_tag} on {disp_dev}] Completed v2.5 split in {meta['elapsed_sec']:.1f}s | corrs={corrs}",
        flush=True,
    )
    return out_logits, meta


# =============================================================================
# 5. Orchestrator + Automatic Side-by-Side `v24_lora_r8_qkv` Parity Comparison
# =============================================================================

def _try_load_v24_reference_predictions(
    v24_oof_path: Optional[Path],
    v24_w55_path: Optional[Path],
    selected_folds: Sequence[int],
    n_locked_benchmark: int,
    all_seqs: Sequence[str],
    w55_all_eval_global: np.ndarray,
    expected_eval_globals: set[int],
    oof_v25_v22_check: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Verify 100% exact `(global_idx, fold, raw_len)` split identity with `oof_predictions_v2_4.tsv`,
    and import `lora_158d_joint` (`r=8, L16-32 q,k,v`) as `v24_lora_r8_qkv` for direct side-by-side comparison!
    """
    if v24_oof_path is None or not v24_oof_path.is_file():
        return None
    oof_r8 = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    oof_v22_ref = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
    sel_set = set(int(x) for x in selected_folds)
    seen_folds: set[int] = set()
    matched_eval_globals: set[int] = set()

    with v24_oof_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if "logit_lora_158d_joint" not in r or "logit_v22_posneg_scr" not in r:
                return None
            gi = int(r["global_idx"])
            fi = int(r["fold"])
            rlen = int(r["raw_len"])
            seen_folds.add(fi)
            if fi in sel_set:
                if not (0 <= gi < n_locked_benchmark) or len(all_seqs[gi]) != rlen:
                    print(f"[v2.4 Ref] Skipping import: row gi={gi} raw_len mismatch!", flush=True)
                    return None
                oof_r8[gi] = float(r["logit_lora_158d_joint"])
                oof_v22_ref[gi] = float(r["logit_v22_posneg_scr"])
                matched_eval_globals.add(gi)

    if matched_eval_globals != expected_eval_globals:
        print(
            f"[v2.4 Ref] Skipping import: eval index set mismatch ({len(matched_eval_globals)} vs {len(expected_eval_globals)})",
            flush=True,
        )
        return None

    ev_arr = np.array(sorted(expected_eval_globals), dtype=np.int64)
    r_v22 = (
        float(np.corrcoef(oof_v25_v22_check[ev_arr], oof_v22_ref[ev_arr])[0, 1])
        if len(ev_arr) > 2
        else 1.0
    )

    w55_r8 = np.full(len(w55_all_eval_global), np.nan, dtype=np.float32)
    if len(w55_all_eval_global) > 0:
        if v24_w55_path is None or not v24_w55_path.is_file() or sel_set != seen_folds:
            w55_r8 = np.empty(0, dtype=np.float32)
        else:
            pos_of_gi = {int(g): idx for idx, g in enumerate(w55_all_eval_global)}
            with v24_w55_path.open("r", encoding="utf-8") as fw:
                for r in csv.DictReader(fw, delimiter="\t"):
                    gi = int(r["global_idx"])
                    if gi in pos_of_gi and "ens_logit_lora_158d_joint" in r:
                        if len(all_seqs[gi]) != int(r["raw_len"]):
                            w55_r8 = np.empty(0, dtype=np.float32)
                            break
                        w55_r8[pos_of_gi[gi]] = float(r["ens_logit_lora_158d_joint"])
            if len(w55_r8) > 0 and bool(np.any(np.isnan(w55_r8))):
                w55_r8 = np.empty(0, dtype=np.float32)

    print(
        f"[v2.4 Ref] Verified 100% split & sequence identity ({len(ev_arr)} OOF rows, r_v22={r_v22:.5f}) "
        f"with `{v24_oof_path.name}`; included `v24_lora_r8_qkv` side-by-side!",
        flush=True,
    )
    return oof_r8, w55_r8


def run_v25_pipeline(args: argparse.Namespace, esm_loader_fn: Any = None) -> Dict[str, Any]:
    if args.lora_subworker_pt:
        b = torch.load(args.lora_subworker_pt, map_location="cpu", weights_only=False)
        sub_args = argparse.Namespace(**b["args_dict"])
        dev_sub = "cpu" if b.get("force_cpu") else ("cuda:0" if torch.cuda.is_available() else str(sub_args.device))
        res = _run_v25_arm_job(
            arm_dict=b["arm_dict"],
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
    work_dir = raw_cache_dir.parent / "_v25_worker_tasks"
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

    arm_specs = build_v25_arm_specs(args)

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
            lg_dict, meta = fit_and_eval_v25_split(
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
                parallel_arm_slots=par_slots,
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
            lg_dict, meta = fit_and_eval_v25_split(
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
                parallel_arm_slots=par_slots,
                work_dir=work_dir,
            )
            meta.pop("arms", None)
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

            _, meta = fit_and_eval_v25_split(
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
                parallel_arm_slots=par_slots,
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
        f"=== PerTokenDetector v2.5 BENCHMARK: r={args.lora_r} (alpha={args.lora_alpha}) Attention + FFN LoRA "
        f"(arms={[a.mode_name for a in arm_specs]}, folds={selected_folds}, worker_slots={worker_slots}) ===",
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
        print(f"[ESM-2 v2.5] Reused verified RawTokenCache ({len(view_specs)} views) from {raw_cache_dir}", flush=True)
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
                    "--lora-arms", str(args.lora_arms),
                    "--lora-v24-start-layer", str(args.lora_v24_start_layer),
                    "--lora-plus-start-layer", str(args.lora_plus_start_layer),
                    "--lora-end-layer", str(args.lora_end_layer),
                    "--lora-r", str(args.lora_r),
                    "--lora-alpha", str(args.lora_alpha),
                    "--attn-lora-dropout", str(args.attn_lora_dropout),
                    "--ffn-lora-dropout", str(args.ffn_lora_dropout),
                    "--v24-lora-epochs", str(args.v24_lora_epochs),
                    "--plus-lora-epochs", str(args.plus_lora_epochs),
                    "--lora-micro-batch", str(args.lora_micro_batch),
                    "--attn-lora-lr", str(args.attn_lora_lr),
                    "--ffn-lora-lr", str(args.ffn_lora_lr),
                    "--v24-lora-head-lr", str(args.v24_lora_head_lr),
                    "--plus-lora-head-lr", str(args.plus_lora_head_lr),
                    "--plus-nat-quantile", str(args.plus_nat_quantile),
                    "--plus-syn-margin", str(args.plus_syn_margin),
                    "--plus-nat-tail-mult", str(args.plus_nat_tail_mult),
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
        par_slots = worker_slots if len(worker_slots) >= 2 else None
        for tsk in all_tasks:
            tname = tsk["name"]
            t_out = work_dir / f"{tname}.pt"
            _execute_split_task(tsk, raw_cache, embs_trim_all, view_specs, args, dev0, dev0, t_out, par_slots=par_slots)
            task_outputs[tname] = t_out

    # -------------------------------------------------------------------------
    # Build Mode List (+ Optional `v24_lora_r8_qkv` Side-by-Side Reference!)
    # -------------------------------------------------------------------------
    trained_modes: List[str] = [
        "trim",
        "v21_fused",
        "v22_posneg_scr",
        "v24_head16_frozen",
        "v24_head5_init",
        "v25_head5_init",
    ]
    cand_modes: List[str] = ["v24_head16_frozen"]
    for a in arm_specs:
        trained_modes.append(a.mode_name)
        cand_modes.append(a.mode_name)
        if a.wise_mode_name is not None:
            trained_modes.append(a.wise_mode_name)
            cand_modes.append(a.wise_mode_name)

    oof_logits: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_thr: Dict[str, np.ndarray] = {m: np.full(n_locked_benchmark, np.nan, dtype=np.float32) for m in trained_modes}
    oof_fold_idx = np.full(n_locked_benchmark, -1, dtype=np.int32)
    w55_ens_logits: Dict[str, np.ndarray] = {m: np.zeros(len(w55_all_eval_global), dtype=np.float32) for m in trained_modes}

    # First pass to populate `v22_posneg_scr` so we can verify exact parity with `oof_predictions_v2_4.tsv`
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

    v24_oof_p = Path(args.v24_ref_oof) if args.v24_ref_oof else None
    v24_w55_p = Path(args.v24_ref_w55) if args.v24_ref_w55 else None
    v24_ref = _try_load_v24_reference_predictions(
        v24_oof_p, v24_w55_p, selected_folds, n_locked_benchmark, all_seqs, w55_all_eval_global,
        expected_eval_globals, oof_logits["v22_posneg_scr"],
    )
    has_v24_ref = v24_ref is not None
    report_modes: List[str] = list(trained_modes)
    if has_v24_ref:
        ins_pos = report_modes.index("v25_head5_init") + 1
        report_modes.insert(ins_pos, "v24_lora_r8_qkv")
        oof_logits["v24_lora_r8_qkv"] = v24_ref[0]
        oof_fold_thr["v24_lora_r8_qkv"] = np.full(n_locked_benchmark, np.nan, dtype=np.float32)
        w55_ens_logits["v24_lora_r8_qkv"] = (
            v24_ref[1].copy() if len(v24_ref[1]) == len(w55_all_eval_global) else np.zeros(len(w55_all_eval_global), dtype=np.float32)
        )
        has_v24_w55_ref = len(v24_ref[1]) == len(w55_all_eval_global)
    else:
        has_v24_w55_ref = False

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
            clean_names, cells, cell_global_offsets, 0, rng_f, subset_indices=tr_sub, sampling_mode="tiered", n_folds=N_FOLDS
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
            is_ref = m == "v24_lora_r8_qkv"
            if is_ref:
                lg_ev = oof_logits[m][ev_canon_global]
                lg_nat_tr = None
                lg_syn_crop = np.empty(0, dtype=np.float32)
                lg_nat_crop = np.empty(0, dtype=np.float32)
                lg_w55_ev = w55_ens_logits[m] if has_v24_w55_ref else np.empty(0, dtype=np.float32)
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

    scored_v25 = []
    for cm in cand_modes:
        cb_p = float(np.mean(res_b[cm]["cell_bal_tpr_1pct_pool"]))
        dm_f = float(np.nanmean(res_b[cm]["fpr_dark_at_indist1"]))
        ex_f = float(np.nanmean(res_b[cm]["fpr_domains_at_indist1"]))
        ok_f = (np.isnan(dm_f) or dm_f <= 0.025) and (np.isnan(ex_f) or ex_f <= 0.025)
        scored_v25.append(((1 if ok_f else 0, cb_p), cm))
    scored_v25.sort(key=lambda x: x[0], reverse=True)
    winner_mode = scored_v25[0][1]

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
        save_v25_checkpoint(
            p_h16, "v24_head16_frozen", src_meta["preprocessor_state_dict"], src_meta["head16_state_dict"],
            thresholds=_nat_thresholds_for("v24_head16_frozen"), metadata={"folds_evaluated": selected_folds},
        )
        saved_by_mode["v24_head16_frozen"] = p_h16

        a_w = float(args.wise_alpha)
        for arm in arm_specs:
            arm_m = src_meta["arms"][arm.arm_key]
            init_sd = src_meta[f"{arm.init_head_key}_state_dict"]
            p_arm = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.mode_name}{ckpt_out.suffix}")
            save_v25_checkpoint(
                p_arm, arm.mode_name, src_meta["preprocessor_state_dict"], arm_m["head_sd"],
                thresholds=_nat_thresholds_for(arm.mode_name),
                metadata={"folds_evaluated": selected_folds, "spectrum": arm_m["spectrum"]},
                lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"], wise_scale_mult=1.0,
            )
            saved_by_mode[arm.mode_name] = p_arm
            if arm.wise_mode_name is not None:
                wise_sd = {k: (1.0 - a_w) * init_sd[k] + a_w * arm_m["head_sd"][k] for k in arm_m["head_sd"]}
                p_wis = ckpt_out.with_name(f"{ckpt_out.stem}_{arm.wise_mode_name}{ckpt_out.suffix}")
                save_v25_checkpoint(
                    p_wis, arm.wise_mode_name, src_meta["preprocessor_state_dict"], wise_sd,
                    thresholds=_nat_thresholds_for(arm.wise_mode_name),
                    metadata={"folds_evaluated": selected_folds, "spectrum": arm_m["spectrum"]},
                    lora_state_dict=arm_m["lora_sd"], lora_config=arm_m["lora_cfg"], wise_scale_mult=a_w,
                )
                saved_by_mode[arm.wise_mode_name] = p_wis

        shutil.copy2(saved_by_mode[winner_mode], ckpt_out)
        print(f"[Select v2.5 Winner] Selected `{winner_mode}` -> {ckpt_out}", flush=True)

    if args.fold_checkpoints_out:
        f_out = Path(args.fold_checkpoints_out)
        f_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": "v2.5_folds",
                "selected_winner": winner_mode,
                "evaluated_folds": selected_folds,
                "wise_alpha": float(args.wise_alpha),
                "folds": fold_ckpt_entries,
            },
            f_out,
        )
        print(f"[saved] v2.5 fold checkpoints -> {f_out}", flush=True)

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
        w55_write_modes = [m for m in report_modes if (m != "v24_lora_r8_qkv" or has_v24_w55_ref)]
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

    rep: List[str] = []
    rep.append("=" * 154)
    rep.append(
        f"PER-TOKEN DETECTOR v2.5 REPORT: r={args.lora_r} (alpha={args.lora_alpha}) ATTENTION + FFN (`fc1, fc2`) LoRA ABLATION LADDER"
    )
    rep.append("=" * 154)
    rep.append(
        f"  Protocol: folds={selected_folds}/{N_FOLDS}, arms={[a.mode_name for a in arm_specs]}, "
        f"attn_lr={args.attn_lora_lr}, ffn_lr={args.ffn_lora_lr}, plus=L{args.lora_plus_start_layer}-{args.lora_end_layer} "
        f"(q={args.plus_nat_quantile}, margin={args.plus_syn_margin}, ep={args.plus_lora_epochs}) | Winner={winner_mode}"
    )
    rep.append("")
    rep.append(f"1. HEADLINE PART B: CELL-BALANCED (31 CELLS) & OPERATING POINTS (FOLDS={selected_folds}):")
    rep.append(
        f"  {'Mode':<24} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | {'FoldSD':>6} | {'CB@1%InD':>8} | "
        f"{'CB@1%Post':>9} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Z-Match':>7} | {'Nat R2':>7}"
    )
    rep.append("  " + "-" * 128)
    for m in report_modes:
        fsd = float(np.std(res_b[m]["cell_bal_tpr_1pct_pool"])) * 100.0
        r2_s = f"{mv(m,'oos_r2_nat')*100:+6.1f}%" if not math.isnan(mv(m, "oos_r2_nat")) else "   n/a "
        rep.append(
            f"  {m:<24} | {mv(m,'cell_bal_auroc'):8.3f} | {mv(m,'pauroc_2pct'):7.4f} | "
            f"{mv(m,'cell_bal_tpr_1pct_pool')*100:8.2f}% | {fsd:5.2f}% | "
            f"{mv(m,'cell_bal_tpr_1pct_indist')*100:7.2f}% | {fpct(mv(m,'cell_bal_tpr_1pct_post'),9)} | "
            f"{fpct(mv(m,'cell_bal_tpr_1pct_dark'),9)} | {fpct(mv(m,'cell_bal_tpr_1pct_domains'),8)} | "
            f"{mv(m,'z_matched_auroc'):7.3f} | {r2_s}"
        )

    rep.append("")
    rep.append("1b. LOGIT CALIBRATION & RIGHT-TAIL SPREAD AUDIT (EVALUATED OOF FOLDS):")
    rep.append(
        f"  {'Mode':<24} | {'Nat q50':>8} | {'Nat q95':>8} | {'Nat q99':>8} | {'Nat Max':>8} | "
        f"{'Syn q25':>8} | {'Syn q50':>8} | {'Syn q75':>8} | {'SynMax':>8} | {'q50-q99':>8}"
    )
    rep.append("  " + "-" * 120)
    for m in report_modes:
        nat_oof = oof_logits[m][nat_global_idx]
        syn_oof = oof_logits[m][len(nat.seqs) : n_locked_benchmark]
        nv = nat_oof[~np.isnan(nat_oof)]
        sv = syn_oof[~np.isnan(syn_oof)]
        if len(nv) > 0 and len(sv) > 0:
            nq50, nq95, nq99, nmax = np.quantile(nv, [0.50, 0.95, 0.99, 1.0])
            sq25, sq50, sq75, smax = np.quantile(sv, [0.25, 0.50, 0.75, 1.0])
            rep.append(
                f"  {m:<24} | {nq50:+8.2f} | {nq95:+8.2f} | {nq99:+8.2f} | {nmax:+8.2f} | "
                f"{sq25:+8.2f} | {sq50:+8.2f} | {sq75:+8.2f} | {smax:+8.2f} | {sq50 - nq99:+8.2f}"
            )

    if fold_spectra:
        rep.append("")
        rep.append("1c. LORA SINGULAR-VALUE SPECTRUM & ATTN vs. FFN UPDATE AUDIT:")
        rep.append(
            f"  {'Fold / Arm':<28} | {'Rank r':>6} | {'EffRank':>8} | {'S_8/S_1':>8} | {'S_r/S_1':>8} | {'||dW_attn||':>11} | {'||dW_ffn||':>10}"
        )
        rep.append("  " + "-" * 94)
        for fi, sp_map in fold_spectra:
            for m_arm, sd_s in sp_map.items():
                rep.append(
                    f"  {f'F{fi} {m_arm}':<28} | {int(sd_s['r']):6d} | {sd_s['erank']:8.2f} | "
                    f"{sd_s['s8_over_s1']:8.3f} | {sd_s['send_over_s1']:8.3f} | "
                    f"{sd_s['mean_frob_attn']:11.3f} | {sd_s['mean_frob_ffn']:10.3f}"
                )

    w55_show_modes = [m for m in report_modes if len(res_b[m].get("w55_cell_bal_tpr_1pct_pool", [])) > 0]
    if w55_eval_slices and w55_show_modes:
        rep.append("")
        rep.append(
            f"2. HELD-OUT WAVE-5.5 HARD-EVADER STRESS-TEST ({len(w55_all_eval_global)} UNSEEN <25%-ID SEQS ACROSS {len(w55_eval_slices)} CELLS, 0% OVERLAP):"
        )
        rep.append(
            f"  {'Mode':<24} | {'W55 CB AUROC':>12} | {'W55 CB TPR@1%Pool':>17} | {'W55 CB FNR@1%Pool':>17} | {'W55 CB TPR@1%InD':>16} | {'Pooled@1%Pool':>13}"
        )
        rep.append("  " + "-" * 112)
        for m in w55_show_modes:
            w_tpr = mv(m, "w55_cell_bal_tpr_1pct_pool")
            rep.append(
                f"  {m:<24} | {mv(m,'w55_cell_bal_auroc'):12.3f} | {w_tpr*100:16.2f}% | {(1.0-w_tpr)*100:16.2f}% | "
                f"{mv(m,'w55_cell_bal_tpr_1pct_indist')*100:15.2f}% | {mv(m,'w55_tpr_1pct_pool')*100:12.2f}%"
            )

        tbl_cols = [m for m in ("v22_posneg_scr", "v24_head16_frozen", "v24_lora_r8_qkv", "lora_r32_qkv", "lora_r32_qkv_ffn", "lora_r32_ffn_plus") if m in w55_show_modes]
        sort_m = winner_mode if winner_mode in w55_show_modes else tbl_cols[-1]
        rep.append("")
        rep.append(f"2b. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT FNR @ 1% POOL FPR (SORTED HARDEST -> EASIEST BY `{sort_m}`):")
        hdr_w = f"  {'W5.5 Holdout Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N_ev':>4} | " + " | ".join(f"{c[-11:]:>11}" for c in tbl_cols)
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
                + " | ".join(f"{v:10.1f}%" for v in vals_w)
            )

    rep.append("")
    rep.append("3. SUBGROUP FALSE POSITIVE, CONSTRUCT-CROP & THRESHOLD AUDIT:")
    rep.append(
        f"  {'Mode':<24} | {'Dark@InD1%':>10} | {'Post@InD1%':>10} | {'ExDom@InD1%':>11} | {'ExDom@Pool1%':>12} | "
        f"{'AA-Out@1%':>9} | {'E+K+A@1%':>8} | {'CropNatFPR':>10} | {'CropSynTPR':>10} | {'Mean q99':>9}"
    )
    rep.append("  " + "-" * 132)
    for m in report_modes:
        q99_m = mv(m, "fold_q99_pool")
        rep.append(
            f"  {m:<24} | {mv(m,'fpr_dark_at_indist1')*100:9.2f}% | {mv(m,'fpr_post_at_indist1')*100:9.2f}% | "
            f"{fpct(mv(m,'fpr_domains_at_indist1'),11)} | {fpct(mv(m,'fpr_domains_at_pool1'),12)} | "
            f"{mv(m,'fpr_himahal_at_pool1')*100:8.2f}% | {mv(m,'fpr_eka_at_pool1')*100:7.2f}% | "
            f"{fpct(mv(m,'crop_nat_fpr_pool1'),10)} | {fpct(mv(m,'crop_syn_tpr_pool1'),10)} | {q99_m:+8.2f}"
        )

    if mini_loao_res:
        rep.append("")
        rep.append("4. HEADLINE HARD-EVADER MINI-LOAO (UNSEEN ARCHITECTURE ZERO-SHOT TRANSFER, FOLD 0):")
        loao_show = [m for m in ("v22_posneg_scr", "v24_head16_frozen", "lora_r32_qkv", "lora_r32_qkv_ffn", "lora_r32_ffn_plus") if m in trained_modes]
        hdr_l = f"  {'Held-Out Arch':<16} | " + " | ".join(f"{m[:18]:>18}" for m in loao_show)
        rep.append(hdr_l)
        rep.append("  " + "-" * (len(hdr_l) - 2))
        for arch_s in mini_arches:
            cols_l = [
                f"{mini_loao_res[arch_s][m]['auroc']:.3f} ({mini_loao_res[arch_s][m]['tpr_1pct_pool']*100:4.1f}%)"
                for m in loao_show
            ]
            rep.append(f"  {arch_s:<16} | " + " | ".join(f"{c:>18}" for c in cols_l))

    cell_cols = [m for m in ("v22_posneg_scr", "v24_head16_frozen", "v24_lora_r8_qkv", "lora_r32_qkv", "lora_r32_qkv_ffn", "lora_r32_ffn_plus") if m in report_modes]
    sort_c = winner_mode if winner_mode in report_modes else cell_cols[-1]
    rep.append("")
    rep.append(f"5. PER-CELL FNR @ 1% POOL FPR (= EVASION RATE, SORTED HARDEST -> EASIEST BY `{sort_c}`):")
    hdr_c = f"  {'Cell':<25} | {'Arch':<11} | {'Cond':<9} | {'N':>4} | " + " | ".join(f"{c[-11:]:>11}" for c in cell_cols)
    rep.append(hdr_c)
    rep.append("  " + "-" * (len(hdr_c) - 2))
    cell_rows = [(1.0 - float(np.mean(res_b_cells[c][sort_c]["tpr_1pct_pool"])), c) for c in clean_names]
    cell_rows.sort(key=lambda x: -x[0])
    for _, cname in cell_rows:
        sp = cells[cname].spec
        vals_c = [(1.0 - float(np.mean(res_b_cells[cname][mk]["tpr_1pct_pool"]))) * 100.0 for mk in cell_cols]
        rep.append(
            f"  {cname:<25} | {sp.arch:<11} | {sp.conditioning:<9} | {len(cells[cname].seqs):4d} | "
            + " | ".join(f"{v:10.1f}%" for v in vals_c)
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
    ap = argparse.ArgumentParser(description="Train & benchmark PerTokenDetector v2.5 (r=32 Attention + FFN LoRA Ablation Ladder).")
    ap.add_argument("--natural-fasta", type=str, default=None)
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(REPO_ROOT / "round2" / "natural_aux_hardmine_pool.fasta"))
    ap.add_argument("--v24-ref-oof", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_4.tsv"))
    ap.add_argument("--v24-ref-w55", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_4.tsv"))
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
    ap.add_argument("--folds", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--oob-epochs", type=int, default=8)
    ap.add_argument("--head-warmup-epochs", type=int, default=5)
    ap.add_argument("--head-warmup-lr", type=float, default=1.2e-3)
    ap.add_argument("--tail-loss-weight", type=float, default=0.60)
    ap.add_argument("--label-smooth", type=float, default=0.02)
    ap.add_argument("--lora-arms", type=str, default="qkv,ffn,plus", help="Comma-separated arms from {qkv,ffn,plus}")
    ap.add_argument("--lora-v24-start-layer", type=int, default=16)
    ap.add_argument("--lora-plus-start-layer", type=int, default=14)
    ap.add_argument("--lora-end-layer", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0, help="alpha=32 at r=32 gives rsLoRA scale=1.0 (matched to r=8 alpha=16 scale=2.0)")
    ap.add_argument("--attn-lora-dropout", type=float, default=0.10)
    ap.add_argument("--ffn-lora-dropout", type=float, default=0.15)
    ap.add_argument("--v24-lora-epochs", type=int, default=5)
    ap.add_argument("--plus-lora-epochs", type=int, default=6)
    ap.add_argument("--lora-micro-batch", type=int, default=32)
    ap.add_argument("--attn-lora-lr", type=float, default=1.8e-4)
    ap.add_argument("--ffn-lora-lr", type=float, default=1.2e-4)
    ap.add_argument("--v24-lora-head-lr", type=float, default=2.5e-5)
    ap.add_argument("--plus-lora-head-lr", type=float, default=5.0e-5)
    ap.add_argument("--plus-nat-quantile", type=float, default=0.992)
    ap.add_argument("--plus-syn-margin", type=float, default=1.65)
    ap.add_argument("--plus-nat-tail-mult", type=float, default=4.2)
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
    ap.add_argument("--raw-cache-dir", type=str, default="/root/plm_gen/_v25_raw_cache")
    ap.add_argument("--checkpoint-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_5.pt"))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--fold-checkpoints-out", type=str, default=str(REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v2_5_folds.pt"))
    ap.add_argument("--oof-out", type=str, default=str(REPO_ROOT / "round2" / "oof_predictions_v2_5.tsv"))
    ap.add_argument("--w55-stress-out", type=str, default=str(REPO_ROOT / "round2" / "wave55_stress_predictions_v2_5.tsv"))
    ap.add_argument("--report-out", type=str, default=str(REPO_ROOT / "round2" / "train_lora_detector_v2_5_report.txt"))
    ap.add_argument("--worker-task-json", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--lora-subworker-pt", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--predict-fasta", type=str, default=None)
    ap.add_argument("--predict-out", "--out-tsv", dest="predict_out", type=str, default=None)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.predict_fasta:
        ckpt_p = Path(args.checkpoint) if args.checkpoint else Path(args.checkpoint_out)
        score_fasta_with_v25_checkpoint(
            checkpoint_path=ckpt_p,
            fasta_path=Path(args.predict_fasta),
            out_tsv=Path(args.predict_out) if args.predict_out else None,
            device=args.device,
            batch_size=args.eval_batch_size,
        )
        return
    run_v25_pipeline(args)


if __name__ == "__main__":
    main()
