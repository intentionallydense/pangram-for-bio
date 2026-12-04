#!/usr/bin/env python3
"""v2.7 Clean Vector Detector Head, Differentiable Preprocessor & ESM-2 LoRA Wrapper.

Empirically grounded in the Fold-0 + Wave-5.5 + 4-Arch Mini-LOAO shootout (`eval_slim_head_v26_report.txt`):
  1. Deletes `x_global` / `global_proj` (`-90k` params; lifted Part-B `+3.74pp` and Wave-5.5 `+3.23pp`
     at 1% Pool FPR while eliminating `DarkMatter` / `Excised_Domains` fold-identity tail spikes).
  2. Deletes the 6 fragile scalar features (`off24`, `off33`, `norm24`, `norm33`, straight-through `rank_mass`,
     and `margin_lp`), keeping the clean per-AA-centered `152d` (`L24+L33`) or `186d` (`L12+L24+L33`) token vector
     that achieved #1 unseen-generator Wave-5.5 Mini-LOAO transfer (`19.6%`).
  3. Strips out all `v2.4` side-branch scaffolding (`tok_head`, 7-dim `q_feats`, `0.35 * q_skip`, and
     `pre_bn_norm = LayerNorm(519)`), while preserving the `k=5` local residue trunk + 4-head gated vector
     attention pool (`512d`) -> uncapped `MLP(512 -> 128 -> 1)` (`136.7k` params on `152d`, `141.1k` on `186d`).
  4. Adds a zero-initialized low-rank Stage-B projection adapter (`LowRankProjAdapter`, `r=16`, `B=0` at init)
     on `(c24 - M24)` and `(c33 - M33)` so Stage A stays 100% locked to the natural 64-PC subspace (`0` extra
     Stage-A params), while Stage-B LoRA can smoothly read signed off-PCA directions (and interpolate cleanly
     back to `0` under WiSE-FT).
"""
from __future__ import annotations

import collections
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_pertoken_detector as base
from common import CANONICAL_AA_STR
from train_lora_detector_v2_3 import (
    LoRALinear,
    extract_lora_state_dict,
    load_lora_state_dict,
    patch_esm2_sdpa,
    set_lora_scale_mult,
    set_lora_train_mode,
)
from train_lora_detector_v2_5 import ALL_V25_PROJS, inject_esm2_lora_v25

SEED = base.SEED
D_EMB = base.D_EMB
AA_TO_ID = base.AA_TO_ID

# Clean 152d slice of the legacy 158d preprocessor:
#   [0:64] proj24, [64:128] proj33, [128:148] lp20/5, [148] act_lp/3, [150] ent_lp/2.5, [156] cos24_33, [157] delta33
V27_CLEAN_152_INDICES: Tuple[int, ...] = tuple(list(range(0, 149)) + [150, 156, 157])
# Legacy 2 probability-rank scalar indices in 158d (scale-invariant in lp20 space, zero unsigned hidden norms):
#   [149] margin_lp/3, [151] rank_mass
V27_LOGIT2_SCALAR_INDICES: Tuple[int, ...] = (149, 151)
# Legacy 6 calculated scalar indices in 158d:
#   [149] margin_lp/3, [151] rank_mass, [152] off24, [153] off33, [154] norm24, [155] norm33
V27_LEGACY_SCALAR_INDICES: Tuple[int, ...] = (149, 151, 152, 153, 154, 155)
N_LOGIT2_SCALARS = len(V27_LOGIT2_SCALAR_INDICES)  # 2
N_LEGACY_SCALARS = len(V27_LEGACY_SCALAR_INDICES)  # 6
D_TOK_V27_BASE = len(V27_CLEAN_152_INDICES)  # 152
N_PCS_L12_DEFAULT = 32
D_TOK_V27_L12 = D_TOK_V27_BASE + N_PCS_L12_DEFAULT + 2  # 186 (`+32` L12 PCs + `cos12_24` + `cos12_33`)
D_TOK_V27_L12_LOGIT2 = D_TOK_V27_L12 + N_LOGIT2_SCALARS  # 188 (`186d` + `margin_lp/3` + `rank_mass`)
D_TOK_V27_L12_SCALARS = D_TOK_V27_L12 + N_LEGACY_SCALARS  # 192 (`186d` + 6 legacy scalars)

VALID_LEGACY_SCALAR_MODES: Tuple[str, ...] = ("none", "logit2", "all6")


def resolve_legacy_scalar_mode(
    include_legacy_scalars: bool = False,
    legacy_scalar_mode: Optional[str] = None,
) -> str:
    """Resolve scalar mode into `'none'` (0), `'logit2'` (`margin_lp/3, rank_mass`), or `'all6'` (6 legacy scalars)."""
    if legacy_scalar_mode is not None and str(legacy_scalar_mode) != "none":
        mode = str(legacy_scalar_mode)
    elif include_legacy_scalars:
        mode = "all6"
    else:
        mode = "none"
    if mode not in VALID_LEGACY_SCALAR_MODES:
        raise ValueError(f"Unknown legacy_scalar_mode={mode!r}; expected one of {VALID_LEGACY_SCALAR_MODES}")
    return mode


def n_scalars_for_mode(legacy_scalar_mode: str) -> int:
    if legacy_scalar_mode == "none":
        return 0
    if legacy_scalar_mode == "logit2":
        return N_LOGIT2_SCALARS
    if legacy_scalar_mode == "all6":
        return N_LEGACY_SCALARS
    raise ValueError(f"Unknown legacy_scalar_mode={legacy_scalar_mode!r}")


def infer_legacy_scalar_mode_from_prep_sd(prep_sd: Dict[str, torch.Tensor]) -> str:
    """Infer `'none'`, `'logit2'`, or `'all6'` directly from a saved `V27CleanTokenPreprocessor` state_dict."""
    if "SD24" in prep_sd:
        return "all6"
    if "mu_f_tok" not in prep_sd:
        return "none"
    d_tok = int(prep_sd["mu_f_tok"].size(1))
    n_pcs = int(prep_sd["W24_scaled"].size(1)) if "W24_scaled" in prep_sd else 64
    n_pcs_l12 = int(prep_sd["W12_scaled"].size(1)) if "W12_scaled" in prep_sd else 0
    base_d = 2 * n_pcs + 24 + ((n_pcs_l12 + 2) if n_pcs_l12 > 0 else 0)
    extra = d_tok - base_d
    if extra == N_LOGIT2_SCALARS:
        return "logit2"
    if extra == N_LEGACY_SCALARS:
        return "all6"
    return "none"


# =============================================================================
# 1. Zero-Init Low-Rank Off-PCA Residual Adapter + Clean Token Preprocessor
# =============================================================================

class LowRankProjAdapter(nn.Module):
    """Zero-initialized low-rank (`d_emb -> r -> n_pcs`) residual adapter around a frozen PCA projection.

    At initialization (`proj_B == 0`), contributes identically `0.0` so Stage-A head warmup sees the exact
    frozen natural PCA basis. During Stage-B LoRA, standard AdamW weight decay shrinks `proj_A, proj_B -> 0`
    (anchoring back toward the natural PCA basis rather than shrinking the base PCA features), and `scale_mult`
    scales identically with `LoRALinear` during WiSE-FT interpolation.
    """

    def __init__(self, d_emb: int = D_EMB, n_pcs: int = 64, r: int = 16, dropout: float = 0.10):
        super().__init__()
        self.d_emb = int(d_emb)
        self.n_pcs = int(n_pcs)
        self.r = int(r)
        self.scale_mult: float = 1.0
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.proj_A = nn.Parameter(torch.empty(self.r, self.d_emb))
        self.proj_B = nn.Parameter(torch.zeros(self.n_pcs, self.r))
        nn.init.kaiming_uniform_(self.proj_A, a=5 ** 0.5)

    def forward(self, x_centered: torch.Tensor) -> torch.Tensor:
        if self.scale_mult == 0.0:
            return torch.zeros(
                (*x_centered.shape[:-1], self.n_pcs),
                device=x_centered.device,
                dtype=x_centered.dtype,
            )
        h = F.linear(self.drop(x_centered), self.proj_A)
        out = F.linear(h, self.proj_B)
        return out * (float(self.scale_mult) / float(max(1, self.r) ** 0.5))


class V27CleanTokenPreprocessor(nn.Module):
    """Differentiable per-AA-centered token preprocessor for v2.7 (`152d` L24+L33, or `186d` L12+L24+L33).

    Eliminates:
      - `x_global` (1280d whole-protein mean-pooled L33 shortcut)
      - `off24, off33, norm24, norm33` (unsigned L2 norms that drift upward under LoRA updates)
      - `rank_mass` (hard-step straight-through indicator) and redundant `margin_lp`
    """

    def __init__(
        self,
        n_pcs: int = 64,
        n_pcs_l12: int = 0,
        d_emb: int = D_EMB,
        adapter_r: int = 16,
        adapter_dropout: float = 0.10,
        include_legacy_scalars: bool = False,
        legacy_scalar_mode: Optional[str] = None,
        rank_tau: float = 12.0,
    ):
        super().__init__()
        self.n_pcs = int(n_pcs)
        self.n_pcs_l12 = int(n_pcs_l12)
        self.use_l12 = self.n_pcs_l12 > 0
        self.legacy_scalar_mode = resolve_legacy_scalar_mode(include_legacy_scalars, legacy_scalar_mode)
        self.include_legacy_scalars = self.legacy_scalar_mode == "all6"
        self.rank_tau = float(rank_tau)
        self.d_emb = int(d_emb)
        self.adapter_r = int(adapter_r)

        extra_l12 = (self.n_pcs_l12 + 2) if self.use_l12 else 0
        extra_leg = n_scalars_for_mode(self.legacy_scalar_mode)
        self.d_tok = 2 * self.n_pcs + 24 + extra_l12 + extra_leg
        self.d_global = 0

        self.register_buffer("mu_24", torch.zeros(20, d_emb))
        self.register_buffer("mu_33", torch.zeros(20, d_emb))
        self.register_buffer("M24", torch.zeros(d_emb))
        self.register_buffer("M33", torch.zeros(d_emb))
        self.register_buffer("W24_scaled", torch.zeros(d_emb, n_pcs))  # W24 / SD24
        self.register_buffer("W33_scaled", torch.zeros(d_emb, n_pcs))  # W33 / SD33
        if self.legacy_scalar_mode == "all6":
            self.register_buffer("SD24", torch.ones(n_pcs))
            self.register_buffer("SD33", torch.ones(n_pcs))

        if self.use_l12:
            self.register_buffer("mu_12", torch.zeros(20, d_emb))
            self.register_buffer("M12", torch.zeros(d_emb))
            self.register_buffer("W12_scaled", torch.zeros(d_emb, self.n_pcs_l12))

        self.register_buffer("mu_f_tok", torch.zeros(20, self.d_tok))

        if self.adapter_r > 0:
            self.adapter24: Optional[LowRankProjAdapter] = LowRankProjAdapter(
                d_emb=d_emb, n_pcs=n_pcs, r=self.adapter_r, dropout=adapter_dropout
            )
            self.adapter33: Optional[LowRankProjAdapter] = LowRankProjAdapter(
                d_emb=d_emb, n_pcs=n_pcs, r=self.adapter_r, dropout=adapter_dropout
            )
            self.adapter12: Optional[LowRankProjAdapter] = (
                LowRankProjAdapter(d_emb=d_emb, n_pcs=self.n_pcs_l12, r=self.adapter_r, dropout=adapter_dropout)
                if self.use_l12
                else None
            )
        else:
            self.adapter24 = None
            self.adapter33 = None
            self.adapter12 = None

        self.set_adapters_trainable(False)

    @classmethod
    def from_v24_preprocessor(
        cls,
        prep_158: nn.Module,
        adapter_r: int = 16,
        adapter_dropout: float = 0.10,
        include_legacy_scalars: bool = False,
        legacy_scalar_mode: Optional[str] = None,
    ) -> "V27CleanTokenPreprocessor":
        """Initialize exact `152d` / `154d` (`logit2`) / `158d` (`all6`) `V27CleanTokenPreprocessor`
        from a fitted `FoldTokenPreprocessor` or `DiffFoldTokenPreprocessor` (`< 1e-5` numerical parity).
        """
        mode = resolve_legacy_scalar_mode(include_legacy_scalars, legacy_scalar_mode)
        sd = prep_158.state_dict()
        n_pcs = int(sd["W24"].size(1))
        d_emb = int(sd["W24"].size(0))
        inst = cls(
            n_pcs=n_pcs,
            n_pcs_l12=0,
            d_emb=d_emb,
            adapter_r=adapter_r,
            adapter_dropout=adapter_dropout,
            legacy_scalar_mode=mode,
        )
        with torch.no_grad():
            inst.mu_24.copy_(sd["mu_24"].float())
            inst.mu_33.copy_(sd["mu_33"].float())
            inst.M24.copy_(sd["M24"].float())
            inst.M33.copy_(sd["M33"].float())
            inst.W24_scaled.copy_(sd["W24"].float() / sd["SD24"].float().unsqueeze(0))
            inst.W33_scaled.copy_(sd["W33"].float() / sd["SD33"].float().unsqueeze(0))
            if mode == "all6":
                inst.SD24.copy_(sd["SD24"].float())
                inst.SD33.copy_(sd["SD33"].float())
                sel_cols = V27_CLEAN_152_INDICES + V27_LEGACY_SCALAR_INDICES
            elif mode == "logit2":
                sel_cols = V27_CLEAN_152_INDICES + V27_LOGIT2_SCALAR_INDICES
            else:
                sel_cols = V27_CLEAN_152_INDICES
            idx_t = torch.tensor(sel_cols, dtype=torch.long, device=sd["mu_f158"].device)
            inst.mu_f_tok.copy_(sd["mu_f158"].float().index_select(1, idx_t))
        inst.set_adapters_trainable(False)
        return inst

    @staticmethod
    def _fit_whitened_pca(X_tok: torch.Tensor, n_comp: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit mean `M` (`d_emb,`), whitened PCA projection `W_scaled = W / SD` (`d_emb, n_comp`),
        and `SD` (`n_comp,`) on AA-centered natural training tokens `X_tok` (`N_tok, d_emb`).
        """
        d_emb = int(X_tok.size(1))
        mean_v = X_tok.mean(dim=0)
        Xc = X_tok - mean_v.unsqueeze(0)
        cov = (Xc.T @ Xc) / max(1, Xc.size(0) - 1)
        evals, evecs = torch.linalg.eigh(cov)
        take = min(int(n_comp), d_emb)
        W = evecs[:, -take:].flip(1).contiguous()
        var = evals[-take:].flip(0).clamp(min=0.0)
        max_idx = torch.argmax(torch.abs(W), dim=0)
        signs = torch.sign(W[max_idx, torch.arange(take, device=W.device)])
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        W = W * signs.unsqueeze(0)
        sd = torch.sqrt(var + 1e-6)
        W_scaled = W / sd.unsqueeze(0)
        if take < n_comp:
            W_pad = torch.zeros((d_emb, n_comp), device=X_tok.device, dtype=torch.float32)
            W_pad[:, :take] = W_scaled
            sd_pad = torch.ones((n_comp,), device=X_tok.device, dtype=torch.float32)
            sd_pad[:take] = sd
            return mean_v, W_pad, sd_pad
        return mean_v, W_scaled, sd

    @torch.no_grad()
    def fit_from_natural_batches(
        self,
        nat_batches: Sequence[Dict[str, torch.Tensor]],
        tok_sample_cap_per_seq: int = 24,
        seed: int = SEED,
    ) -> "V27CleanTokenPreprocessor":
        """Fit fold-local AA centers (`mu_24, mu_33[, mu_12]`), whitened PCA axes (`W24_scaled, W33_scaled[, W12_scaled]`),
        and post-feature per-AA centering (`mu_f_tok`) strictly from natural training sequences (`152d` or `186d`).

        Each dict in `nat_batches` contains `(B, L, ...)` tensors: `t24`, `t33`, `lp20`, `aa_ids`, `mask`,
        and (when `self.use_l12=True`) `t12`.
        """
        dev = self.mu_24.device
        rng = np.random.RandomState(seed)

        sum24 = torch.zeros((20, self.d_emb), device=dev, dtype=torch.float64)
        sum33 = torch.zeros((20, self.d_emb), device=dev, dtype=torch.float64)
        sum12 = torch.zeros((20, self.d_emb), device=dev, dtype=torch.float64) if self.use_l12 else None
        cnt_aa = torch.zeros(20, device=dev, dtype=torch.float64)

        samp24_list: List[torch.Tensor] = []
        samp33_list: List[torch.Tensor] = []
        samp12_list: List[torch.Tensor] = []
        samp_aa_list: List[torch.Tensor] = []

        for batch in nat_batches:
            t24 = batch["t24"].to(dev).float()
            t33 = batch["t33"].to(dev).float()
            t12 = batch["t12"].to(dev).float() if self.use_l12 else None
            aa = batch["aa_ids"].to(dev).long()
            m = batch["mask"].to(dev).bool()

            flat_m = m.reshape(-1)
            flat_aa = aa.reshape(-1)[flat_m]
            sum24.index_add_(0, flat_aa, t24.reshape(-1, self.d_emb)[flat_m].double())
            sum33.index_add_(0, flat_aa, t33.reshape(-1, self.d_emb)[flat_m].double())
            if self.use_l12:
                assert t12 is not None and sum12 is not None
                sum12.index_add_(0, flat_aa, t12.reshape(-1, self.d_emb)[flat_m].double())
            cnt_aa.index_add_(0, flat_aa, torch.ones_like(flat_aa, dtype=torch.float64))

            for bi in range(t24.size(0)):
                valid_pos = torch.nonzero(m[bi], as_tuple=False).squeeze(-1)
                n_v = int(valid_pos.numel())
                if n_v == 0:
                    continue
                if n_v > tok_sample_cap_per_seq:
                    pick_np = rng.choice(n_v, size=tok_sample_cap_per_seq, replace=False)
                    valid_pos = valid_pos[torch.from_numpy(pick_np).to(dev, dtype=torch.long)]
                samp24_list.append(t24[bi, valid_pos])
                samp33_list.append(t33[bi, valid_pos])
                if self.use_l12:
                    assert t12 is not None
                    samp12_list.append(t12[bi, valid_pos])
                samp_aa_list.append(aa[bi, valid_pos])

        denom = cnt_aa.clamp(min=1.0).unsqueeze(1)
        self.mu_24.copy_((sum24 / denom).float())
        self.mu_33.copy_((sum33 / denom).float())
        if self.use_l12:
            assert sum12 is not None
            self.mu_12.copy_((sum12 / denom).float())

        s_aa = torch.cat(samp_aa_list, dim=0)
        s24_c = torch.cat(samp24_list, dim=0) - self.mu_24[s_aa]
        s33_c = torch.cat(samp33_list, dim=0) - self.mu_33[s_aa]
        m24, w24_s, sd24 = self._fit_whitened_pca(s24_c, self.n_pcs)
        m33, w33_s, sd33 = self._fit_whitened_pca(s33_c, self.n_pcs)
        self.M24.copy_(m24)
        self.W24_scaled.copy_(w24_s)
        self.M33.copy_(m33)
        self.W33_scaled.copy_(w33_s)
        if self.include_legacy_scalars:
            self.SD24.copy_(sd24)
            self.SD33.copy_(sd33)
        if self.use_l12:
            s12_c = torch.cat(samp12_list, dim=0) - self.mu_12[s_aa]
            m12, w12_s, _ = self._fit_whitened_pca(s12_c, self.n_pcs_l12)
            self.M12.copy_(m12)
            self.W12_scaled.copy_(w12_s)

        # Fit `mu_f_tok` with adapters zeroed (`scale_mult=0.0`) so Stage-A natural residues are zero-mean per AA
        prev_scales = [mod.scale_mult for mod in (self.adapter24, self.adapter33, self.adapter12) if mod is not None]
        self.set_adapter_scale_mult(0.0)
        self.mu_f_tok.zero_()
        f_sum = torch.zeros((20, self.d_tok), device=dev, dtype=torch.float64)
        f_cnt = torch.zeros(20, device=dev, dtype=torch.float64)
        for batch in nat_batches:
            t24 = batch["t24"].to(dev).float()
            t33 = batch["t33"].to(dev).float()
            lp20 = batch["lp20"].to(dev).float()
            aa = batch["aa_ids"].to(dev).long()
            m = batch["mask"].to(dev).bool()
            t12 = batch["t12"].to(dev).float() if self.use_l12 else None
            f_raw, _ = self.forward(t24, t33, lp20, aa, m, t12=t12)
            flat_m = m.reshape(-1)
            flat_aa = aa.reshape(-1)[flat_m]
            f_sum.index_add_(0, flat_aa, f_raw.reshape(-1, self.d_tok)[flat_m].double())
            f_cnt.index_add_(0, flat_aa, torch.ones_like(flat_aa, dtype=torch.float64))
        self.mu_f_tok.copy_((f_sum / f_cnt.clamp(min=1.0).unsqueeze(1)).float())
        for mod, sc in zip((m for m in (self.adapter24, self.adapter33, self.adapter12) if m is not None), prev_scales):
            mod.scale_mult = sc
        return self

    def set_adapters_trainable(self, trainable: bool) -> None:
        for mod in (self.adapter24, self.adapter33, self.adapter12):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(trainable)

    def set_adapter_scale_mult(self, scale_mult: float) -> None:
        for mod in (self.adapter24, self.adapter33, self.adapter12):
            if mod is not None:
                mod.scale_mult = float(scale_mult)

    def adapter_parameters(self) -> List[nn.Parameter]:
        out: List[nn.Parameter] = []
        for mod in (self.adapter24, self.adapter33, self.adapter12):
            if mod is not None:
                out.extend(p for p in mod.parameters() if p.requires_grad)
        return out

    def forward(
        self,
        t24: torch.Tensor,
        t33: torch.Tensor,
        lp20: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
        t12: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None]:
        eps = 1e-8
        t24_f = t24.float()
        t33_f = t33.float()
        lp20_f = lp20.float()
        mask_f = mask.unsqueeze(-1).float()
        p20 = torch.exp(lp20_f)

        c24 = t24_f - self.mu_24[aa_ids]
        c33 = t33_f - self.mu_33[aa_ids]

        c24_m = c24 - self.M24
        c33_m = c33 - self.M33
        proj24_base = c24_m @ self.W24_scaled
        proj33_base = c33_m @ self.W33_scaled
        proj24 = proj24_base + self.adapter24(c24_m) if self.adapter24 is not None else proj24_base
        proj33 = proj33_base + self.adapter33(c33_m) if self.adapter33 is not None else proj33_base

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

        parts = [
            proj24,
            proj33,
            lp20_f / 5.0,
            act_lp / 3.0,
            ent_lp / 2.5,
            cos24_33,
            delta33,
        ]

        if self.use_l12:
            if t12 is None:
                raise ValueError("V27CleanTokenPreprocessor(use_l12=True) requires `t12` hidden states.")
            t12_f = t12.float()
            c12 = t12_f - self.mu_12[aa_ids]
            c12_m = c12 - self.M12
            proj12 = c12_m @ self.W12_scaled
            if self.adapter12 is not None:
                proj12 = proj12 + self.adapter12(c12_m)
            norm12_raw = torch.sqrt(torch.sum(c12 ** 2, dim=-1, keepdim=True) + eps)
            cos12_24 = torch.sum(c12 * c24, dim=-1, keepdim=True) / (norm12_raw * norm24_raw)
            cos12_33 = torch.sum(c12 * c33, dim=-1, keepdim=True) / (norm12_raw * norm33_raw)
            parts.extend([proj12, cos12_24, cos12_33])

        if self.legacy_scalar_mode in ("logit2", "all6"):
            max_lp = lp20_f.max(dim=-1, keepdim=True).values
            margin_lp = act_lp - max_lp
            hard_gt = (lp20_f > act_lp).to(dtype=lp20_f.dtype)
            not_self = 1.0 - F.one_hot(aa_ids, num_classes=20).to(dtype=lp20_f.dtype)
            soft_gt = not_self * torch.sigmoid((lp20_f - act_lp) * self.rank_tau)
            step_ind = hard_gt + (soft_gt - soft_gt.detach())
            rank_mass = torch.sum(p20 * step_ind, dim=-1, keepdim=True)
            parts.extend([margin_lp / 3.0, rank_mass])

            if self.legacy_scalar_mode == "all6":
                w24 = self.W24_scaled * self.SD24.unsqueeze(0)
                recon24 = (proj24_base * self.SD24) @ w24.T
                off24 = torch.sqrt(torch.sum((c24_m - recon24) ** 2, dim=-1, keepdim=True) + eps) / 20.0

                w33 = self.W33_scaled * self.SD33.unsqueeze(0)
                recon33 = (proj33_base * self.SD33) @ w33.T
                off33 = torch.sqrt(torch.sum((c33_m - recon33) ** 2, dim=-1, keepdim=True) + eps) / 20.0

                norm24 = norm24_raw / 25.0
                norm33 = norm33_raw / 25.0
                parts.extend([off24, off33, norm24, norm33])

        f_tok = torch.cat(parts, dim=-1)
        x_tok = (f_tok - self.mu_f_tok[aa_ids]) * mask_f
        return x_tok, None


# =============================================================================
# 2. Clean v2.7 Vector Per-Token Detector Head (~136.7k params, Zero Scaffolding)
# =============================================================================

class V27CleanPerTokenDetector(nn.Module):
    """Clean single-path vector-attention detector head (`137,733` params on `152d`, `142,085` on `186d`).

    Architecture:
      1. Local residue trunk (`k=5`):
           `Linear(d_in -> d_model) -> LayerNorm -> GELU -> Dropout`
           `+ pw_conv(dw_conv5(h))` (strictly masked before & after conv for exact padding invariance)
      2. 4-head gated vector attention pool:
           `alpha = softmax(att_w(tanh(att_v(h)) * sigmoid(att_u(h))))` -> `h_att (B, n_heads * d_model)`
      3. Calibrated sequence MLP (`pre_bn_norm = LayerNorm(512)` for cross-fold logit stability, no `q_feats`, no `q_skip`, no `x_global`):
           `LayerNorm(512) -> Linear(512 -> d_model) -> GELU -> Dropout -> Linear(d_model -> 1)` -> `s_seq (B,)`
    """

    def __init__(
        self,
        d_in: int = D_TOK_V27_BASE,
        d_model: int = 128,
        n_heads: int = 4,
        conv_kernel: int = 5,
        dropout: float = 0.25,
        use_pre_bn_norm: bool = True,
    ):
        super().__init__()
        assert conv_kernel % 2 == 1 and conv_kernel >= 1
        self.d_in = int(d_in)
        self.d_global = 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.conv_kernel = int(conv_kernel)
        self.use_pre_bn_norm = bool(use_pre_bn_norm)

        self.in_proj = nn.Sequential(
            nn.Linear(self.d_in, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.dw_conv = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.conv_kernel,
            padding=self.conv_kernel // 2,
            groups=self.d_model,
        )
        self.pw_conv = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.att_v = nn.Linear(self.d_model, self.d_model)
        self.att_u = nn.Linear(self.d_model, self.d_model)
        self.att_w = nn.Linear(self.d_model, self.n_heads)

        cat_dim = self.n_heads * self.d_model
        if self.use_pre_bn_norm:
            self.pre_bn_norm: nn.Module = nn.LayerNorm(cat_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(cat_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_head = nn.Linear(self.d_model, 1)

    def forward_with_attention(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(s_seq, h_seq, alpha)` where `alpha` has shape `(B, L, n_heads)` over valid residues."""
        mask_f = mask.unsqueeze(-1).float()
        h = self.in_proj(x_tok) * mask_f
        h_conv = self.dw_conv(h.transpose(1, 2)).transpose(1, 2) * mask_f
        h = h + self.pw_conv(h_conv) * mask_f

        gated = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        att_logits = self.att_w(gated).float().masked_fill(~mask.unsqueeze(-1), -1e9)
        alpha = (F.softmax(att_logits, dim=1) * mask_f.float()).to(dtype=h.dtype)
        h_att = torch.einsum("blh,bld->bhd", alpha, h).reshape(x_tok.size(0), -1)

        if self.use_pre_bn_norm:
            h_att = self.pre_bn_norm(h_att)
        h_seq = self.bottleneck(h_att)
        s_seq = self.seq_head(h_seq).squeeze(-1)
        return s_seq, h_seq, alpha

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del x_global  # intentionally ignored: zero global family shortcut
        return self.forward_with_attention(x_tok, mask)


class CrossFitEnsembleHead(nn.Module):
    """Dual frozen Stage-A ensemble head for 2-way cross-fitted Stage-B LoRA.

    - `heads_a` are trained strictly on half `S0` (`half_id == 0`) and score `S1` (`half_id == 1`) out-of-sample.
    - `heads_b` are trained strictly on half `S1` (`half_id == 1`) and score `S0` (`half_id == 0`) out-of-sample.
    - When `half_ids is None` (OOB val, held-out eval, or deployment inference), averages all heads equally:
      `0.5 * mean(heads_a) + 0.5 * mean(heads_b)`.
    """

    def __init__(
        self,
        heads_a: Sequence[V27CleanPerTokenDetector],
        heads_b: Sequence[V27CleanPerTokenDetector],
    ):
        super().__init__()
        assert len(heads_a) > 0 and len(heads_b) > 0, "CrossFitEnsembleHead requires non-empty heads_a and heads_b"
        self.heads_a = nn.ModuleList(list(heads_a))
        self.heads_b = nn.ModuleList(list(heads_b))
        self.d_in = int(self.heads_a[0].d_in)
        self.d_global = 0

    @staticmethod
    def is_crossfit_state_dict(sd: Dict[str, torch.Tensor]) -> bool:
        return any(k.startswith("heads_a.") for k in sd) and any(k.startswith("heads_b.") for k in sd)

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, torch.Tensor],
        d_in: int,
        d_model: int = 128,
        n_heads: int = 4,
        conv_kernel: int = 5,
        dropout: float = 0.25,
    ) -> "CrossFitEnsembleHead":
        a_idxs = sorted({int(k.split(".")[1]) for k in sd if k.startswith("heads_a.")})
        b_idxs = sorted({int(k.split(".")[1]) for k in sd if k.startswith("heads_b.")})
        has_pre_bn = any(k.endswith("pre_bn_norm.weight") for k in sd)
        heads_a = [
            V27CleanPerTokenDetector(
                d_in=d_in, d_model=d_model, n_heads=n_heads, conv_kernel=conv_kernel,
                dropout=dropout, use_pre_bn_norm=has_pre_bn,
            )
            for _ in a_idxs
        ]
        heads_b = [
            V27CleanPerTokenDetector(
                d_in=d_in, d_model=d_model, n_heads=n_heads, conv_kernel=conv_kernel,
                dropout=dropout, use_pre_bn_norm=has_pre_bn,
            )
            for _ in b_idxs
        ]
        inst = cls(heads_a=heads_a, heads_b=heads_b)
        inst.load_state_dict(sd, strict=True)
        return inst

    def forward(
        self,
        x_tok: torch.Tensor,
        mask: torch.Tensor,
        x_global: Optional[torch.Tensor] = None,
        half_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, None, None]:
        del x_global
        s_a = torch.stack([h(x_tok, mask, None)[0] for h in self.heads_a], dim=0).mean(dim=0)
        s_b = torch.stack([h(x_tok, mask, None)[0] for h in self.heads_b], dim=0).mean(dim=0)
        if half_ids is None:
            return 0.5 * (s_a + s_b), None, None
        use_a = half_ids.to(device=s_a.device) == 1
        return torch.where(use_a, s_a, s_b), None, None


# =============================================================================
# 3. Clean Sequence Tail-Margin Loss & Stratum-Aware Natural Quantile Tracker
# =============================================================================

class StratumNatQuantileTracker:
    """Tracks overall + per-stratum natural quantiles (`q98.5`) with Stage-B OOB anchoring (`P0.2`),
    preventing the `tau_nat` collapse feedback loop during Stage-B LoRA and aligning right tails across
    the 4 natural strata.

    Modes:
      - Stage A (`freeze_train_updates=False`): dynamically tracks per-stratum & global natural training
        quantiles (`self.tau`, `self.stratum_taus`), optionally bounded below by `tau_floor` / `nat_tau_floor`.
      - Stage B (`freeze_train_updates=True`): training naturals are still recorded into `self.train_tau_obs`
        for logging/diagnostics, but NEVER lower `tau_syn` or `tau_nat`! Instead, `update_from_oob_nat(...)`
        anchors `tau_nat` to the initial held-out OOB calibration (per-stratum + global) and keeps
        `effective_syn_tau()` >= `max(init_oob_q985, latest_oob_q985)`.
    """

    def __init__(
        self,
        maxlen_per_stratum: int = 1024,
        quantile: float = 0.985,
        init_tau: float = 1.5,
        tau_floor: Optional[float] = None,
        nat_tau_floor: Optional[float] = None,
        freeze_train_updates: bool = False,
        max_syn_tau: Optional[float] = None,
        max_nat_tau: Optional[float] = None,
    ):
        self.maxlen = int(maxlen_per_stratum)
        self.quantile = float(quantile)
        self.tau: float = float(init_tau)
        self.train_tau_obs: float = float(init_tau)
        self.tau_floor: Optional[float] = float(tau_floor) if tau_floor is not None else None
        self.nat_tau_floor: Optional[float] = float(nat_tau_floor) if nat_tau_floor is not None else None
        self.freeze_train_updates: bool = bool(freeze_train_updates)
        self.max_syn_tau: Optional[float] = float(max_syn_tau) if max_syn_tau is not None else None
        self.max_nat_tau: Optional[float] = float(max_nat_tau) if max_nat_tau is not None else None
        self.oob_tau: Optional[float] = None
        self.nat_anchor: Optional[float] = float(init_tau) if freeze_train_updates else None
        self._oob_nat_anchor_initialized: bool = False
        self.stratum_tau_anchors: Dict[int, float] = {}
        self.global_buf: Deque[float] = collections.deque(maxlen=self.maxlen * 2)
        self.stratum_bufs: Dict[int, Deque[float]] = {}
        self.stratum_taus: Dict[int, float] = {}
        self._pending_vals: List[np.ndarray] = []
        self._pending_strata: List[np.ndarray] = []

    def update_from_oob_nat(
        self,
        s_oob_nat: np.ndarray,
        oob_stratum_ids: Optional[np.ndarray] = None,
        lock_nat_anchor: bool = True,
        min_stratum_n: int = 25,
    ) -> float:
        """Calibrate `tau_syn` floor (and initial per-stratum `tau_nat` anchors) strictly from held-out
        `oob_val_nat` logits so Stage-B LoRA never relies on memorized training naturals.
        """
        vals_raw = np.asarray(s_oob_nat, dtype=np.float32)
        finite_m = np.isfinite(vals_raw)
        vals = vals_raw[finite_m]
        if vals.size < 16:
            return self.effective_syn_tau()

        # Use equal-stratum weighted quantile when >=2 valid natural strata are provided
        # so imbalanced OOB shards (e.g. 41.9% DarkMatter) don't skew the global `tau_nat` anchor.
        q_oob = float(np.quantile(vals, self.quantile))
        st_arr: Optional[np.ndarray] = None
        if oob_stratum_ids is not None and len(oob_stratum_ids) == len(s_oob_nat):
            st_arr = np.asarray(oob_stratum_ids, dtype=np.int64)[finite_m]
            valid_sids = [int(sid) for sid in np.unique(st_arr) if int(sid) >= 0 and int(np.sum(st_arr == sid)) > 0]
            if len(valid_sids) >= 2:
                w_bal = np.zeros(len(vals), dtype=np.float64)
                per_st = 1.0 / float(len(valid_sids))
                for sid in valid_sids:
                    m_s = st_arr == sid
                    w_bal[m_s] = per_st / float(np.sum(m_s))
                unassigned = st_arr < 0
                if np.any(unassigned):
                    w_bal[unassigned] = 1.0 / float(len(vals))
                    w_bal /= float(np.sum(w_bal))
                order = np.argsort(vals, kind="mergesort")
                cdf = np.cumsum(w_bal[order]) / float(np.sum(w_bal))
                q_oob = float(np.interp(float(self.quantile), cdf, vals[order]))
        self.oob_tau = q_oob
        if self.tau_floor is None:
            self.tau_floor = max(self.tau, q_oob)
        else:
            self.tau_floor = max(self.tau_floor, q_oob)

        if (not self._oob_nat_anchor_initialized) or (not lock_nat_anchor):
            self._oob_nat_anchor_initialized = True
            self.nat_anchor = q_oob
            if self.nat_tau_floor is None:
                self.nat_tau_floor = q_oob
            if st_arr is not None:
                for sid in np.unique(st_arr):
                    sid_i = int(sid)
                    if sid_i < 0:
                        continue
                    sub_v = vals[st_arr == sid_i]
                    if sub_v.size >= min_stratum_n:
                        q_st = float(np.quantile(sub_v, self.quantile))
                        # Clamp per-stratum anchor within [-1.0, +1.5] of global OOB q98.5 to avoid noise outliers
                        q_st_clamped = float(np.clip(q_st, q_oob - 1.0, q_oob + 1.5))
                        self.stratum_tau_anchors[sid_i] = q_st_clamped
        return self.effective_syn_tau()

    def record_microbatch_detached(
        self,
        s_seq: torch.Tensor,
        y: torch.Tensor,
        stratum_ids: Optional[torch.Tensor] = None,
    ) -> None:
        nat_m = y < 0.5
        if not bool(nat_m.any().item()):
            return
        vals = s_seq.detach()[nat_m].float().cpu().numpy()
        self._pending_vals.append(vals)
        if stratum_ids is not None:
            st_np = stratum_ids.detach()[nat_m].long().cpu().numpy()
        else:
            st_np = np.full(len(vals), -1, dtype=np.int64)
        self._pending_strata.append(st_np)

    def step_update(self) -> float:
        if not self._pending_vals:
            return self.effective_syn_tau()
        all_v = np.concatenate(self._pending_vals)
        all_s = np.concatenate(self._pending_strata)
        self._pending_vals.clear()
        self._pending_strata.clear()

        self.global_buf.extend(float(x) for x in all_v)
        if len(self.global_buf) >= 16:
            q_glob = float(np.quantile(np.fromiter(self.global_buf, dtype=np.float32), self.quantile))
            self.train_tau_obs = 0.70 * self.train_tau_obs + 0.30 * q_glob
            if not self.freeze_train_updates:
                self.tau = self.train_tau_obs

        if not self.freeze_train_updates:
            for sid in np.unique(all_s):
                sid_i = int(sid)
                if sid_i < 0:
                    continue
                buf = self.stratum_bufs.get(sid_i)
                if buf is None:
                    buf = collections.deque(maxlen=self.maxlen)
                    self.stratum_bufs[sid_i] = buf
                    self.stratum_taus[sid_i] = self.tau
                sub_v = all_v[all_s == sid_i]
                buf.extend(float(x) for x in sub_v)
                if len(buf) >= 16:
                    q_s = float(np.quantile(np.fromiter(buf, dtype=np.float32), self.quantile))
                    self.stratum_taus[sid_i] = 0.70 * self.stratum_taus[sid_i] + 0.30 * q_s

        return self.effective_syn_tau()

    def effective_syn_tau(self) -> float:
        base_t = self.nat_anchor if (self.freeze_train_updates and self.nat_anchor is not None) else self.tau
        if self.tau_floor is not None:
            base_t = max(base_t, self.tau_floor)
        if self.max_syn_tau is not None:
            base_t = min(base_t, self.max_syn_tau)
        return float(base_t)

    def effective_nat_tau(self) -> float:
        if self.freeze_train_updates and self.nat_anchor is not None:
            base_t = float(self.nat_anchor)
        elif self.nat_tau_floor is not None:
            base_t = max(self.tau, self.nat_tau_floor)
        else:
            base_t = self.tau
        if self.max_nat_tau is not None:
            base_t = min(base_t, self.max_nat_tau)
        return float(base_t)

    def nat_tau_tensor(self, stratum_ids: Optional[torch.Tensor], device: torch.device) -> torch.Tensor | float:
        """Return a single shared global `tau_nat` ceiling across all natural strata so heavy-tailed
        strata (e.g. `DarkMatter_Metagenomic`) are compressed down to the global/InDist 1%-FPR line
        rather than granted a lenient stratum-specific ceiling (`stratum_taus` remain tracked for diagnostics).
        """
        del stratum_ids, device
        return self.effective_nat_tau()


def compute_v27_tail_loss(
    s_seq: torch.Tensor,
    y: torch.Tensor,
    tau_syn_base: float,
    tau_nat_base: torch.Tensor | float,
    sample_weights: Optional[torch.Tensor] = None,
    label_smooth: float = 0.02,
    tail_weight: float = 0.60,
    syn_margin: float = 0.80,
    nat_buf: float = 0.60,
    nat_tail_mult: float = 3.5,
    logit_wall_thresh: float = 10.0,
    logit_wall_weight: float = 1e-2,
) -> torch.Tensor:
    """Clean sequence-only BCE + asymmetric 1%-FPR tail-margin objective (zero `s_tok_mean` scaffolding),
    plus a zero-interior soft outer quadratic wall outside `[-logit_wall_thresh, +logit_wall_thresh]`
    that prevents positive half-space rank-1 logit runaway under heavy hard-overlap / paired training.
    """
    y_sm = float(label_smooth) + (1.0 - 2.0 * float(label_smooth)) * y
    loss_bce = F.binary_cross_entropy_with_logits(s_seq, y_sm, reduction="none")

    if tail_weight > 0.0:
        syn_hinge = F.softplus(((float(tau_syn_base) + float(syn_margin)) - s_seq) * 1.5) / 1.5
        nat_hinge = F.softplus((s_seq - (tau_nat_base - float(nat_buf))) * 2.0) / 2.0
        per_tail = y * syn_hinge + (1.0 - y) * (float(nat_tail_mult) * nat_hinge)
        per_ex = loss_bce + float(tail_weight) * per_tail
    else:
        per_ex = loss_bce

    if float(logit_wall_weight) > 0.0 and float(logit_wall_thresh) > 0.0:
        per_ex = per_ex + float(logit_wall_weight) * F.relu(s_seq.abs() - float(logit_wall_thresh)).pow(2)

    if sample_weights is not None:
        return (per_ex * sample_weights).sum() / sample_weights.sum().clamp(min=1e-6)
    return per_ex.mean()


def compute_v27_paired_margin_loss(
    s_pos: torch.Tensor,
    s_neg: torch.Tensor,
    pair_weights: Optional[torch.Tensor] = None,
    paired_margin: float = 2.5,
    paired_beta: float = 1.5,
) -> torch.Tensor:
    """Shift-invariant within-family pairwise margin loss pushing each matched synthetic `s_pos`
    above its same-family natural counterpart `s_neg` by at least `paired_margin` logits.

    Because the objective depends only on `(s_pos - s_neg)`, it imparts zero global logit bias
    or `tau_nat` drift while explicitly suppressing family-identity shortcuts.
    """
    if s_pos.numel() == 0:
        return s_pos.new_tensor(0.0)
    diff = s_pos - s_neg
    beta = max(1e-4, float(paired_beta))
    per_pair = F.softplus((float(paired_margin) - diff) * beta) / beta
    if pair_weights is not None:
        return (per_pair * pair_weights).sum() / pair_weights.sum().clamp(min=1e-6)
    return per_pair.mean()


def _prepare_paired_units(
    n_samples: int,
    pair_edges: np.ndarray,
    pair_neg_weights: Optional[np.ndarray],
    sample_weights: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose `0..n_samples-1` into exact weight-conserving co-batched `(pos, neg)` pair units
    plus any remaining unpaired rows (unpaired synthetics, background naturals, or unpaired crop views).

    Invariant: summing visited weights over every row `i in 0..n_samples-1` across one epoch
    equals `sample_weights[i]` (or `1.0` when `sample_weights is None`) to float32 precision!
    """
    w_all = (
        np.asarray(sample_weights, dtype=np.float32)
        if sample_weights is not None
        else np.ones(n_samples, dtype=np.float32)
    )
    edges = np.asarray(pair_edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0:
        all_rows = np.arange(n_samples, dtype=np.int64)
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            all_rows,
            w_all.copy(),
        )

    valid = (
        (edges[:, 0] >= 0)
        & (edges[:, 0] < n_samples)
        & (edges[:, 1] >= 0)
        & (edges[:, 1] < n_samples)
    )
    edges = edges[valid]
    if len(edges) == 0:
        all_rows = np.arange(n_samples, dtype=np.int64)
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            all_rows,
            w_all.copy(),
        )

    p_rows = edges[:, 0].astype(np.int64)
    n_rows = edges[:, 1].astype(np.int64)

    # Split positive weight if a positive row were ever listed in >1 edge (normally 1:1)
    p_cnt = np.bincount(p_rows, minlength=n_samples).astype(np.float32)
    w_p = (w_all[p_rows] / np.maximum(1.0, p_cnt[p_rows])).astype(np.float32)

    if pair_neg_weights is not None:
        w_n = np.asarray(pair_neg_weights, dtype=np.float32)[valid]
    else:
        n_cnt = np.bincount(n_rows, minlength=n_samples).astype(np.float32)
        w_n = (w_all[n_rows] / np.maximum(1.0, n_cnt[n_rows])).astype(np.float32)

    covered = np.zeros(n_samples, dtype=np.float64)
    np.add.at(covered, p_rows, w_p.astype(np.float64))
    np.add.at(covered, n_rows, w_n.astype(np.float64))

    rem_w = w_all.astype(np.float64) - covered
    keep_unp = rem_w > 1e-5
    unp_rows = np.flatnonzero(keep_unp).astype(np.int64)
    unp_w = rem_w[keep_unp].astype(np.float32)
    return p_rows, n_rows, w_p, w_n, unp_rows, unp_w


def build_paired_epoch_batches(
    n_samples: int,
    pair_edges: np.ndarray,
    pair_neg_weights: Optional[np.ndarray],
    sample_weights: Optional[np.ndarray],
    batch_size: int,
    rng: np.random.RandomState,
) -> List[Tuple[np.ndarray, np.ndarray, int, np.ndarray]]:
    """Build one epoch of weight-conserving co-batched `(pair_pos, pair_neg, unpaired)` minibatches.

    Each returned tuple is `(sel_rows, sel_weights, n_pairs_b, pair_loss_weights)` where:
      - `sel_rows[:n_pairs_b]` are paired positives,
      - `sel_rows[n_pairs_b : 2*n_pairs_b]` are their exact matched-family natural counterparts,
      - `sel_rows[2*n_pairs_b:]` are unpaired positives (e.g. de-novo uncond synthetics) & background naturals.
    """
    p_rows, n_rows, w_p, w_n, unp_rows, unp_w = _prepare_paired_units(
        n_samples=n_samples,
        pair_edges=pair_edges,
        pair_neg_weights=pair_neg_weights,
        sample_weights=sample_weights,
    )
    n_pairs = len(p_rows)
    n_unp = len(unp_rows)
    tot_items = 2 * n_pairs + n_unp
    if tot_items == 0:
        return []

    bsz = max(2, int(batch_size))
    n_batches = max(1, (tot_items + bsz - 1) // bsz)

    perm_p = rng.permutation(n_pairs) if n_pairs > 0 else np.empty(0, dtype=np.int64)
    perm_u = rng.permutation(n_unp) if n_unp > 0 else np.empty(0, dtype=np.int64)
    p_splits = np.array_split(perm_p, n_batches)
    u_splits = np.array_split(perm_u, n_batches)

    batches: List[Tuple[np.ndarray, np.ndarray, int, np.ndarray]] = []
    for p_idx, u_idx in zip(p_splits, u_splits):
        m = int(len(p_idx))
        u = int(len(u_idx))
        if m == 0 and u == 0:
            continue
        if m > 0 and u > 0:
            sel = np.concatenate([p_rows[p_idx], n_rows[p_idx], unp_rows[u_idx]]).astype(np.int64)
            bw = np.concatenate([w_p[p_idx], w_n[p_idx], unp_w[u_idx]]).astype(np.float32)
            wp = w_p[p_idx].astype(np.float32)
        elif m > 0:
            sel = np.concatenate([p_rows[p_idx], n_rows[p_idx]]).astype(np.int64)
            bw = np.concatenate([w_p[p_idx], w_n[p_idx]]).astype(np.float32)
            wp = w_p[p_idx].astype(np.float32)
        else:
            sel = unp_rows[u_idx].astype(np.int64)
            bw = unp_w[u_idx].astype(np.float32)
            wp = np.empty(0, dtype=np.float32)
        batches.append((sel, bw, m, wp))
    return batches


def build_paired_length_bucketed_microbatches(
    n_samples: int,
    pair_edges: np.ndarray,
    pair_neg_weights: Optional[np.ndarray],
    sample_weights: Optional[np.ndarray],
    seq_lens: np.ndarray,
    micro_batch_size: int,
    rng: np.random.RandomState,
    mega_mult: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray, int, np.ndarray]]:
    """Length-bucketed version of `build_paired_epoch_batches` for Stage-B ESM-2 LoRA.

    Keeps every matched `(syn_F, nat_F)` pair in the SAME micro-batch (sorted by `max(len_syn, len_nat)`
    within mega-batches to minimize ESM-2 padding waste) while conserving exact per-example weights.
    """
    p_rows, n_rows, w_p, w_n, unp_rows, unp_w = _prepare_paired_units(
        n_samples=n_samples,
        pair_edges=pair_edges,
        pair_neg_weights=pair_neg_weights,
        sample_weights=sample_weights,
    )
    n_pairs = len(p_rows)
    n_unp = len(unp_rows)
    tot_items = 2 * n_pairs + n_unp
    if tot_items == 0:
        return []

    mbsz = max(2, int(micro_batch_size))
    n_total_mb = max(1, (tot_items + mbsz - 1) // mbsz)
    n_megas = max(1, (n_total_mb + max(1, int(mega_mult)) - 1) // max(1, int(mega_mult)))

    perm_p = rng.permutation(n_pairs) if n_pairs > 0 else np.empty(0, dtype=np.int64)
    perm_u = rng.permutation(n_unp) if n_unp > 0 else np.empty(0, dtype=np.int64)
    p_megas = np.array_split(perm_p, n_megas)
    u_megas = np.array_split(perm_u, n_megas)

    lens = np.asarray(seq_lens, dtype=np.int32)
    pair_lens = np.maximum(lens[p_rows], lens[n_rows]) if n_pairs > 0 else np.empty(0, dtype=np.int32)

    all_mbs: List[Tuple[np.ndarray, np.ndarray, int, np.ndarray]] = []
    for pm, um in zip(p_megas, u_megas):
        tot_m = 2 * len(pm) + len(um)
        if tot_m == 0:
            continue
        k_mb = max(1, (tot_m + mbsz - 1) // mbsz)
        pm_s = pm[np.argsort(pair_lens[pm])[::-1]] if len(pm) > 0 else pm
        um_s = um[np.argsort(lens[unp_rows[um]])[::-1]] if len(um) > 0 else um
        p_chunks = np.array_split(pm_s, k_mb)
        u_chunks = np.array_split(um_s, k_mb)
        mega_mbs: List[Tuple[np.ndarray, np.ndarray, int, np.ndarray]] = []
        for p_idx, u_idx in zip(p_chunks, u_chunks):
            m = int(len(p_idx))
            u = int(len(u_idx))
            if m == 0 and u == 0:
                continue
            if m > 0 and u > 0:
                sel = np.concatenate([p_rows[p_idx], n_rows[p_idx], unp_rows[u_idx]]).astype(np.int64)
                bw = np.concatenate([w_p[p_idx], w_n[p_idx], unp_w[u_idx]]).astype(np.float32)
                wp = w_p[p_idx].astype(np.float32)
            elif m > 0:
                sel = np.concatenate([p_rows[p_idx], n_rows[p_idx]]).astype(np.int64)
                bw = np.concatenate([w_p[p_idx], w_n[p_idx]]).astype(np.float32)
                wp = w_p[p_idx].astype(np.float32)
            else:
                sel = unp_rows[u_idx].astype(np.int64)
                bw = unp_w[u_idx].astype(np.float32)
                wp = np.empty(0, dtype=np.float32)
            mega_mbs.append((sel, bw, m, wp))
        rng.shuffle(mega_mbs)
        all_mbs.extend(mega_mbs)
    return all_mbs


# =============================================================================
# 4. Stage-A Head Trainer & Stage-B `ESM2LoRADetectorV27` Wrapper
# =============================================================================

def train_v27_clean_head(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    labels: np.ndarray,
    train_slots: torch.Tensor | np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    stratum_ids: Optional[np.ndarray] = None,
    col_indices: Optional[Sequence[int]] = None,
    d_model: int = 128,
    n_heads: int = 4,
    conv_kernel: int = 5,
    dropout: float = 0.25,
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
    pair_edges: Optional[np.ndarray] = None,
    pair_neg_weights: Optional[np.ndarray] = None,
    paired_co_batch: bool = False,
    paired_loss_weight: float = 0.0,
    paired_margin: float = 2.5,
    paired_beta: float = 1.5,
    oob_nat_slots: Optional[np.ndarray] = None,
    oob_syn_slots: Optional[np.ndarray] = None,
    oob_score_fn: Optional[Any] = None,
    select_mode: str = "best_oob",
    min_oob_epoch: int = 3,
    max_syn_tau: Optional[float] = 4.5,
    max_nat_tau: Optional[float] = 4.0,
    logit_wall_thresh: float = 10.0,
    logit_wall_weight: float = 1e-2,
    runaway_q99_abort: float = 50.0,
    log_prefix: Optional[str] = None,
    device: Optional[str | torch.device] = None,
    seed: int = SEED,
) -> Tuple[V27CleanPerTokenDetector, float]:
    """VRAM-safe CPU-streaming Stage-A trainer for `V27CleanPerTokenDetector`, supporting BOTH
    standard shuffled training (`paired_co_batch=False`) and optional within-family co-batched
    paired training (`paired_co_batch=True`, `paired_loss_weight > 0`), with per-epoch leak-free
    OOB `cb_pAUC2` early-stopping (`select_mode='best_oob'`) or top-3 SWA (`select_mode='swa_top3'`).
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

    net = V27CleanPerTokenDetector(
        d_in=d_in,
        d_model=d_model,
        n_heads=n_heads,
        conv_kernel=conv_kernel,
        dropout=dropout,
    ).to(dev_t)

    decay_p: List[nn.Parameter] = []
    nodecay_p: List[nn.Parameter] = []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            nodecay_p.append(p)
        else:
            decay_p.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "lr": lr, "weight_decay": weight_decay},
            {"params": nodecay_p, "lr": lr, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.15)

    slots_src = torch.as_tensor(train_slots, dtype=torch.long, device=src_dev)
    N = int(slots_src.numel())
    y_t = torch.tensor(labels, device=dev_t, dtype=torch.float32)
    w_t = torch.tensor(sample_weights, device=dev_t, dtype=torch.float32) if sample_weights is not None else None
    st_t = torch.tensor(stratum_ids, device=dev_t, dtype=torch.long) if stratum_ids is not None else None
    tracker = StratumNatQuantileTracker(
        maxlen_per_stratum=1024,
        quantile=nat_quantile,
        init_tau=1.5,
        max_syn_tau=max_syn_tau,
        max_nat_tau=max_nat_tau,
    )
    use_paired = bool(paired_co_batch) and (pair_edges is not None) and (len(pair_edges) > 0)

    do_oob = (
        select_mode in ("best_oob", "swa_top3")
        and oob_score_fn is not None
        and oob_nat_slots is not None
        and oob_syn_slots is not None
        and len(oob_nat_slots) > 0
        and len(oob_syn_slots) > 0
    )
    eff_min_ep = min(max(1, int(min_oob_epoch)), max(1, epochs))
    oob_snaps: List[Tuple[float, int, float, Dict[str, torch.Tensor]]] = []
    oob_history: List[Dict[str, Any]] = []

    for ep_i in range(epochs):
        net.train()
        if use_paired:
            assert pair_edges is not None
            paired_batches = build_paired_epoch_batches(
                n_samples=N,
                pair_edges=pair_edges,
                pair_neg_weights=pair_neg_weights,
                sample_weights=sample_weights,
                batch_size=batch_size,
                rng=rng,
            )
            for sel_np, bw_np, n_pairs_b, wp_np in paired_batches:
                sel_dev = torch.from_numpy(sel_np).to(device=dev_t, dtype=torch.long)
                sel_src = sel_dev if src_dev == dev_t else torch.from_numpy(sel_np).to(device=src_dev, dtype=torch.long)
                rows = slots_src[sel_src]
                bx = tok_feats[rows].to(device=dev_t, dtype=torch.float32, non_blocking=True)
                if col_idx_dev is not None:
                    bx = bx.index_select(-1, col_idx_dev)
                bm = tok_mask[rows].to(device=dev_t, non_blocking=True)
                by = y_t[sel_dev]
                bw = torch.from_numpy(bw_np).to(device=dev_t, dtype=torch.float32)
                bst = st_t[sel_dev] if st_t is not None else None

                opt.zero_grad(set_to_none=True)
                s_seq, _, _ = net(bx, bm, None)

                tracker.record_microbatch_detached(s_seq, by, bst)
                tau_nat_b = tracker.nat_tau_tensor(bst, dev_t)
                loss = compute_v27_tail_loss(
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
                    logit_wall_thresh=logit_wall_thresh,
                    logit_wall_weight=logit_wall_weight,
                )
                if float(paired_loss_weight) > 0.0 and n_pairs_b > 0:
                    wp_t = torch.from_numpy(wp_np).to(device=dev_t, dtype=torch.float32)
                    loss_pair = compute_v27_paired_margin_loss(
                        s_seq[:n_pairs_b],
                        s_seq[n_pairs_b : 2 * n_pairs_b],
                        pair_weights=wp_t,
                        paired_margin=paired_margin,
                        paired_beta=paired_beta,
                    )
                    loss = loss + float(paired_loss_weight) * loss_pair
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                tracker.step_update()
        else:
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
                bst = st_t[sel_dev] if st_t is not None else None

                opt.zero_grad(set_to_none=True)
                s_seq, _, _ = net(bx, bm, None)

                tracker.record_microbatch_detached(s_seq, by, bst)
                tau_nat_b = tracker.nat_tau_tensor(bst, dev_t)
                loss = compute_v27_tail_loss(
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
                    logit_wall_thresh=logit_wall_thresh,
                    logit_wall_weight=logit_wall_weight,
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                tracker.step_update()
        sched.step()

        ep_1idx = ep_i + 1
        do_diag_check = do_oob and (ep_1idx >= eff_min_ep or ep_1idx in (1, 2))
        if do_diag_check:
            assert oob_nat_slots is not None and oob_syn_slots is not None and oob_score_fn is not None
            sn_ep = predict_v27_clean_head(
                net, tok_feats, tok_mask, slots=oob_nat_slots, col_indices=col_indices, device=dev_t
            )
            ss_ep = predict_v27_clean_head(
                net, tok_feats, tok_mask, slots=oob_syn_slots, col_indices=col_indices, device=dev_t
            )
            if not (np.isfinite(sn_ep).all() and np.isfinite(ss_ep).all()):
                raise RuntimeError(
                    f"Stage-A non-finite OOB logits at epoch {ep_1idx}/{epochs} "
                    f"(tau_obs={tracker.train_tau_obs:+.2f}, tau_syn={tracker.effective_syn_tau():+.2f})"
                )
            oob_q99_ep = float(np.quantile(sn_ep, 0.99))
            oob_smax_ep = float(np.max(ss_ep))
            if float(runaway_q99_abort) > 0.0 and oob_q99_ep > float(runaway_q99_abort):
                raise RuntimeError(
                    f"Stage-A logit runaway detected at epoch {ep_1idx}/{epochs}: "
                    f"oob_nat_q99={oob_q99_ep:+.2f} > abort threshold {float(runaway_q99_abort):.1f} "
                    f"(oob_syn_max={oob_smax_ep:+.2f}, tau_obs={tracker.train_tau_obs:+.2f}, "
                    f"tau_nat={tracker.effective_nat_tau():+.2f}, tau_syn={tracker.effective_syn_tau():+.2f})"
                )
            m_ep = oob_score_fn(sn_ep, ss_ep)
            sc_ep = float(m_ep["oob_score"]) if isinstance(m_ep, dict) else float(m_ep)
            tau_ep = float(tracker.effective_syn_tau())
            if log_prefix and (ep_1idx in (1, 2, 4, 8, 12, epochs)):
                cb_p2 = float(m_ep.get("oob_cb_pauc2", float("nan"))) if isinstance(m_ep, dict) else float("nan")
                print(
                    f"{log_prefix} ep={ep_1idx:02d}/{epochs} "
                    f"tau_obs={tracker.train_tau_obs:+.2f} tau_eff=({tracker.effective_nat_tau():+.2f}/{tau_ep:+.2f}) "
                    f"oob_q99={oob_q99_ep:+.2f} syn_max={oob_smax_ep:+.2f} "
                    f"cb_pauc2={cb_p2:.4f} oob_sc={sc_ep:.4f}",
                    flush=True,
                )
            if ep_1idx >= eff_min_ep:
                oob_history.append({"epoch": ep_1idx, "oob_score": sc_ep, "tau": tau_ep, **(m_ep if isinstance(m_ep, dict) else {})})
                sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                oob_snaps.append((sc_ep, ep_1idx, tau_ep, sd_cpu))

    final_tau = float(tracker.effective_syn_tau())
    best_ep_sel = epochs
    if do_oob and oob_snaps:
        oob_snaps.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if select_mode == "swa_top3" and len(oob_snaps) >= 2:
            top_k = oob_snaps[: min(3, len(oob_snaps))]
            avg_sd = {
                k: torch.stack([s[3][k].float() for s in top_k], dim=0).mean(dim=0).to(dtype=top_k[0][3][k].dtype)
                for k in top_k[0][3]
            }
            net.load_state_dict({k: v.to(dev_t) for k, v in avg_sd.items()}, strict=True)
            final_tau = float(np.mean([s[2] for s in top_k]))
            best_ep_sel = int(top_k[0][1])
        else:
            _, best_ep_sel, final_tau, best_sd = oob_snaps[0]
            net.load_state_dict({k: v.to(dev_t) for k, v in best_sd.items()}, strict=True)

    net.best_oob_epoch_ = int(best_ep_sel)  # type: ignore[attr-defined]
    net.oob_history_ = oob_history  # type: ignore[attr-defined]
    net.eval()
    return net, final_tau


@torch.no_grad()
def predict_v27_clean_head(
    net: V27CleanPerTokenDetector,
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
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
        s_seq, _, _ = net(bx, bm, None)
        out[st:en] = s_seq.float().cpu().numpy()
    return out


class ESM2LoRADetectorV27(nn.Module):
    """End-to-end ESM-2 (`L12-32` or `L16-32`) LoRA + `V27CleanTokenPreprocessor` + `V27CleanPerTokenDetector`.

    Supports:
      - Optional `L12` hidden-state tap (`prep.use_l12=True`) alongside `L24` + `L33` + `lm_head` `lp20`
      - Layerwise LoRA parameter groups (e.g., `0.5x` LR on `L12-15` transition layers vs `1.0x` on `L16-32`)
      - Synchronized WiSE-FT scaling (`set_wise_scale_mult`) across both backbone LoRA modules and
        preprocessor `LowRankProjAdapter` modules!
    """

    def __init__(
        self,
        esm_model: nn.Module,
        alphabet: Any,
        prep: V27CleanTokenPreprocessor,
        head: nn.Module,
        lora_start_1idx: int = 12,
        lora_end_1idx: int = 32,
        lora_r: int = 32,
        lora_alpha: float = 32.0,
        attn_dropout: float = 0.10,
        ffn_dropout: float = 0.15,
        target_projs: Sequence[str] = ALL_V25_PROJS,
        train_proj_adapters: bool = True,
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
        self.target_projs = tuple(target_projs)
        self.train_proj_adapters = bool(train_proj_adapters)
        self.freeze_head_completely = bool(freeze_head_completely)
        self.ckpt_every_n = max(1, int(ckpt_every_n))

        self.attn_lora_modules, self.ffn_lora_modules = inject_esm2_lora_v25(
            self.esm_model,
            start_layer_1idx=self.lora_start_1idx,
            end_layer_1idx=self.lora_end_1idx,
            r=self.lora_r,
            alpha=self.lora_alpha,
            attn_dropout=attn_dropout,
            ffn_dropout=ffn_dropout,
            target_projs=self.target_projs,
        )
        self.lora_modules: List[LoRALinear] = self.attn_lora_modules + self.ffn_lora_modules
        self.prep = prep
        self.prep.set_adapters_trainable(self.train_proj_adapters)
        self.head = head

        n_layers = len(self.esm_model.layers)
        self.split_idx = max(0, self.lora_start_1idx - 1)
        self.l12_layer_0idx = min(n_layers - 1, max(0, (n_layers * 12) // 33 - 1))
        self.l24_layer_0idx = min(n_layers - 1, max(0, (n_layers * 24) // 33 - 1))

        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], dtype=torch.long)
        self.register_buffer("esm_aa_tok_ids", aa_tok_ids, persistent=False)

    def set_mode_train(self, is_train: bool) -> None:
        set_lora_train_mode(self.esm_model, is_train)
        self.prep.train(is_train and self.train_proj_adapters)
        if self.freeze_head_completely:
            self.head.eval()
        else:
            self.head.train(is_train)

    def set_wise_scale_mult(self, alpha: float) -> None:
        set_lora_scale_mult(self.esm_model, float(alpha))
        self.prep.set_adapter_scale_mult(float(alpha))

    def extract_stage_b_state_dict(self) -> Dict[str, Any]:
        """Snapshot all trainable Stage-B state (`ESM-2 LoRA` + `prep` buffers/adapters + `head`) on CPU
        so `bestep` / `wise` selection never loses `LowRankProjAdapter` weights.
        """
        return {
            "lora_state_dict": extract_lora_state_dict(self.esm_model),
            "prep_state_dict": {k: v.detach().cpu().clone() for k, v in self.prep.state_dict().items()},
            "head_state_dict": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
        }

    def load_stage_b_state_dict(self, state: Dict[str, Any], scale_mult: float = 1.0) -> None:
        load_lora_state_dict(self.esm_model, state["lora_state_dict"])
        self.prep.load_state_dict(state["prep_state_dict"], strict=True)
        self.head.load_state_dict(state["head_state_dict"], strict=True)
        self.set_wise_scale_mult(scale_mult)

    @torch.no_grad()
    def apply_wise_interpolation(
        self,
        head_init_sd: Dict[str, torch.Tensor],
        stage_b_state: Dict[str, Any],
        alpha: float,
    ) -> None:
        """Apply exact WiSE-FT interpolation at weight `alpha in [0, 1]` between Stage-A (`alpha=0`)
        and Stage-B (`alpha=1`): scales both ESM-2 LoRA and `LowRankProjAdapter` by `alpha`, and linearly
        interpolates `head` weights `(1 - alpha) * head_init + alpha * head_stage_b`.
        """
        a = float(alpha)
        load_lora_state_dict(self.esm_model, stage_b_state["lora_state_dict"])
        self.prep.load_state_dict(stage_b_state["prep_state_dict"], strict=True)
        head_b_sd = stage_b_state["head_state_dict"]
        blended = {
            k: ((1.0 - a) * head_init_sd[k].to(v.device, dtype=v.dtype) + a * v)
            for k, v in head_b_sd.items()
        }
        self.head.load_state_dict(blended, strict=True)
        self.set_wise_scale_mult(a)

    def build_layerwise_lora_param_groups(
        self,
        attn_lr: float,
        ffn_lr: float,
        attn_wd: float = 0.05,
        ffn_wd: float = 0.08,
        early_cutoff_1idx: int = 15,
        early_lr_mult: float = 0.50,
    ) -> List[Dict[str, Any]]:
        """Split LoRA parameters cleanly by `(early L12-15 vs main L16-32) x (attn vs ffn)` so extending
        `lora_start_1idx` down to `12` tapers smoothly instead of piling up updates at the `L16` boundary.
        """
        early_attn, main_attn = [], []
        early_ffn, main_ffn = [], []
        n_layers = len(self.esm_model.layers)
        st0 = max(0, self.lora_start_1idx - 1)
        en0 = min(n_layers, self.lora_end_1idx)

        for li in range(st0, en0):
            layer_1idx = li + 1
            is_early = layer_1idx <= early_cutoff_1idx
            layer = self.esm_model.layers[li]
            for proj_nm in ("q_proj", "k_proj", "v_proj", "out_proj"):
                mod = getattr(layer.self_attn, proj_nm, None)
                if isinstance(mod, LoRALinear):
                    (early_attn if is_early else main_attn).extend(p for p in mod.parameters() if p.requires_grad)
            for ffn_nm in ("fc1", "fc2"):
                mod = getattr(layer, ffn_nm, None)
                if isinstance(mod, LoRALinear):
                    (early_ffn if is_early else main_ffn).extend(p for p in mod.parameters() if p.requires_grad)

        groups: List[Dict[str, Any]] = []
        if early_attn:
            groups.append({"params": early_attn, "lr": attn_lr * early_lr_mult, "weight_decay": attn_wd})
        if main_attn:
            groups.append({"params": main_attn, "lr": attn_lr, "weight_decay": attn_wd})
        if early_ffn:
            groups.append({"params": early_ffn, "lr": ffn_lr * early_lr_mult, "weight_decay": ffn_wd})
        if main_ffn:
            groups.append({"params": main_ffn, "lr": ffn_lr, "weight_decay": ffn_wd})
        return groups

    def forward_batch_specs(
        self,
        b_specs: Sequence[Tuple[str, str, int]],
        batch_converter: Any,
        device: str | torch.device,
        use_bf16_autocast: bool = True,
        half_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = len(b_specs)
        _, _, b_toks = batch_converter([(f"x_{i}", sp[0]) for i, sp in enumerate(b_specs)])
        b_toks = b_toks.to(device, non_blocking=True)

        padding_mask = b_toks.eq(self.esm_model.padding_idx)
        attn_pad_mask = padding_mask if bool(padding_mask.any().item()) else None
        amp_enabled = bool(use_bf16_autocast and str(device).startswith("cuda") and torch.cuda.is_bf16_supported())

        r12_tbe: Optional[torch.Tensor] = None
        r24_tbe: Optional[torch.Tensor] = None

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
                for li in range(0, self.split_idx):
                    x, _ = self.esm_model.layers[li](
                        x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False
                    )
                    if self.prep.use_l12 and li == self.l12_layer_0idx:
                        r12_tbe = x
                    if li == self.l24_layer_0idx:
                        r24_tbe = x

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
                if self.prep.use_l12 and li == self.l12_layer_0idx:
                    r12_tbe = x
                if li == self.l24_layer_0idx:
                    r24_tbe = x
            assert r24_tbe is not None
            r24_full = r24_tbe.transpose(0, 1)
            r12_full = r12_tbe.transpose(0, 1) if r12_tbe is not None else None
            x_ln = self.esm_model.emb_layer_norm_after(x).transpose(0, 1)
            logits_aa = self.esm_model.lm_head(x_ln).index_select(-1, self.esm_aa_tok_ids)

        lp20_full = F.log_softmax(logits_aa.float(), dim=-1)
        r24_f = r24_full.float()
        r33_f = x_ln.float()
        r12_f = r12_full.float() if r12_full is not None else None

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
        t12_trim = (
            torch.gather(r12_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, r12_f.size(-1)))
            if r12_f is not None
            else None
        )

        x_tok, _ = self.prep(t24_trim, t33_trim, lp20_trim, aa_dev, mask_dev, t12=t12_trim)
        if isinstance(self.head, CrossFitEnsembleHead):
            s_seq, _, _ = self.head(x_tok, mask_dev, None, half_ids=half_ids)
        else:
            s_seq, _, _ = self.head(x_tok, mask_dev, None)
        return s_seq
