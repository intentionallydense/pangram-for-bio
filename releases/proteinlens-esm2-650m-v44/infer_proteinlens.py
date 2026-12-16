#!/usr/bin/env python3
"""Standalone inference CLI & Python API for ProteinLens (ESM-2 650M v4.4).

Supports three zero-leakage detector modes using public `esm2_t33_650M_UR50D` + checkpoints in this repo:
  - `frozen`: Multi-layer (`L6 + L32 + L33`, 64 PCs/layer + geom + lm_head/logit2, `d_in=222`) 3-seed
              PerTokenHead ensemble with strict fold-local PCA preprocessors embedded in each checkpoint.
  - `lora`:   All-33-layer (`L1..33`) Attention-only rsLoRA (`q, k, v, o`, default `r=8`) + `UniversalPangramReadout`.
  - `blend`:  50/50 OOB-Z calibrated ensemble combining `frozen` and `lora` (recommended; 5-fold CB pAUC@2% = 0.7499).

Example CLI:
    python infer_proteinlens.py --model-dir . --fasta proteins.fasta --mode blend --folds 0,1,2,3,4 --out scores.tsv

Example Python:
    from infer_proteinlens import ProteinLensESM2
    det = ProteinLensESM2(model_dir=".", mode="blend", folds=(0, 1, 2, 3, 4), device="cuda:0")
    results = det.score_sequences([("seq1", "MKTAYIAKQRQISFVKSHFSRQ...")])
"""
from __future__ import annotations

import argparse
import json
import math
import re
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from construct_normalizer import normalize_construct_seq
except ImportError:
    normalize_construct_seq = None

CANONICAL_AA_STR = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID: Dict[str, int] = {aa: i for i, aa in enumerate(CANONICAL_AA_STR)}

MAX_LEN = 512
TRIM_N = 10
TRIM_C = 5
ROPE_BUF_N = 2
ROPE_BUF_C = 2
L_MAX_TRIM = MAX_LEN - TRIM_N - TRIM_C  # 497


# =============================================================================
# 1. Input Preprocessing (`pre_esm`: tag strip + N-10/C-5 slice + 2aa RoPE buf)
# =============================================================================

def sanitize_aa_seq(seq: str) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(seq)).upper()
    return "".join(ch if ch in AA_TO_ID else "A" for ch in s)


def trim_bounds(L: int, trim_n: int = TRIM_N, trim_c: int = TRIM_C) -> Tuple[int, int]:
    if L >= trim_n + trim_c + 30:
        return trim_n, L - trim_c
    if L >= 15:
        st = min(trim_n, max(0, (L - 10) // 3))
        en = max(st + 10, L - min(trim_c, max(0, (L - 10) // 6)))
        return st, min(L, en)
    return 0, L


def prepare_esm_input(
    seq: str,
    strip_tags: bool = True,
    trim_n: int = TRIM_N,
    trim_c: int = TRIM_C,
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
) -> Tuple[str, str, int]:
    """Return `(s_esm, s_int, tok_offset)` matching ProteinLens v4.4 `pre_esm` preprocessing."""
    s_clean = sanitize_aa_seq(seq)
    if strip_tags and normalize_construct_seq is not None:
        s_norm = normalize_construct_seq(s_clean, sanitize=False)
    else:
        s_norm = s_clean
    s_cap = s_norm[:MAX_LEN]
    L = len(s_cap)
    st, en = trim_bounds(L, trim_n, trim_c)
    s_int = s_cap[st:en][:L_MAX_TRIM]
    en = st + len(s_int)
    esm_st = max(0, st - rope_buf_n)
    esm_en = min(L, en + rope_buf_c)
    s_esm = s_cap[esm_st:esm_en]
    tok_offset = 1 + (st - esm_st)
    return s_esm, s_int, tok_offset


# =============================================================================
# 2. ESM-2 SDPA + FP32-RoPE Patch (Exact v4.4 Training Parity)
# =============================================================================

def _sdpa_self_attn_forward(
    self: nn.Module,
    query: torch.Tensor,
    key: Optional[torch.Tensor] = None,
    value: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
    incremental_state: Optional[Dict[str, Any]] = None,
    need_weights: bool = False,
    static_kv: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    before_softmax: bool = False,
    need_head_weights: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if (
        need_weights
        or need_head_weights
        or before_softmax
        or incremental_state is not None
        or static_kv
        or attn_mask is not None
        or (key is not None and key is not query)
        or (value is not None and value is not query)
    ):
        return self._orig_mha_forward(
            query=query, key=key, value=value, key_padding_mask=key_padding_mask,
            incremental_state=incremental_state, need_weights=need_weights,
            static_kv=static_kv, attn_mask=attn_mask, before_softmax=before_softmax,
            need_head_weights=need_head_weights,
        )

    tgt_len, bsz, embed_dim = query.size()
    H, D = self.num_heads, self.head_dim
    q = self.q_proj(query) * self.scaling
    k = self.k_proj(query)
    v = self.v_proj(query)

    q = q.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)
    k = k.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)
    v = v.contiguous().view(tgt_len, bsz * H, D).transpose(0, 1)

    if self.rot_emb is not None:
        # Execute RoPE strictly in FP32 so positions >= 257 never suffer 7-bit bfloat16 rounding collisions
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            q, k = self.rot_emb(q.float(), k.float())
        if q.dtype != v.dtype:
            q = q.to(v.dtype)
        if k.dtype != v.dtype:
            k = k.to(v.dtype)

    q4, k4, v4 = q.view(bsz, H, tgt_len, D), k.view(bsz, H, tgt_len, D), v.view(bsz, H, tgt_len, D)
    sdpa_mask = (~key_padding_mask.to(torch.bool)[:, None, None, :]) if (key_padding_mask is not None and key_padding_mask.dim() > 0) else None
    attn_out = F.scaled_dot_product_attention(q4, k4, v4, attn_mask=sdpa_mask, dropout_p=0.0, is_causal=False, scale=1.0)
    attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(tgt_len, bsz, embed_dim)
    return self.out_proj(attn_out), None


def _fast_transformer_layer_forward(
    self: nn.Module,
    x: torch.Tensor,
    self_attn_mask: Optional[torch.Tensor] = None,
    self_attn_padding_mask: Optional[torch.Tensor] = None,
    need_head_weights: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    residual = x
    x = self.self_attn_layer_norm(x)
    x, attn = self.self_attn(
        query=x, key=x, value=x, key_padding_mask=self_attn_padding_mask,
        need_weights=need_head_weights, need_head_weights=need_head_weights, attn_mask=self_attn_mask,
    )
    x = residual + x
    residual = x
    x = self.final_layer_norm(x)
    x = F.gelu(self.fc1(x), approximate="none") if not hasattr(self, "_esm_gelu") else self._esm_gelu(self.fc1(x))
    return residual + self.fc2(x), attn


def patch_esm2_sdpa(esm_model: nn.Module) -> nn.Module:
    try:
        from esm.modules import gelu as esm_gelu
    except ImportError:
        esm_gelu = None
    for layer in esm_model.layers:
        if esm_gelu is not None:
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


def cast_esm_backbone_keep_fp32_rope(
    esm_model: nn.Module,
    device: torch.device,
    target_dtype: Optional[torch.dtype],
) -> nn.Module:
    esm_model = esm_model.eval().to(device)
    if target_dtype is not None:
        saved_inv = {
            mod: mod.inv_freq.detach().clone().to(device=device, dtype=torch.float32)
            for mod in esm_model.modules()
            if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor)
        }
        esm_model = esm_model.to(target_dtype)
        for mod, inv in saved_inv.items():
            mod.inv_freq = inv
            for attr in ("_seq_len_cached", "_cos_cached", "_sin_cached"):
                if hasattr(mod, attr):
                    setattr(mod, attr, None)
    return esm_model


# =============================================================================
# 3. Model Architectures (Exact Parity With v4.4 Checkpoints)
# =============================================================================

class V27CleanPerTokenDetector(nn.Module):
    """Per-token local Conv1D + 4-head gated vector attention detector head."""

    def __init__(
        self,
        d_in: int = 222,
        d_model: int = 128,
        n_heads: int = 4,
        conv_kernel: int = 5,
        dropout: float = 0.25,
        use_pre_bn_norm: bool = True,
    ):
        super().__init__()
        self.d_in = int(d_in)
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
            self.pre_bn_norm = nn.LayerNorm(cat_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(cat_dim, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_head = nn.Linear(self.d_model, 1)

    def forward(self, x_tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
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
        return self.seq_head(h_seq).squeeze(-1)


class UniversalPangramReadout(nn.Module):
    """Minimal `H_last` readout (`pooled_plus_eos`, 3,841 trainable parameters)."""

    def __init__(self, d_emb: int = 1280, eos_weight: float = 0.35):
        super().__init__()
        self.d_emb = int(d_emb)
        self.eos_weight = float(eos_weight)
        self.register_buffer("mu_aa", torch.zeros(20, self.d_emb))
        self.register_buffer("inv_rms_tok", torch.ones(1))
        self.register_buffer("mu_eos", torch.zeros(self.d_emb))
        self.register_buffer("inv_rms_eos", torch.ones(1))
        self.w_cls = nn.Linear(self.d_emb, 1, bias=True)
        self.w_gate = nn.Linear(self.d_emb, 1, bias=False)
        self.w_eos = nn.Linear(self.d_emb, 1, bias=False)

    def forward(
        self,
        h_res: torch.Tensor,
        h_eos: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        h_c = (h_res.float() - self.mu_aa[aa_ids]) * self.inv_rms_tok
        h_c = h_c * mask_f.unsqueeze(-1)
        s_tok = self.w_cls(h_c).squeeze(-1)
        s_mean = (s_tok * mask_f).sum(dim=1) / lengths
        gate_logits = self.w_gate(h_c).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = F.softmax(gate_logits, dim=1) * mask_f
        s_attn = (alpha * s_tok).sum(dim=1)
        s_pool = 0.5 * s_mean + 0.5 * s_attn
        ec = (h_eos.float() - self.mu_eos) * self.inv_rms_eos
        s_eos = self.w_eos(ec).squeeze(-1)
        return s_pool + self.eos_weight * s_eos


class LoRALinear(nn.Module):
    """Low-Rank Adapter wrapping a frozen `nn.Linear` projection."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 11.3137085):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.zeros((self.r, base_linear.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, self.r), device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.r > 0:
            a_w = self.lora_A.to(dtype=x.dtype)
            b_w = self.lora_B.to(dtype=x.dtype)
            delta = F.linear(F.linear(x, a_w), b_w) * self.scaling
            out = out + delta.to(out.dtype)
        return out


# =============================================================================
# 3. Feature Extraction From Self-Contained Preprocessor (`L6+L32+L33 logit2`)
# =============================================================================

@torch.no_grad()
def build_frozen_head_features(
    reps_by_layer: Dict[int, torch.Tensor],
    lp20: torch.Tensor,
    aa_ids: torch.Tensor,
    preproc: Dict[str, Any],
    stats_mode: str = "logit2",
) -> torch.Tensor:
    """Compute exact per-AA-centered token features `(L, d_in)` for one interior sequence from raw
    ESM-2 layer representations and 20-AA log-probabilities using a checkpoint's embedded `preprocessor`."""
    dev = lp20.device
    sl: List[int] = [int(l) for l in preproc["layers"]]
    pairs: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in preproc["pairs"]]
    eps = 1e-6
    L_i = int(aa_ids.numel())

    proj_map: Dict[int, torch.Tensor] = {}
    delta_map: Dict[int, torch.Tensor] = {}
    n_raw_map: Dict[int, torch.Tensor] = {}
    norm_map: Dict[int, torch.Tensor] = {}
    off_map: Dict[int, torch.Tensor] = {}
    c_ref_map: Dict[int, torch.Tensor] = {}
    c_ref_B_map: Dict[int, torch.Tensor] = {}

    for l in sl:
        tl = reps_by_layer[l].float()  # (L_i, d_emb)
        B_l = preproc["B_by_layer"][l].to(dev, dtype=torch.float32)
        mu_f = preproc["mu_fold_by_layer"][l].to(dev, dtype=torch.float32)
        mu_r = preproc["mu_ref_by_layer"][l].to(dev, dtype=torch.float32)
        M_B = preproc["M_in_B_by_layer"][l].to(dev, dtype=torch.float32)
        W_B = preproc["W_in_B_scaled_by_layer"][l].to(dev, dtype=torch.float32)
        rms_l = float(preproc["rms_by_layer"][l])

        cf = tl @ B_l
        ro = tl - cf @ B_l.T
        r_sq = torch.sum(ro ** 2, dim=-1)
        c_B = cf - (mu_f @ B_l)[aa_ids]
        c_ref_B_map[l] = c_B + ((mu_f - mu_r) @ B_l)[aa_ids]

        c_Bm = c_B - M_B
        proj = c_Bm @ W_B
        proj_map[l] = proj

        tot_sq = (torch.sum(c_B ** 2, dim=-1) + r_sq).clamp(min=0.0)
        n_raw = torch.sqrt(tot_sq + eps)
        n_raw_map[l] = n_raw
        norm_map[l] = (n_raw / rms_l).unsqueeze(-1)

        if stats_mode == "all6":
            SD_l = preproc["SD_by_layer"][l].to(dev, dtype=torch.float32)
            tot_m_sq = (torch.sum(c_Bm ** 2, dim=-1) + r_sq).clamp(min=0.0)
            proj_unscaled_sq = torch.sum((proj * SD_l) ** 2, dim=-1)
            off_map[l] = (torch.sqrt((tot_m_sq - proj_unscaled_sq).clamp(min=0.0) + eps) / rms_l).unsqueeze(-1)

        cl_ref = tl - mu_r[aa_ids]
        c_ref_map[l] = cl_ref
        st_sq = torch.zeros(L_i, device=dev, dtype=torch.float32)
        if L_i > 1:
            st_sq[1:] = torch.sum((cl_ref[1:] - cl_ref[:-1]) ** 2, dim=-1)
            st_sq[0] = st_sq[1]
        delta_map[l] = (torch.sqrt(st_sq.clamp(min=0.0) + eps) / rms_l).unsqueeze(-1)

    cos_list: List[torch.Tensor] = []
    for la, lb in pairs:
        B_a = preproc["B_by_layer"][la].to(dev, dtype=torch.float32)
        B_b = preproc["B_by_layer"][lb].to(dev, dtype=torch.float32)
        dmu_a = preproc["mu_fold_by_layer"][la].to(dev, dtype=torch.float32) - preproc["mu_ref_by_layer"][la].to(dev, dtype=torch.float32)
        dmu_b = preproc["mu_fold_by_layer"][lb].to(dev, dtype=torch.float32) - preproc["mu_ref_by_layer"][lb].to(dev, dtype=torch.float32)
        dot_ab = (
            torch.sum(c_ref_map[la] * c_ref_map[lb], dim=-1)
            - torch.sum(c_ref_B_map[la] * (dmu_b @ B_a)[aa_ids], dim=-1)
            - torch.sum(c_ref_B_map[lb] * (dmu_a @ B_b)[aa_ids], dim=-1)
            + torch.sum(dmu_a * dmu_b, dim=-1)[aa_ids]
        )
        cos_list.append((dot_ab / (n_raw_map[la] * n_raw_map[lb])).clamp(-1.0, 1.0).unsqueeze(-1))

    lp20_f = lp20.float()
    p20 = torch.exp(lp20_f)
    act_lp = lp20_f.gather(-1, aa_ids.unsqueeze(-1))
    ent_lp = -torch.sum(p20 * lp20_f, dim=-1, keepdim=True)
    max_lp = lp20_f.max(dim=-1, keepdim=True).values
    margin_lp = act_lp - max_lp
    rank_mass = torch.sum(p20 * (lp20_f > act_lp).to(dtype=lp20_f.dtype), dim=-1, keepdim=True)

    parts: List[torch.Tensor] = [proj_map[l] for l in sl]
    if stats_mode in ("geom", "lm_head", "logit2", "all6"):
        parts.extend([delta_map[l] for l in sl])
        parts.extend(cos_list)
    if stats_mode in ("lm_head", "logit2", "all6"):
        parts.extend([lp20_f / 5.0, act_lp / 3.0, ent_lp / 2.5])
    if stats_mode in ("logit2", "all6"):
        parts.extend([margin_lp / 3.0, rank_mass])
    if stats_mode == "all6":
        for l in sl:
            parts.extend([norm_map[l], off_map[l]])

    raw_feat = torch.cat(parts, dim=-1)
    mu_sel = preproc["mu_f_tok_selected"].to(dev, dtype=torch.float32)
    return raw_feat - mu_sel[aa_ids]


# =============================================================================
# 4. End-to-End Inference Runner (`ProteinLensESM2`)
# =============================================================================

class ProteinLensESM2:
    """High-level ProteinLens detector using `esm2_t33_650M_UR50D` + released `v4.4` checkpoints."""

    def __init__(
        self,
        model_dir: str | Path = ".",
        mode: str = "blend",
        folds: Sequence[int] = (0, 1, 2, 3, 4),
        lora_rank: int = 8,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if mode not in ("frozen", "lora", "blend"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'frozen', 'lora', or 'blend'")
        self.model_dir = Path(model_dir)
        self.mode = mode
        self.folds = [int(f) for f in folds]
        self.lora_rank = int(lora_rank)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            self.dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        else:
            self.dtype = dtype

        self.frozen_ckpts: Dict[int, Dict[str, Any]] = {}
        self.lora_ckpts: Dict[int, Dict[str, Any]] = {}
        for fi in self.folds:
            if self.mode in ("frozen", "blend"):
                fp = self.model_dir / "frozen_head" / f"fold{fi}__L6+L32+L33_pc64__logit2_ckpt.pt"
                self.frozen_ckpts[fi] = torch.load(fp, map_location="cpu", weights_only=False)
            if self.mode in ("lora", "blend"):
                sub = "lora_all33_r8" if self.lora_rank == 8 else "lora_all33_other_ranks"
                lp = self.model_dir / sub / f"main_r{self.lora_rank}_fold{fi}_ckpt.pt"
                self.lora_ckpts[fi] = torch.load(lp, map_location="cpu", weights_only=False)

        self._esm_model = None
        self._alphabet = None
        self._batch_converter = None
        self._aa20_tok_idx: Optional[torch.Tensor] = None

    def _ensure_esm(self) -> None:
        if self._esm_model is not None:
            return
        import esm

        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = cast_esm_backbone_keep_fp32_rope(patch_esm2_sdpa(model), self.device, self.dtype)
        self._esm_model = model
        self._alphabet = alphabet
        self._batch_converter = alphabet.get_batch_converter()
        self._aa20_tok_idx = torch.tensor(
            [alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=self.device, dtype=torch.long
        )

    @torch.no_grad()
    def _score_frozen_all_folds(
        self,
        specs: List[Tuple[str, str, int]],
        batch_size: int = 32,
    ) -> Dict[int, np.ndarray]:
        self._ensure_esm()
        model = self._esm_model
        bc = self._batch_converter
        aa20_idx = self._aa20_tok_idx
        N = len(specs)
        req_layers = sorted({l for ck in self.frozen_ckpts.values() for l in ck["layers"]})

        # Instantiate all fold × seed heads on device
        heads_by_fold: Dict[int, List[V27CleanPerTokenDetector]] = {}
        for fi, ck in self.frozen_ckpts.items():
            hlist = []
            for sd in ck["seed_state_dicts"]:
                h = V27CleanPerTokenDetector(
                    d_in=int(ck["d_in"]),
                    d_model=int(ck["d_model"]),
                    n_heads=int(ck.get("head_n_heads", 4)),
                    conv_kernel=int(ck.get("head_conv_kernel", 5)),
                    dropout=float(ck.get("head_dropout", 0.25)),
                ).to(self.device)
                h.load_state_dict(sd, strict=True)
                h.eval()
                hlist.append(h)
            heads_by_fold[fi] = hlist

        out_by_fold: Dict[int, np.ndarray] = {fi: np.zeros(N, dtype=np.float64) for fi in self.folds}
        amp_enabled = bool(self.device.type == "cuda" and self.dtype == torch.bfloat16)
        for st in range(0, N, batch_size):
            en = min(N, st + batch_size)
            batch_pairs = [(str(i), specs[i][0]) for i in range(st, en)]
            _, _, toks = bc(batch_pairs)
            toks = toks.to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                res = model(toks, repr_layers=req_layers, return_contacts=False)
            logits_20 = res["logits"][:, :, aa20_idx].float()
            lp20_all = F.log_softmax(logits_20, dim=-1)
            reps = res["representations"]

            for fi, ck in self.frozen_ckpts.items():
                preproc = ck["preprocessor"]
                feats_list, lens = [], []
                for k in range(en - st):
                    _, s_int, tok_off = specs[st + k]
                    L_i = len(s_int)
                    aa_t = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=self.device, dtype=torch.long)
                    reps_k = {l: reps[l][k, tok_off : tok_off + L_i] for l in ck["layers"]}
                    lp_k = lp20_all[k, tok_off : tok_off + L_i]
                    feats_list.append(build_frozen_head_features(reps_k, lp_k, aa_t, preproc, stats_mode=ck["stats_mode"]))
                    lens.append(L_i)
                max_L = max(lens)
                B_sz = len(feats_list)
                x_pad = torch.zeros((B_sz, max_L, int(ck["d_in"])), device=self.device, dtype=torch.float32)
                m_pad = torch.zeros((B_sz, max_L), device=self.device, dtype=torch.bool)
                for k, f_k in enumerate(feats_list):
                    x_pad[k, : lens[k]] = f_k
                    m_pad[k, : lens[k]] = True
                seed_logits = [h(x_pad, m_pad).detach().cpu().numpy() for h in heads_by_fold[fi]]
                out_by_fold[fi][st:en] = np.mean(seed_logits, axis=0)
        return out_by_fold

    @torch.no_grad()
    def _score_lora_all_folds(
        self,
        specs: List[Tuple[str, str, int]],
        batch_size: int = 32,
    ) -> Dict[int, np.ndarray]:
        self._ensure_esm()
        model = self._esm_model
        bc = self._batch_converter
        N = len(specs)
        n_layers = len(model.layers)

        # Attach LoRA wrappers once on the backbone, then swap weights cleanly per fold
        first_ck = self.lora_ckpts[self.folds[0]]
        st0 = max(0, int(first_ck["lora_start_1idx"]) - 1)
        en0 = min(n_layers, int(first_ck["lora_end_1idx"]))
        target_projs = ("q_proj", "k_proj", "v_proj", "out_proj")
        lora_modules: Dict[str, LoRALinear] = {}
        for li in range(st0, en0):
            mha = model.layers[li].self_attn
            mha.enable_torch_version = False
            for pname in target_projs:
                cur = getattr(mha, pname)
                if not isinstance(cur, LoRALinear):
                    cur = LoRALinear(cur, r=int(first_ck["rank"]), alpha=float(first_ck["alpha"])).to(self.device)
                    setattr(mha, pname, cur)
                lora_modules[f"layers.{li}.self_attn.{pname}"] = cur

        out_by_fold: Dict[int, np.ndarray] = {fi: np.zeros(N, dtype=np.float64) for fi in self.folds}
        amp_enabled = bool(self.device.type == "cuda" and self.dtype == torch.bfloat16)
        try:
            for fi, ck in self.lora_ckpts.items():
                st_dict = ck["bestep_state"]
                lsd = st_dict["lora_state_dict"]
                for prefix, mod in lora_modules.items():
                    mod.r = int(ck["rank"])
                    mod.alpha = float(ck["alpha"])
                    mod.scaling = float(ck["alpha"]) / max(1, int(ck["rank"]))
                    mod.lora_A.copy_(lsd[f"{prefix}.lora_A"].to(self.device, dtype=torch.float32))
                    mod.lora_B.copy_(lsd[f"{prefix}.lora_B"].to(self.device, dtype=torch.float32))

                head = UniversalPangramReadout(
                    d_emb=int(model.embed_dim),
                    eos_weight=float(ck.get("eos_weight", 0.35)),
                ).to(self.device)
                head.load_state_dict(st_dict["head_state_dict"], strict=True)
                head.eval()

                for st in range(0, N, batch_size):
                    en = min(N, st + batch_size)
                    batch_pairs = [(str(i), specs[i][0]) for i in range(st, en)]
                    _, _, toks = bc(batch_pairs)
                    toks = toks.to(self.device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        res = model(toks, repr_layers=[n_layers], return_contacts=False)
                    h_last = res["representations"][n_layers]
                    lens = [len(specs[i][1]) for i in range(st, en)]
                    max_L = max(lens)
                    B_sz = en - st
                    h_res = torch.zeros((B_sz, max_L, h_last.size(-1)), device=self.device, dtype=torch.float32)
                    h_eos = torch.zeros((B_sz, h_last.size(-1)), device=self.device, dtype=torch.float32)
                    aa_pad = torch.zeros((B_sz, max_L), device=self.device, dtype=torch.long)
                    m_pad = torch.zeros((B_sz, max_L), device=self.device, dtype=torch.bool)
                    for k in range(B_sz):
                        s_esm, s_int, tok_off = specs[st + k]
                        L_i = len(s_int)
                        h_res[k, :L_i] = h_last[k, tok_off : tok_off + L_i].float()
                        h_eos[k] = h_last[k, len(s_esm) + 1].float()
                        aa_pad[k, :L_i] = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=self.device, dtype=torch.long)
                        m_pad[k, :L_i] = True
                    out_by_fold[fi][st:en] = head(h_res, h_eos, aa_pad, m_pad).detach().cpu().numpy()
        finally:
            # Zero out LoRA adapters so subsequent frozen-mode calls see clean base weights
            for mod in lora_modules.values():
                mod.lora_B.zero_()
        return out_by_fold

    def score_sequences(
        self,
        records: Sequence[Tuple[str, str]],
        batch_size: int = 32,
        strip_tags: bool = True,
    ) -> List[Dict[str, Any]]:
        """Score a list of `(seq_id, aa_sequence)` tuples.

        Returns per-sequence dicts with `seq_id`, `length`, `score` (OOB-Z calibrated blend score
        for `mode='blend'`, or mean raw logit for single-arm modes), plus per-arm raw/Z scores.
        """
        specs = [prepare_esm_input(seq, strip_tags=strip_tags) for _, seq in records]
        fr_by_fold = self._score_frozen_all_folds(specs, batch_size=batch_size) if self.mode in ("frozen", "blend") else {}
        lo_by_fold = self._score_lora_all_folds(specs, batch_size=batch_size) if self.mode in ("lora", "blend") else {}

        results: List[Dict[str, Any]] = []
        for i, (sid, raw_seq) in enumerate(records):
            row: Dict[str, Any] = {"seq_id": sid, "raw_len": len(raw_seq), "interior_len": len(specs[i][1])}
            z_fr_vals, z_lo_vals, fr_raws, lo_raws, bl_vals = [], [], [], [], []
            for fi in self.folds:
                if fi in fr_by_fold:
                    v = float(fr_by_fold[fi][i])
                    fr_raws.append(v)
                    cal = self.frozen_ckpts[fi]["oob_calibration"]
                    z_fr_vals.append((v - float(cal["oob_nat_mean"])) / (float(cal["oob_nat_std"]) + 1e-8))
                if fi in lo_by_fold:
                    v = float(lo_by_fold[fi][i])
                    lo_raws.append(v)
                    cal = self.lora_ckpts[fi]["oob_calibration"]
                    z_lo_vals.append((v - float(cal["oob_nat_mean"])) / (float(cal["oob_nat_std"]) + 1e-8))
                if self.mode == "blend":
                    bl_vals.append(0.5 * z_fr_vals[-1] + 0.5 * z_lo_vals[-1])

            if self.mode == "blend":
                row["score"] = float(np.mean(bl_vals))
                row["frozen_logit"] = float(np.mean(fr_raws))
                row["lora_logit"] = float(np.mean(lo_raws))
                row["frozen_z"] = float(np.mean(z_fr_vals))
                row["lora_z"] = float(np.mean(z_lo_vals))
            elif self.mode == "frozen":
                row["score"] = float(np.mean(fr_raws))
                row["frozen_z"] = float(np.mean(z_fr_vals))
            else:
                row["score"] = float(np.mean(lo_raws))
                row["lora_z"] = float(np.mean(z_lo_vals))
            results.append(row)
        return results


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    recs: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    buf: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    recs.append((cur_id, "".join(buf)))
                cur_id = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
    if cur_id is not None:
        recs.append((cur_id, "".join(buf)))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description="Score protein sequences with ProteinLens (ESM-2 650M v4.4).")
    ap.add_argument("--model-dir", type=str, default=".", help="Directory containing released ProteinLens checkpoints.")
    ap.add_argument("--fasta", type=str, required=True, help="Input FASTA file.")
    ap.add_argument("--mode", type=str, default="blend", choices=("blend", "frozen", "lora"))
    ap.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated CV folds to ensemble.")
    ap.add_argument("--lora-rank", type=int, default=8, choices=(2, 4, 8))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-strip-tags", action="store_true", help="Disable cloning-tag stripping before N-10/C-5 trim.")
    ap.add_argument("--out", type=str, default="-", help="Output TSV path (default stdout).")
    args = ap.parse_args()

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    recs = read_fasta(Path(args.fasta))
    det = ProteinLensESM2(
        model_dir=args.model_dir,
        mode=args.mode,
        folds=folds,
        lora_rank=args.lora_rank,
        device=args.device,
    )
    rows = det.score_sequences(recs, batch_size=args.batch_size, strip_tags=not args.no_strip_tags)
    cols = list(rows[0].keys()) if rows else ["seq_id", "score"]
    lines = ["\t".join(cols)]
    for r in rows:
        lines.append("\t".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    text = "\n".join(lines) + "\n"
    if args.out == "-":
        print(text, end="")
    else:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
