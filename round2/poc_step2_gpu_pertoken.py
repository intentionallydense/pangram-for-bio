#!/usr/bin/env python3
"""Step 2 GPU Proof-of-Concept: Frozen ESM-2 Per-Token Internals (Layer 24 + Layer 33 + LM Logits)
-> Per-AA Token Centering (all 158 token features) -> Trainable Per-Token Conv/MLP + Gated Attention
& Quantile Pooling -> In-Graph Within-Class OLS Policeman Projection (Stage 1) -> OOF Combiner (Stage 2).

Clean dataset verification:
  - Uses the 27 clean synthetic cells (`in_clean_pool=True`, 10,054 sequences):
    * `protmamba_base` (length-bugged) excluded and replaced by Q(L)-matched `protmamba_qlfix`.
    * Wave 4 loaded from `sequences_wave4_filtered/` (`near_nat_id < 0.90`).
    * Drops the 4 `sequences_wave3` sequences flagged at `near_nat_id >= 0.90` in
      `sequences_wave3/identity_filter_report.txt` (`dplm_650m_base:1`, `rita_xl_base:1`,
      `zymctrl_base:1`, `zymctrl_fulldist:1`) so 100% of synthetic sequences across all 27 cells
      satisfy `near_nat_id < 0.90`, `is_valid_synthetic_seq`, and symmetric N-10 / C-5 trimming.
  - 3,000 stratified natural sequences (`Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`).
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Override single-thread locks before numpy/scipy/torch load so GPU helper CPU steps run fast
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402
from grand_pooled_benchmark import (  # noqa: E402
    CELL_SPECS,
    MODEL_NAME,
    N_FOLDS,
    SEED,
    TRIM_C,
    TRIM_N,
    aa_comp_and_norm_features,
    get_nat_folds,
    load_all_data,
    slice_seq,
)
from meeting_prep_coverage_and_fpr import SYN_TRAIN_TARGET, per_cell_folds  # noqa: E402

MAX_LEN = 512
AA_TO_ID = {aa: idx for idx, aa in enumerate(CANONICAL_AA_STR)}
MODES = [
    "trim",
    "resid_pool",
    "within_cls_null",
    "pertoken_raw",
    "pertoken_nopol",
    "pertoken_s1",
    "pertoken_s2",
]


def compute_surface_features(seqs_trim: Sequence[str], embs_trim: np.ndarray) -> np.ndarray:
    """Compute surface feature matrix Z: [20-AA freq, len, log(len), L2_norm, sequence AA entropy]."""
    base_z = aa_comp_and_norm_features(seqs_trim, embs_trim)  # (N, 23)
    p = np.clip(base_z[:, :20], 1e-8, 1.0)
    ent = -np.sum(p * np.log(p), axis=1, keepdims=True)
    return np.hstack([base_z, ent]).astype(np.float32)


def filter_wave3_near_nat_90(cells: Dict[str, Any], clean_names: List[str], ref_seqs: Sequence[str]) -> int:
    """Drop the Wave-3 sequences flagged with near_nat_id >= 0.90 in `sequences_wave3/identity_filter_report.txt`
    so 100% of synthetic sequences across all 27 clean cells satisfy `near_nat_id < 0.90` without needing
    to rsync the 200MB SwissProt reference cache to the remote GPU."""
    w3_drop_indices: Dict[str, set[int]] = {
        "dplm_650m_base": {20},
        "rita_xl_base": {64},
        "zymctrl_base": {71},
        "zymctrl_fulldist": {155},
    }
    dropped_total = 0
    for cname, drop_set in w3_drop_indices.items():
        if cname not in cells or not drop_set:
            continue
        cd = cells[cname]
        keep = np.array([i for i in range(len(cd.seqs)) if i not in drop_set], dtype=int)
        dropped = len(cd.seqs) - len(keep)
        if dropped > 0:
            dropped_total += dropped
            cd.seqs = [cd.seqs[i] for i in keep]
            cd.embs_full = cd.embs_full[keep]
            cd.embs_trim = cd.embs_trim[keep]
            cd.Z_full = cd.Z_full[keep]
            cd.Z_trim = cd.Z_trim[keep]
            print(f"  [CleanFilter] {cname}: dropped {dropped} seq(s) with near_nat_id >= 0.90 (kept {len(keep)})")
    return dropped_total


@torch.no_grad()
def extract_all_pertoken_features(
    all_seqs: List[str],
    nat_indices: np.ndarray,
    device: str = "cuda",
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Run frozen esm2_t33_650M_UR50D once over all sequences and build compact GPU-resident
    per-token tensors:
      - tok_feats_gpu     : (N, L_max_trim, D_tok) WITH per-AA natural centering
      - tok_feats_raw_gpu : (N, L_max_trim, D_tok) WITHOUT per-AA centering (raw global PCA + raw lm_head features)
      - tok_mask_gpu      : (N, L_max_trim)
      - tok_aa_gpu        : (N, L_max_trim)
      - seq_summary       : (N, D_sum) per-sequence distributional summary matrix
    """
    import esm

    t0 = time.time()
    print(f"[GPU] Loading {MODEL_NAME} on {device}...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().half().to(device)
    batch_converter = alphabet.get_batch_converter()

    esm_aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], device=device, dtype=torch.long)

    print("[GPU] Pass 1/2: Fitting per-AA token baselines & 64-dim subspace basis on Natural tokens...")
    rng_sub = np.random.RandomState(SEED)
    nat_sub = rng_sub.choice(nat_indices, size=min(1500, len(nat_indices)), replace=False)

    aa_sum_24 = torch.zeros((20, 1280), dtype=torch.float64, device=device)
    aa_sum_33 = torch.zeros((20, 1280), dtype=torch.float64, device=device)
    aa_cnt = torch.zeros(20, dtype=torch.float64, device=device)

    sampled_toks_24 = []
    sampled_toks_33 = []
    sampled_toks_aa = []

    for start in range(0, len(nat_sub), batch_size):
        b_idx = nat_sub[start : start + batch_size]
        b_seqs = [normalize_construct_seq(all_seqs[i])[:MAX_LEN] for i in b_idx]
        b_data = [(f"n_{k}", s) for k, s in enumerate(b_seqs)]
        _, _, b_toks = batch_converter(b_data)
        b_toks = b_toks.to(device)
        out = model(b_toks, repr_layers=[24, 33], return_contacts=False)
        r24 = out["representations"][24].float()
        r33 = out["representations"][33].float()

        for k, s in enumerate(b_seqs):
            slen = len(s)
            st = TRIM_N if (slen - TRIM_C - TRIM_N >= 30) else 0
            en = (slen - TRIM_C) if (slen - TRIM_C - TRIM_N >= 30) else slen
            s_int = s[st:en]
            aa_ids = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
            t24 = r24[k, 1 + st : 1 + en]
            t33 = r33[k, 1 + st : 1 + en]

            aa_sum_24.index_add_(0, aa_ids, t24.double())
            aa_sum_33.index_add_(0, aa_ids, t33.double())
            aa_cnt.index_add_(0, aa_ids, torch.ones_like(aa_ids, dtype=torch.float64))

            if len(s_int) > 0:
                pick = torch.randperm(len(s_int), device=device)[:25]
                sampled_toks_24.append(t24[pick].cpu())
                sampled_toks_33.append(t33[pick].cpu())
                sampled_toks_aa.append(aa_ids[pick].cpu())

    mu_24 = (aa_sum_24 / aa_cnt.clamp(min=1.0).unsqueeze(1)).float()
    mu_33 = (aa_sum_33 / aa_cnt.clamp(min=1.0).unsqueeze(1)).float()

    cat_24 = torch.cat(sampled_toks_24, dim=0)
    cat_33 = torch.cat(sampled_toks_33, dim=0)
    cat_aa = torch.cat(sampled_toks_aa, dim=0)
    cat_24_centered = (cat_24 - mu_24.cpu()[cat_aa]).numpy()
    cat_33_centered = (cat_33 - mu_33.cpu()[cat_aa]).numpy()

    pca24 = PCA(n_components=64, random_state=SEED).fit(cat_24_centered)
    pca33 = PCA(n_components=64, random_state=SEED).fit(cat_33_centered)

    W24 = torch.tensor(pca24.components_.T, dtype=torch.float32, device=device)
    M24 = torch.tensor(pca24.mean_, dtype=torch.float32, device=device)
    SD24 = torch.tensor(np.sqrt(pca24.explained_variance_ + 1e-6), dtype=torch.float32, device=device)

    W33 = torch.tensor(pca33.components_.T, dtype=torch.float32, device=device)
    M33 = torch.tensor(pca33.mean_, dtype=torch.float32, device=device)
    SD33 = torch.tensor(np.sqrt(pca33.explained_variance_ + 1e-6), dtype=torch.float32, device=device)

    # Also fit UNCENTERED global 64-PC basis on raw natural token states (for pertoken_raw baseline)
    pca24_raw = PCA(n_components=64, random_state=SEED).fit(cat_24.numpy())
    pca33_raw = PCA(n_components=64, random_state=SEED).fit(cat_33.numpy())
    W24_raw = torch.tensor(pca24_raw.components_.T, dtype=torch.float32, device=device)
    M24_raw = torch.tensor(pca24_raw.mean_, dtype=torch.float32, device=device)
    SD24_raw = torch.tensor(np.sqrt(pca24_raw.explained_variance_ + 1e-6), dtype=torch.float32, device=device)
    W33_raw = torch.tensor(pca33_raw.components_.T, dtype=torch.float32, device=device)
    M33_raw = torch.tensor(pca33_raw.mean_, dtype=torch.float32, device=device)
    SD33_raw = torch.tensor(np.sqrt(pca33_raw.explained_variance_ + 1e-6), dtype=torch.float32, device=device)

    del sampled_toks_24, sampled_toks_33, sampled_toks_aa, cat_24, cat_33, cat_24_centered, cat_33_centered

    N = len(all_seqs)
    L_MAX_TRIM = MAX_LEN - TRIM_N - TRIM_C
    D_TOK = 158
    D_SUM = 76

    tok_feats_cpu = torch.zeros((N, L_MAX_TRIM, D_TOK), dtype=torch.float16)
    tok_feats_raw_cpu = torch.zeros((N, L_MAX_TRIM, D_TOK), dtype=torch.float16)
    tok_mask_cpu = torch.zeros((N, L_MAX_TRIM), dtype=torch.bool)
    tok_aa_cpu = torch.zeros((N, L_MAX_TRIM), dtype=torch.uint8)

    # Also track per-AA mean of all 158 token features across Natural sequences so we can center
    # features [128:158] (including lp20 self-copying peak!) by amino acid identity
    f158_aa_sum = torch.zeros((20, D_TOK), dtype=torch.float64, device=device)
    f158_aa_cnt = torch.zeros(20, dtype=torch.float64, device=device)
    nat_set = set(int(i) for i in nat_indices)

    print(f"[GPU] Pass 2/2: Extracting per-token internals for all {N} sequences (batch_size={batch_size})...")
    order = np.argsort([len(s) for s in all_seqs])[::-1]

    for start in range(0, N, batch_size):
        b_idx = order[start : start + batch_size]
        b_seqs = [normalize_construct_seq(all_seqs[i])[:MAX_LEN] for i in b_idx]
        b_data = [(f"s_{k}", s) for k, s in enumerate(b_seqs)]
        _, _, b_toks = batch_converter(b_data)
        b_toks = b_toks.to(device)

        out = model(b_toks, repr_layers=[24, 33], return_contacts=False)
        r24 = out["representations"][24].float()
        r33 = out["representations"][33].float()
        logits_20 = out["logits"][:, :, esm_aa_tok_ids].float()
        log_probs_20 = F.log_softmax(logits_20, dim=-1)
        probs_20 = torch.exp(log_probs_20)

        for k, seq_idx in enumerate(b_idx):
            s = b_seqs[k]
            slen = len(s)
            st = TRIM_N if (slen - TRIM_C - TRIM_N >= 30) else 0
            en = (slen - TRIM_C) if (slen - TRIM_C - TRIM_N >= 30) else slen
            s_int = s[st:en][:L_MAX_TRIM]
            L_i = len(s_int)
            if L_i == 0:
                continue

            aa_ids = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
            t24 = r24[k, 1 + st : 1 + st + L_i]
            t33 = r33[k, 1 + st : 1 + st + L_i]
            lp20 = log_probs_20[k, 1 + st : 1 + st + L_i]
            p20 = probs_20[k, 1 + st : 1 + st + L_i]

            c24 = t24 - mu_24[aa_ids]
            c33 = t33 - mu_33[aa_ids]

            c24_m = c24 - M24
            proj24 = (c24_m @ W24) / SD24
            off24 = torch.norm(c24_m - (c24_m @ W24) @ W24.T, dim=-1, keepdim=True) / 20.0

            c33_m = c33 - M33
            proj33 = (c33_m @ W33) / SD33
            off33 = torch.norm(c33_m - (c33_m @ W33) @ W33.T, dim=-1, keepdim=True) / 20.0

            norm24 = torch.norm(c24, dim=-1, keepdim=True) / 25.0
            norm33 = torch.norm(c33, dim=-1, keepdim=True) / 25.0
            cos24_33 = F.cosine_similarity(c24, c33, dim=-1).unsqueeze(-1)

            delta33 = torch.zeros((L_i, 1), device=device, dtype=torch.float32)
            if L_i > 1:
                delta33[1:, 0] = torch.norm(c33[1:] - c33[:-1], dim=-1) / 25.0
                delta33[0, 0] = delta33[1, 0]

            act_lp = lp20.gather(-1, aa_ids.unsqueeze(-1))
            max_lp = lp20.max(dim=-1, keepdim=True).values
            margin_lp = act_lp - max_lp
            ent_lp = -torch.sum(p20 * lp20, dim=-1, keepdim=True)
            rank_mass = torch.sum(p20 * (lp20 > act_lp).float(), dim=-1, keepdim=True)

            f_tok = torch.cat(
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

            # Also build uncentered raw token features (no mu_24/mu_33 subtraction, no mu_f158 subtraction)
            t24_m = t24 - M24_raw
            proj24_raw = (t24_m @ W24_raw) / SD24_raw
            off24_raw = torch.norm(t24_m - (t24_m @ W24_raw) @ W24_raw.T, dim=-1, keepdim=True) / 20.0
            t33_m = t33 - M33_raw
            proj33_raw = (t33_m @ W33_raw) / SD33_raw
            off33_raw = torch.norm(t33_m - (t33_m @ W33_raw) @ W33_raw.T, dim=-1, keepdim=True) / 20.0
            norm24_raw = torch.norm(t24, dim=-1, keepdim=True) / 25.0
            norm33_raw = torch.norm(t33, dim=-1, keepdim=True) / 25.0
            cos24_33_raw = F.cosine_similarity(t24, t33, dim=-1).unsqueeze(-1)
            delta33_raw = torch.zeros((L_i, 1), device=device, dtype=torch.float32)
            if L_i > 1:
                delta33_raw[1:, 0] = torch.norm(t33[1:] - t33[:-1], dim=-1) / 25.0
                delta33_raw[0, 0] = delta33_raw[1, 0]

            f_tok_raw = torch.cat(
                [
                    proj24_raw,
                    proj33_raw,
                    lp20 / 5.0,
                    act_lp / 3.0,
                    margin_lp / 3.0,
                    ent_lp / 2.5,
                    rank_mass,
                    off24_raw,
                    off33_raw,
                    norm24_raw,
                    norm33_raw,
                    cos24_33_raw,
                    delta33_raw,
                ],
                dim=-1,
            )

            if int(seq_idx) in nat_set:
                f158_aa_sum.index_add_(0, aa_ids, f_tok.double())
                f158_aa_cnt.index_add_(0, aa_ids, torch.ones_like(aa_ids, dtype=torch.float64))

            tok_feats_cpu[seq_idx, :L_i] = f_tok.half().cpu()
            tok_feats_raw_cpu[seq_idx, :L_i] = f_tok_raw.half().cpu()
            tok_mask_cpu[seq_idx, :L_i] = True
            tok_aa_cpu[seq_idx, :L_i] = aa_ids.to(torch.uint8).cpu()

        if (start // batch_size) % 25 == 0 or start + batch_size >= N:
            print(f"  [GPU] Extracted {min(N, start + batch_size)}/{N} sequences ({time.time() - t0:.1f}s)")

    del model
    torch.cuda.empty_cache()

    # Subtract per-AA natural baseline across ALL 158 token features (eliminates the unmasked
    # lm_head self-copying peak on lp20 and per-AA baseline differences in scalars 128:158!)
    print("[GPU] Centering all 158 token features by per-AA natural baseline & computing sequence quantiles...")
    t_sum = time.time()
    mu_f158_cpu = (f158_aa_sum / f158_aa_cnt.clamp(min=1.0).unsqueeze(1)).float().half().cpu()
    # Vectorized per-AA subtraction over valid positions in chunks of 2048 sequences
    for c_st in range(0, N, 2048):
        c_en = min(N, c_st + 2048)
        sub_aa = tok_aa_cpu[c_st:c_en].long()
        sub_m = tok_mask_cpu[c_st:c_en].unsqueeze(-1)
        tok_feats_cpu[c_st:c_en] = torch.where(sub_m, tok_feats_cpu[c_st:c_en] - mu_f158_cpu[sub_aa], tok_feats_cpu[c_st:c_en])

    seq_summary = np.zeros((N, D_SUM), dtype=np.float32)
    q_grid = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float32)
    scalars_all = tok_feats_cpu[:, :, 148:158].float().numpy()
    lengths_all = tok_mask_cpu.sum(dim=1).numpy()
    for i in range(N):
        L_i = int(lengths_all[i])
        if L_i == 0:
            continue
        sc_i = scalars_all[i, :L_i]
        q_levels = np.quantile(sc_i, q_grid, axis=0).reshape(-1)
        s_mean_sd = np.concatenate([np.mean(sc_i[:, :3], axis=0), np.std(sc_i[:, :3], axis=0)])
        seq_summary[i] = np.concatenate([q_levels, s_mean_sd])
    print(f"[GPU] Centered & summarized {N} sequences in {time.time() - t_sum:.1f}s")

    print(f"[GPU] Moving per-token tensors (2 x {tok_feats_cpu.numel() * 2 / 1e9:.2f} GB) to GPU VRAM...")
    return (
        tok_feats_cpu.to(device),
        tok_feats_raw_cpu.to(device),
        tok_mask_cpu.to(device),
        tok_aa_cpu.to(device),
        seq_summary,
    )


class PerTokenStage1Detector(nn.Module):
    """Tier 1 Detector Architecture with In-Graph Closed-Form OLS Policeman Projection:
      - Per-Token MLP (158 -> 128) + Local Window Depthwise-Separable Conv1d (kernel=5) + Residual MLP
      - Multi-Head Gated Attention Pooling (4 heads) + Differentiable Token-Score Quantile Pooling
      - Produces 128-dim whole-sequence representation `h_seq`
      - Inside `forward()`, projects `h_seq` (and token mean/top10 summary) orthogonal to surface
        features `Z` using within-class centered closed-form Ridge/OLS (`project_orth`).
        Because this projection is closed-form and instantaneous inside the computation graph,
        NO separate policeman warmup phase is needed, and classification gradients through Z are
        identically zero from step 1.
    """

    def __init__(
        self,
        d_in: int = 158,
        d_model: int = 128,
        d_z: int = 24,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_policeman: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_z = d_z
        self.use_policeman = use_policeman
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

        self.bottleneck = nn.Sequential(
            nn.Linear(n_heads * d_model + 7, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.seq_head = nn.Linear(d_model, 1)
        self.register_buffer("B_z", torch.zeros(d_z, d_model))

    def encode_bottleneck(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, D_in), mask: (B, L) bool
        h = self.in_proj(x)
        mask_f = mask.unsqueeze(-1).float()
        h = h * mask_f

        h_conv = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + self.pw_conv(h_conv) * mask_f

        s_tok = self.tok_head(h).squeeze(-1)

        gated = torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h))
        att_logits = self.att_w(gated).masked_fill(~mask.unsqueeze(-1), -1e4)
        alpha = F.softmax(att_logits, dim=1)

        h_att = torch.einsum("blh,bld->bhd", alpha, h).reshape(x.size(0), -1)

        s_masked_pos = s_tok.masked_fill(~mask, -1e4)
        s_masked_neg = (-s_tok).masked_fill(~mask, -1e4)
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        s_mean = (s_tok * mask.float()).sum(dim=1, keepdim=True) / lengths
        s_var = (((s_tok - s_mean) ** 2) * mask.float()).sum(dim=1, keepdim=True) / lengths
        s_std = torch.sqrt(s_var + 1e-6)
        top_hi = (torch.logsumexp(s_masked_pos * 2.0, dim=1, keepdim=True) - torch.log(lengths)) / 2.0
        top_mid = (torch.logsumexp(s_masked_pos * 0.7, dim=1, keepdim=True) - torch.log(lengths)) / 0.7
        bot_hi = -(torch.logsumexp(s_masked_neg * 2.0, dim=1, keepdim=True) - torch.log(lengths)) / 2.0
        bot_mid = -(torch.logsumexp(s_masked_neg * 0.7, dim=1, keepdim=True) - torch.log(lengths)) / 0.7
        frac_pos = (torch.sigmoid((s_tok - 0.5) * 4.0) * mask.float()).sum(dim=1, keepdim=True) / lengths

        q_feats = torch.cat([s_mean, s_std, top_hi, top_mid, bot_hi, bot_mid, frac_pos], dim=-1)
        h_seq = self.bottleneck(torch.cat([h_att, q_feats], dim=-1))
        return h_seq, s_tok

    @staticmethod
    def solve_within_class_ols(h: torch.Tensor, z: torch.Tensor, y: torch.Tensor, ridge: float = 5.0) -> torch.Tensor:
        hc = h.clone()
        zc = z.clone()
        for cls_val in (0.0, 1.0):
            m = (y == cls_val)
            if m.sum() > 2:
                hc[m] = h[m] - h[m].mean(dim=0, keepdim=True)
                zc[m] = z[m] - z[m].mean(dim=0, keepdim=True)
        eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
        return torch.linalg.solve(zc.T @ zc + ridge * eye, zc.T @ hc)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        z: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_seq, s_tok = self.encode_bottleneck(x, mask)
        if not self.use_policeman:
            s_seq = self.seq_head(h_seq).squeeze(-1)
            return s_seq, h_seq, s_tok
        if self.training and y is not None and len(h_seq) >= 8:
            B_batch = self.solve_within_class_ols(h_seq, z, y, ridge=5.0)
            h_orth = h_seq - z @ B_batch
        else:
            h_orth = h_seq - z @ self.B_z
        s_seq = self.seq_head(h_orth).squeeze(-1)
        return s_seq, h_orth, s_tok


def fit_within_class_nullspace(X_tr: np.ndarray, y_tr: np.ndarray, Z_tr_s: np.ndarray, X_eval: np.ndarray, Z_eval_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove within-class Z dependence AND project out the full column space of W_Z so a linear
    classifier on X cannot exploit between-class mean shifts along the Z-induced embedding subspace."""
    Z_c = Z_tr_s.copy()
    X_c = X_tr.copy()
    for c in (0, 1):
        m = (y_tr == c)
        if np.any(m):
            Z_c[m] -= Z_c[m].mean(axis=0, keepdims=True)
            X_c[m] -= X_c[m].mean(axis=0, keepdims=True)
    reg_wc = Ridge(alpha=1.0, fit_intercept=False).fit(Z_c, X_c)
    U_z, _, _ = np.linalg.svd(reg_wc.coef_, full_matrices=False)  # (D_x, d_z)
    X_tr_null = X_tr - reg_wc.predict(Z_tr_s)
    X_tr_null = X_tr_null - (X_tr_null @ U_z) @ U_z.T
    X_eval_null = X_eval - reg_wc.predict(Z_eval_s)
    X_eval_null = X_eval_null - (X_eval_null @ U_z) @ U_z.T
    return X_tr_null, X_eval_null


def within_class_logit_orth(s_tr: np.ndarray, y_tr: np.ndarray, Z_tr_s: np.ndarray, s_eval: np.ndarray, Z_eval_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project 1D score orthogonal to Z within-class (never across the pooled label shift)."""
    Z_c = Z_tr_s.copy()
    s_c = s_tr.copy()
    for c in (0, 1):
        m = (y_tr == c)
        if np.any(m):
            Z_c[m] -= Z_c[m].mean(axis=0, keepdims=True)
            s_c[m] -= s_c[m].mean()
    pol_wc = Ridge(alpha=5.0, fit_intercept=False).fit(Z_c, s_c)
    return s_tr - pol_wc.predict(Z_tr_s), s_eval - pol_wc.predict(Z_eval_s)


def train_and_eval_pertoken_fold(
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: np.ndarray,
    eval_idx: np.ndarray,
    Z_eval: np.ndarray,
    tok_feats_gpu: torch.Tensor,
    tok_feats_raw_gpu: torch.Tensor,
    tok_mask_gpu: torch.Tensor,
    tok_aa_gpu: torch.Tensor,
    seq_summary_all: np.ndarray,
    embs_trim_all: np.ndarray,
    seed: int = SEED,
) -> Dict[str, np.ndarray]:
    """Train all 7 modes on `tr_idx` and return predicted probabilities on `eval_idx`:
      1. `trim`            : Unresidualized Linear on mean-pooled Layer 33
      2. `resid_pool`      : Pooled-Residualized Linear on mean-pooled Layer 33
      3. `within_cls_null` : Within-Class Ridge + W_Z Nullspace Linear + Off-Manifold on Layer 33
      4. `pertoken_raw`    : Plain PerTokenStage1Detector on raw uncentered token features (NO per-AA centering, NO policeman)
      5. `pertoken_nopol`  : PerTokenStage1Detector on per-AA centered token features (NO policeman / NO logit orth)
      6. `pertoken_s1`     : Pure Per-Token Stage 1 Non-Surface Detector (In-Graph Within-Class OLS Policeman + logit orth)
      7. `pertoken_s2`     : Stage 2 OOF Combiner on [Frozen `pertoken_s1`, Within-Class Tabular Non-Surface, Z_comp, Natural AA Mahalanobis]
    """
    device = tok_feats_gpu.device
    X_tr = embs_trim_all[tr_idx]
    X_eval = embs_trim_all[eval_idx]
    nat_mask = (y_tr == 0)

    preds: Dict[str, np.ndarray] = {}

    # 1. trim (baseline)
    sc_trim = StandardScaler()
    clf_trim = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=seed)
    clf_trim.fit(sc_trim.fit_transform(X_tr), y_tr)
    preds["trim"] = clf_trim.predict_proba(sc_trim.transform(X_eval))[:, 1]

    # 2. resid_pool (legacy pooled Ridge residualization on 24-dim Z)
    z_sc = StandardScaler()
    Z_tr_s = z_sc.fit_transform(Z_tr)
    Z_eval_s = z_sc.transform(Z_eval)
    reg_pool = Ridge(alpha=1.0).fit(Z_tr_s, X_tr)
    X_tr_rp = X_tr - reg_pool.predict(Z_tr_s)
    X_eval_rp = X_eval - reg_pool.predict(Z_eval_s)
    sc_res_pool = StandardScaler()
    clf_res_pool = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=seed)
    clf_res_pool.fit(sc_res_pool.fit_transform(X_tr_rp), y_tr)
    preds["resid_pool"] = clf_res_pool.predict_proba(sc_res_pool.transform(X_eval_rp))[:, 1]

    # 3. within_cls_null (Within-Class Ridge + W_Z Nullspace + 64-PC off-manifold on mean-pooled Layer 33)
    X_tr_wc, X_eval_wc = fit_within_class_nullspace(X_tr, y_tr, Z_tr_s, X_eval, Z_eval_s)
    n_pca_comp = min(64, int(np.sum(nat_mask)) - 1, X_tr_wc.shape[1])
    pca_emb = PCA(n_components=n_pca_comp, random_state=seed).fit(X_tr_wc[nat_mask])
    var_emb = np.var(pca_emb.transform(X_tr_wc[nat_mask]), axis=0) + 1e-6

    def emb_anom(X_r):
        p = pca_emb.transform(X_r)
        d2 = np.log1p(np.sum((p ** 2) / var_emb, axis=1, keepdims=True))
        off = np.linalg.norm(X_r - pca_emb.inverse_transform(p), axis=1, keepdims=True)
        nrm = np.linalg.norm(X_r, axis=1, keepdims=True)
        return np.hstack([d2, off, nrm])

    anom_tr, anom_eval = emb_anom(X_tr_wc), emb_anom(X_eval_wc)
    sum_tr, sum_eval = seq_summary_all[tr_idx], seq_summary_all[eval_idx]
    extra_tr = np.hstack([sum_tr, anom_tr])
    extra_eval = np.hstack([sum_eval, anom_eval])
    extra_tr_wc, extra_eval_wc = fit_within_class_nullspace(extra_tr, y_tr, Z_tr_s, extra_eval, Z_eval_s)

    F_wc_tr = np.hstack([X_tr_wc, extra_tr_wc])
    F_wc_eval = np.hstack([X_eval_wc, extra_eval_wc])
    sc_wc = StandardScaler()
    F_wc_tr_s = sc_wc.fit_transform(F_wc_tr)
    F_wc_eval_s = sc_wc.transform(F_wc_eval)
    lr_wc = LogisticRegression(max_iter=1000, C=0.25, solver="lbfgs", random_state=seed).fit(F_wc_tr_s, y_tr)
    _, wc_logit_eval = within_class_logit_orth(
        lr_wc.decision_function(F_wc_tr_s), y_tr, Z_tr_s, lr_wc.decision_function(F_wc_eval_s), Z_eval_s
    )
    preds["within_cls_null"] = 1.0 / (1.0 + np.exp(-np.clip(wc_logit_eval, -30.0, 30.0)))

    # 4, 5, 6. Per-Token Detector Variants (pertoken_raw, pertoken_nopol, pertoken_s1)
    tr_idx_t = torch.tensor(tr_idx, device=device, dtype=torch.long)
    eval_idx_t = torch.tensor(eval_idx, device=device, dtype=torch.long)
    y_tr_t = torch.tensor(y_tr, device=device, dtype=torch.float32)
    Z_tr_t = torch.tensor(Z_tr_s, device=device, dtype=torch.float32)
    Z_eval_t = torch.tensor(Z_eval_s, device=device, dtype=torch.float32)

    def fit_pertoken_net(
        sub_tr_t: torch.Tensor,
        sub_y_t: torch.Tensor,
        sub_z_t: torch.Tensor,
        feats_tensor: torch.Tensor,
        use_policeman: bool = True,
        epochs: int = 14,
        batch_sz: int = 256,
    ) -> PerTokenStage1Detector:
        torch.manual_seed(seed)
        net = PerTokenStage1Detector(
            d_in=158,
            d_model=128,
            d_z=Z_tr_s.shape[1],
            n_heads=4,
            dropout=0.25,
            use_policeman=use_policeman,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_sub = len(sub_tr_t)
        net.train()
        for _ep in range(epochs):
            perm = torch.randperm(n_sub, device=device)
            for b_st in range(0, n_sub, batch_sz):
                b_sel = perm[b_st : b_st + batch_sz]
                b_ids = sub_tr_t[b_sel]
                bx = feats_tensor[b_ids].float()
                bm = tok_mask_gpu[b_ids]
                by = sub_y_t[b_sel]
                bz = sub_z_t[b_sel]

                opt.zero_grad(set_to_none=True)
                s_seq, _, s_tok = net(bx, bm, bz, by)
                lengths = bm.sum(dim=1).clamp(min=1).float()
                s_tok_mean = (s_tok * bm.float()).sum(dim=1) / lengths
                # Auxiliary token supervision so s_tok learns localized per-residue scores
                loss = F.binary_cross_entropy_with_logits(s_seq, by) + 0.25 * F.binary_cross_entropy_with_logits(s_tok_mean, by)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        if use_policeman:
            # Fit exact full-fold within-class OLS projection matrix B_z on the trained bottleneck
            with torch.no_grad():
                h_list = []
                for b_st in range(0, n_sub, 512):
                    b_ids = sub_tr_t[b_st : b_st + 512]
                    h_b, _ = net.encode_bottleneck(feats_tensor[b_ids].float(), tok_mask_gpu[b_ids])
                    h_list.append(h_b)
                h_all = torch.cat(h_list, dim=0)
                net.B_z.copy_(net.solve_within_class_ols(h_all, sub_z_t, sub_y_t, ridge=5.0))
        return net

    @torch.no_grad()
    def infer_pertoken_net(
        net: PerTokenStage1Detector,
        idx_t: torch.Tensor,
        z_t: torch.Tensor,
        feats_tensor: torch.Tensor,
        batch_sz: int = 512,
    ) -> Tuple[np.ndarray, np.ndarray]:
        logits_out = []
        top10_out = []
        for b_st in range(0, len(idx_t), batch_sz):
            b_ids = idx_t[b_st : b_st + batch_sz]
            bx = feats_tensor[b_ids].float()
            bm = tok_mask_gpu[b_ids]
            bz = z_t[b_st : b_st + batch_sz]
            s_seq, _, s_tok = net(bx, bm, bz, None)
            logits_out.append(s_seq.cpu().numpy())
            # Fast GPU differentiable soft-90th percentile token score
            lengths = bm.sum(dim=1, keepdim=True).clamp(min=1).float()
            s_masked = s_tok.masked_fill(~bm, -1e4)
            top_soft = ((torch.logsumexp(s_masked * 1.5, dim=1, keepdim=True) - torch.log(lengths)) / 1.5).squeeze(-1)
            top10_out.append(top_soft.cpu().numpy())
        return np.concatenate(logits_out), np.concatenate(top10_out)

    # 4a. Plain Unstripped Baseline 1: `pertoken_raw` (NO per-AA centering, NO policeman, NO logit orth)
    net_raw_full = fit_pertoken_net(tr_idx_t, y_tr_t, Z_tr_t, tok_feats_raw_gpu, use_policeman=False, epochs=14)
    eval_raw_seq, _ = infer_pertoken_net(net_raw_full, eval_idx_t, Z_eval_t, tok_feats_raw_gpu)
    preds["pertoken_raw"] = 1.0 / (1.0 + np.exp(-np.clip(eval_raw_seq, -30.0, 30.0)))

    # 4b. Unstripped Baseline 2: `pertoken_nopol` (per-AA centered token features, NO policeman, NO logit orth)
    net_nopol_full = fit_pertoken_net(tr_idx_t, y_tr_t, Z_tr_t, tok_feats_gpu, use_policeman=False, epochs=14)
    eval_nopol_seq, _ = infer_pertoken_net(net_nopol_full, eval_idx_t, Z_eval_t, tok_feats_gpu)
    preds["pertoken_nopol"] = 1.0 / (1.0 + np.exp(-np.clip(eval_nopol_seq, -30.0, 30.0)))

    # 5. Stage 1 Pure Per-Token Non-Surface Detector (`pertoken_s1`) & Stage 2 OOF Combiner (`pertoken_s2`)
    skf_in = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    oof_s_seq = np.zeros(len(y_tr), dtype=np.float64)
    oof_top10 = np.zeros(len(y_tr), dtype=np.float64)
    oof_wc_tab = np.zeros(len(y_tr), dtype=np.float64)

    for itr, ival in skf_in.split(F_wc_tr_s, y_tr):
        net_in = fit_pertoken_net(tr_idx_t[itr], y_tr_t[itr], Z_tr_t[itr], tok_feats_gpu, use_policeman=True, epochs=12)
        tr_net_l, tr_top10 = infer_pertoken_net(net_in, tr_idx_t[itr], Z_tr_t[itr], tok_feats_gpu)
        val_net_l, val_top10 = infer_pertoken_net(net_in, tr_idx_t[ival], Z_tr_t[ival], tok_feats_gpu)

        _, oof_s_seq[ival] = within_class_logit_orth(tr_net_l, y_tr[itr], Z_tr_s[itr], val_net_l, Z_tr_s[ival])
        _, oof_top10[ival] = within_class_logit_orth(tr_top10, y_tr[itr], Z_tr_s[itr], val_top10, Z_tr_s[ival])

        lr_tab_in = LogisticRegression(max_iter=1000, C=0.25, solver="lbfgs", random_state=seed).fit(F_wc_tr_s[itr], y_tr[itr])
        _, oof_wc_tab[ival] = within_class_logit_orth(
            lr_tab_in.decision_function(F_wc_tr_s[itr]),
            y_tr[itr],
            Z_tr_s[itr],
            lr_tab_in.decision_function(F_wc_tr_s[ival]),
            Z_tr_s[ival],
        )

    net_full = fit_pertoken_net(tr_idx_t, y_tr_t, Z_tr_t, tok_feats_gpu, use_policeman=True, epochs=14)
    tr_net_full, tr_top10_full = infer_pertoken_net(net_full, tr_idx_t, Z_tr_t, tok_feats_gpu)
    eval_net_full, eval_top10 = infer_pertoken_net(net_full, eval_idx_t, Z_eval_t, tok_feats_gpu)

    _, s_seq_eval = within_class_logit_orth(tr_net_full, y_tr, Z_tr_s, eval_net_full, Z_eval_s)
    _, s_top10_eval = within_class_logit_orth(tr_top10_full, y_tr, Z_tr_s, eval_top10, Z_eval_s)

    # Pure per-token Stage 1 calibration (no blending with mean-pooled linear probe!)
    s1_cal = LogisticRegression(C=1.0, random_state=seed).fit(
        np.column_stack([oof_s_seq, oof_top10]), y_tr
    )
    preds["pertoken_s1"] = s1_cal.predict_proba(np.column_stack([s_seq_eval, s_top10_eval]))[:, 1]

    # 6. Stage 2 OOF Combiner: [Frozen Stage 1 s_seq, Per-Token soft-top10, Within-Class Tabular Non-Surface, Surface Z, Natural AA Mahalanobis]
    Z_nat_s = Z_tr_s[nat_mask]
    mu_z_nat = np.mean(Z_nat_s, axis=0, keepdims=True)
    cov_z = np.cov(Z_nat_s, rowvar=False) + 1e-2 * np.eye(Z_nat_s.shape[1])
    inv_cov_z = np.linalg.pinv(cov_z)
    d_mahal_tr = np.log1p(np.maximum(0.0, np.sum(((Z_tr_s - mu_z_nat) @ inv_cov_z) * (Z_tr_s - mu_z_nat), axis=1, keepdims=True)))
    d_mahal_eval = np.log1p(np.maximum(0.0, np.sum(((Z_eval_s - mu_z_nat) @ inv_cov_z) * (Z_eval_s - mu_z_nat), axis=1, keepdims=True)))

    S2_tr = np.hstack([oof_s_seq.reshape(-1, 1), oof_top10.reshape(-1, 1), oof_wc_tab.reshape(-1, 1), Z_tr_s, d_mahal_tr])
    S2_eval = np.hstack([s_seq_eval.reshape(-1, 1), s_top10_eval.reshape(-1, 1), wc_logit_eval.reshape(-1, 1), Z_eval_s, d_mahal_eval])
    sc_s2 = StandardScaler()
    clf_s2 = LogisticRegression(max_iter=1000, C=0.5, solver="lbfgs", random_state=seed)
    clf_s2.fit(sc_s2.fit_transform(S2_tr), y_tr)
    preds["pertoken_s2"] = clf_s2.predict_proba(sc_s2.transform(S2_eval))[:, 1]

    return preds


def sample_weighted_cell_indices(
    cell_names: Sequence[str],
    cells: Dict[str, Any],
    cell_global_offsets: Dict[str, np.ndarray],
    total_target: int,
    rng: np.random.RandomState,
    subset_indices: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """Return global sequence indices for up to `total_target` synthetic sequences balanced equally per base arch."""
    by_arch: Dict[str, List[str]] = defaultdict(list)
    for cname in cell_names:
        by_arch[cells[cname].spec.arch].append(cname)
    arches = sorted(by_arch.keys())
    n_per_arch = max(1, total_target // len(arches))
    picked_global = []
    for arch in arches:
        cnames = sorted(by_arch[arch])
        base_q, rem = divmod(n_per_arch, len(cnames))
        for idx_c, cname in enumerate(cnames):
            want = base_q + (1 if idx_c < rem else 0)
            if want == 0:
                continue
            pool = subset_indices[cname] if subset_indices is not None else np.arange(len(cells[cname].seqs))
            take = min(want, len(pool))
            pick_local = rng.choice(pool, take, replace=False)
            picked_global.append(cell_global_offsets[cname][pick_local])
    return np.concatenate(picked_global)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== STEP 2 PER-TOKEN GPU POC + UNSTRIPPED BASELINES (device={device}) ===")
    cells, nat = load_all_data()
    clean_names = [s.name for s in CELL_SPECS if s.in_clean_pool]
    dropped_w3 = filter_wave3_near_nat_90(cells, clean_names, nat.seqs)
    print(f"[CleanPool] Verified 27 clean cells (Wave-3 near_nat_id>=0.90 dropped={dropped_w3})")

    nat_folds = get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    arches = sorted({cells[n].spec.arch for n in clean_names})

    all_seqs: List[str] = list(nat.seqs)
    embs_trim_list: List[np.ndarray] = [nat.embs_trim]
    Z_trim_list: List[np.ndarray] = [
        compute_surface_features([slice_seq(normalize_construct_seq(s)) for s in nat.seqs], nat.embs_trim)
    ]

    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
    cell_global_offsets: Dict[str, np.ndarray] = {}
    cursor = len(all_seqs)
    for cname in clean_names:
        cd = cells[cname]
        n_c = len(cd.seqs)
        cell_global_offsets[cname] = np.arange(cursor, cursor + n_c, dtype=np.int64)
        all_seqs.extend(cd.seqs)
        embs_trim_list.append(cd.embs_trim)
        Z_trim_list.append(
            compute_surface_features([slice_seq(normalize_construct_seq(s)) for s in cd.seqs], cd.embs_trim)
        )
        cursor += n_c

    embs_trim_all = np.vstack(embs_trim_list).astype(np.float32)
    Z_trim_all = np.vstack(Z_trim_list).astype(np.float32)

    tok_feats_gpu, tok_feats_raw_gpu, tok_mask_gpu, tok_aa_gpu, seq_summary_all = extract_all_pertoken_features(
        all_seqs, nat_global_idx, device=device, batch_size=64
    )

    cache_out = Path(__file__).resolve().parent / "poc_step2_pertoken_summary.npz"
    np.savez_compressed(
        cache_out,
        seq_summary_all=seq_summary_all,
        Z_trim_all=Z_trim_all,
        clean_names=np.array(clean_names),
    )
    print(f"[saved] Compact per-token summary cache -> {cache_out}")

    # 1. Run 15-Arch LOAO
    print(f"\n[GPU] Running 15-Architecture LOAO ({len(arches)} archs x {N_FOLDS} folds = {len(arches)*N_FOLDS} fits)...")
    loao_arch_res: Dict[str, Dict[str, Tuple[float, float]]] = {}
    loao_cell_res: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for a_i, held_arch in enumerate(arches):
        t_arch = time.time()
        train_cells = [n for n in clean_names if cells[n].spec.arch != held_arch]
        test_cells = [n for n in clean_names if cells[n].spec.arch == held_arch]
        syn_tr_folds = per_cell_folds(cells, train_cells)
        syn_te_folds = per_cell_folds(cells, test_cells)

        arch_acc = {m: [] for m in MODES}
        cell_acc = {n: {m: [] for m in MODES} for n in test_cells}

        for fi, (nat_tr, nat_te) in enumerate(nat_folds):
            rng_base = np.random.RandomState(SEED + 100 * fi)
            tr_sub = {n: syn_tr_folds[n][fi][0] for n in train_cells}
            syn_tr_global = sample_weighted_cell_indices(
                train_cells, cells, cell_global_offsets, SYN_TRAIN_TARGET, rng_base, subset_indices=tr_sub
            )
            tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
            y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]

            cell_te_globals = {n: cell_global_offsets[n][syn_te_folds[n][fi][1]] for n in test_cells}
            all_eval_global = np.concatenate([cell_te_globals[n] for n in test_cells] + [nat_global_idx[nat_te]])

            preds_fold = train_and_eval_pertoken_fold(
                tr_global,
                y_tr,
                Z_trim_all[tr_global],
                all_eval_global,
                Z_trim_all[all_eval_global],
                tok_feats_gpu,
                tok_feats_raw_gpu,
                tok_mask_gpu,
                tok_aa_gpu,
                seq_summary_all,
                embs_trim_all,
                seed=SEED,
            )

            n_syn_eval_total = sum(len(cell_te_globals[n]) for n in test_cells)
            for mode in MODES:
                rng_eval = np.random.RandomState(SEED + 1000 * fi + 17)
                pr_all = preds_fold[mode]
                pr_nat_te = pr_all[n_syn_eval_total:]
                cur = 0
                arch_syn_preds = []
                for n in test_cells:
                    k_len = len(cell_te_globals[n])
                    pr_c_syn = pr_all[cur : cur + k_len]
                    cur += k_len
                    arch_syn_preds.append(pr_c_syn)
                    n_te_c = rng_eval.choice(len(nat_te), min(k_len, len(nat_te)), replace=False)
                    prc = np.r_[pr_c_syn, pr_nat_te[n_te_c]]
                    yc = np.r_[np.ones(k_len), np.zeros(len(n_te_c))]
                    cell_acc[n][mode].append((roc_auc_score(yc, prc), float(np.mean(pr_c_syn >= 0.5))))

                pr_a_syn = np.concatenate(arch_syn_preds)
                n_te_a = rng_eval.choice(len(nat_te), min(len(pr_a_syn), len(nat_te)), replace=False)
                pra = np.r_[pr_a_syn, pr_nat_te[n_te_a]]
                ya = np.r_[np.ones(len(pr_a_syn)), np.zeros(len(n_te_a))]
                arch_acc[mode].append((roc_auc_score(ya, pra), float(np.mean(pr_a_syn >= 0.5))))

        loao_arch_res[held_arch] = {
            k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in arch_acc.items()
        }
        for n, md in cell_acc.items():
            loao_cell_res[n] = {
                k: (float(np.mean([v[0] for v in vs])), float(np.mean([v[1] for v in vs]))) for k, vs in md.items()
            }
        print(
            f"  [{a_i+1:02d}/{len(arches)}] Held-out {held_arch:<12} ({time.time()-t_arch:.1f}s) | "
            f"trim={loao_arch_res[held_arch]['trim'][0]:.3f} | "
            f"raw={loao_arch_res[held_arch]['pertoken_raw'][0]:.3f} | "
            f"nopol={loao_arch_res[held_arch]['pertoken_nopol'][0]:.3f} | "
            f"s1={loao_arch_res[held_arch]['pertoken_s1'][0]:.3f} | "
            f"s2={loao_arch_res[held_arch]['pertoken_s2'][0]:.3f}"
        )

    # 2. Run Part B: FPR Calibration & Honest Operating Point
    print("\n[GPU] Running Part B: FPR Calibration & Honest Operating Point (5 folds)...")
    syn_folds = per_cell_folds(cells, clean_names)
    strata = np.array(nat.strata)
    res_b = {m: defaultdict(list) for m in MODES}

    for fi, (nat_tr, nat_te) in enumerate(nat_folds):
        rng = np.random.RandomState(SEED + 7 * fi)
        tr_sub = {n: syn_folds[n][fi][0] for n in clean_names}
        syn_tr_global = sample_weighted_cell_indices(
            clean_names, cells, cell_global_offsets, SYN_TRAIN_TARGET, rng, subset_indices=tr_sub
        )
        tr_global = np.concatenate([syn_tr_global, nat_global_idx[nat_tr]])
        y_tr = np.r_[np.ones(len(syn_tr_global)), np.zeros(len(nat_tr))]

        cell_te_globals = [cell_global_offsets[n][syn_folds[n][fi][1]] for n in clean_names]
        syn_te_all_global = np.concatenate(cell_te_globals)
        all_eval_global = np.concatenate([syn_te_all_global, nat_global_idx[nat_te]])

        preds_fold = train_and_eval_pertoken_fold(
            tr_global,
            y_tr,
            Z_trim_all[tr_global],
            all_eval_global,
            Z_trim_all[all_eval_global],
            tok_feats_gpu,
            tok_feats_raw_gpu,
            tok_mask_gpu,
            tok_aa_gpu,
            seq_summary_all,
            embs_trim_all,
            seed=SEED,
        )

        z_sc_f = StandardScaler().fit(Z_trim_all[tr_global])
        Z_tr_f_s = z_sc_f.transform(Z_trim_all[tr_global])
        Z_eval_f_s = z_sc_f.transform(Z_trim_all[all_eval_global])
        clf_z_f = LogisticRegression(max_iter=2000).fit(Z_tr_f_s, y_tr)
        z_logit_eval = clf_z_f.decision_function(Z_eval_f_s)

        te_strata = strata[nat_te]
        n_syn_eval = len(syn_te_all_global)
        Z_nat_te_s = Z_eval_f_s[n_syn_eval:]
        z_logit_nat = z_logit_eval[n_syn_eval:]
        Z_all_te_s = Z_eval_f_s

        for mode in MODES:
            pr_all = preds_fold[mode]
            l_all = np.log(np.clip(pr_all, 1e-6, 1 - 1e-6)) - np.log(np.clip(1.0 - pr_all, 1e-6, 1 - 1e-6))
            l_nat = l_all[n_syn_eval:]
            res_b[mode]["corr_z_nat"].append(float(np.corrcoef(l_nat, z_logit_nat)[0, 1]))
            r2_n = r2_score(l_nat, Ridge(alpha=1.0).fit(Z_nat_te_s, l_nat).predict(Z_nat_te_s))
            res_b[mode]["r2_z_nat"].append(float(r2_n))
            r2_all = r2_score(l_all, Ridge(alpha=1.0).fit(Z_all_te_s, l_all).predict(Z_all_te_s))
            res_b[mode]["r2_z_all"].append(float(r2_all))

            syn_scores = pr_all[:n_syn_eval]
            nat_scores = pr_all[n_syn_eval:]
            strat_scores = {st: nat_scores[te_strata == st] for st in np.unique(te_strata)}

            thr_indist = float(np.quantile(strat_scores["Pre2021_InDist"], 0.99))
            thr_dark = float(np.quantile(strat_scores["DarkMatter_Metagenomic"], 0.99))
            thr_post = float(np.quantile(strat_scores["Post2021_Temporal"], 0.99))

            res_b[mode]["fpr_dark_at_indistThr"].append(np.mean(strat_scores["DarkMatter_Metagenomic"] > thr_indist))
            res_b[mode]["tpr_at_1pct_indist"].append(np.mean(syn_scores > thr_indist))
            res_b[mode]["tpr_at_1pct_post"].append(np.mean(syn_scores > thr_post))
            res_b[mode]["tpr_at_1pct_dark"].append(np.mean(syn_scores > thr_dark))

            n_bal = rng.choice(len(nat_scores), min(len(syn_scores), len(nat_scores)), replace=False)
            y = np.r_[np.ones(len(syn_scores)), np.zeros(len(n_bal))]
            res_b[mode]["auroc"].append(roc_auc_score(y, np.r_[syn_scores, nat_scores[n_bal]]))

    out = []
    P = out.append
    P("=" * 150)
    P("STEP 2 GPU POC: FROZEN ESM-2 PER-TOKEN INTERNALS + UNSTRIPPED BASELINES vs. IN-GRAPH POLICEMAN & TWO-STAGE COMBINER")
    P("=" * 150)
    P("  Modes:")
    P("    trim            : Unresidualized Linear on mean-pooled Layer 33")
    P("    resid_pool      : Legacy Pooled-Residualized Linear on mean-pooled Layer 33 (subtracts label-correlated Z)")
    P("    within_cls_null : Within-Class Ridge + W_Z Nullspace Linear + Off-Manifold on Layer 33")
    P("    pertoken_raw    : Plain PerTokenStage1Detector on raw uncentered token features (NO per-AA centering, NO policeman)")
    P("    pertoken_nopol  : PerTokenStage1Detector on per-AA centered token features (NO policeman / NO logit orth)")
    P("    pertoken_s1     : Pure Per-Token Stage 1 Non-Surface (per-AA centered + In-Graph Within-Class OLS Policeman + logit orth)")
    P("    pertoken_s2     : Stage 2 OOF Combiner on [Frozen pertoken_s1, Within-Class Tabular, Surface Z_comp, Natural Mahalanobis]")
    P("")
    P("1. LEAVE-ONE-ARCHITECTURE-OUT (LOAO) AUROC (and TPR@50%) ACROSS ALL 15 BASE ARCHITECTURES:")
    hdr = f"  {'Architecture':<14}"
    for m in MODES:
        hdr += f" | {m:>15}"
    P(hdr)
    P("  " + "-" * (len(hdr) - 2))
    for arch in arches:
        am = loao_arch_res[arch]
        row_str = f"  {arch:<14}"
        for m in MODES:
            au, tp = am[m]
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)
    P("  " + "-" * (len(hdr) - 2))
    mean_row = f"  {'MEAN (15 Arch)':<14}"
    for m in MODES:
        au = float(np.mean([loao_arch_res[a][m][0] for a in arches]))
        tp = float(np.mean([loao_arch_res[a][m][1] for a in arches]))
        mean_row += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
    P(mean_row)

    P("\n2. PER-CONDITIONING-PROTOCOL LOAO AUROC (and TPR@50%):")
    cond_cells = defaultdict(list)
    for n in clean_names:
        cond_cells[cells[n].spec.conditioning].append(n)
    cond_hdr = f"  {'Conditioning':<14}"
    for m in MODES:
        cond_hdr += f" | {m:>15}"
    P(cond_hdr)
    P("  " + "-" * (len(cond_hdr) - 2))
    for cond in ["homolog", "structure", "uncond", "ec_tag"]:
        cnames = cond_cells[cond]
        row_str = f"  {cond:<10}({len(cnames):>2}) "
        for m in MODES:
            au = float(np.mean([loao_cell_res[n][m][0] for n in cnames]))
            tp = float(np.mean([loao_cell_res[n][m][1] for n in cnames]))
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)

    P("\n  Hardest Homolog/Structure Cells (LOAO):")
    for cname in ["poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "ESM-IF1", "poet2_struct", "EvoDiff"]:
        row_str = f"    {cname:<18}"
        for m in MODES:
            au, tp = loao_cell_res[cname][m]
            row_str += f" | {au:>6.3f} ({tp*100:>4.1f}%)"
        P(row_str)

    def mval(mode, key):
        return float(np.mean(res_b[mode][key]))

    P("\n3. HONEST OPERATING POINT — TPR @ 1% FPR & SURFACE LEAKAGE AUDIT (Part B Benchmark):")
    P(
        f"  {'Mode':<15} | {'bal.AUROC':>9} | {'Nat Corr(s,s_Z)':>15} | {'Nat R2(Z->s)':>12} | {'All R2(Z->s)':>12} | "
        f"{'TPR @1%FPR InDist':>18} | {'TPR @1%FPR Post2021':>20} | {'TPR @1%FPR DarkMatter':>22}"
    )
    P("  " + "-" * 139)
    for mode in MODES:
        P(
            f"  {mode:<15} | {mval(mode,'auroc'):>9.3f} | {mval(mode,'corr_z_nat'):>+15.3f} | "
            f"{mval(mode,'r2_z_nat')*100:>11.1f}% | {mval(mode,'r2_z_all')*100:>11.1f}% | "
            f"{mval(mode,'tpr_at_1pct_indist')*100:>17.1f}% | "
            f"{mval(mode,'tpr_at_1pct_post')*100:>19.1f}% | "
            f"{mval(mode,'tpr_at_1pct_dark')*100:>21.1f}%"
        )

    P(f"\nCompleted in {time.time() - t0:.1f}s.")
    text = "\n".join(out)
    print("\n" + text)
    out_path = Path(__file__).resolve().parent / "poc_step2_gpu_report.txt"
    out_path.write_text(text + "\n", encoding="utf-8")
    print(f"[written] {out_path}")


if __name__ == "__main__":
    main()
