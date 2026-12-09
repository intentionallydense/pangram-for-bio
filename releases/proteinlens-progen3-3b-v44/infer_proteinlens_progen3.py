#!/usr/bin/env python3
"""Standalone inference CLI & Python API for ProteinLens (ProGen3-3B Frozen v4.4).

Uses public `Profluent-Bio/progen3-3b` (frozen, bidirectional N->C + C->N averaging with exact
1-token causal shift) + the 5 strict fold-local `L4+L20+L23_pc64__logit2` PerTokenHead checkpoints
in `frozen_head/`.

Designed both as a standalone causal-MoE detector (5-fold CB pAUC@2% = 0.6789) and as the
cross-paradigm 3rd arm for blending with `sylvestris/proteinlens-esm2-650m-v44` (raising 5-fold
CB pAUC@2% from 0.7499 to 0.7617 and Fold-0 LOAO-4 from 0.6424 to 0.6485 via leak-free OOB-Z).

Example CLI:
    python infer_proteinlens_progen3.py --model-dir . --fasta proteins.fasta --folds 0,1,2,3,4 --out scores_progen3.tsv

Example Python:
    from infer_proteinlens_progen3 import ProteinLensProGen3
    det = ProteinLensProGen3(model_dir=".", folds=(0, 1, 2, 3, 4), device="cuda:0")
    results = det.score_sequences([("seq1", "MKTAYIAKQRQISFVKSHFSRQ...")])
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

DEFAULT_MODEL_ID = "Profluent-Bio/progen3-3b"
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


def prepare_progen3_input(
    seq: str,
    strip_tags: bool = True,
    trim_n: int = TRIM_N,
    trim_c: int = TRIM_C,
    rope_buf_n: int = ROPE_BUF_N,
    rope_buf_c: int = ROPE_BUF_C,
) -> Tuple[str, str, int]:
    """Return `(s_ctx, s_int, tok_offset)` matching ProteinLens v4.4 `pre_esm` preprocessing."""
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
    ctx_st = max(0, st - rope_buf_n)
    ctx_en = min(L, en + rope_buf_c)
    s_ctx = s_cap[ctx_st:ctx_en]
    tok_offset = 1 + (st - ctx_st)
    return s_ctx, s_int, tok_offset


# =============================================================================
# 2. Detector Head Architecture (Exact Parity With v4.4 Checkpoints)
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


# =============================================================================
# 3. Feature Extraction From Self-Contained Preprocessor (`L4+L20+L23 logit2`)
# =============================================================================

@torch.no_grad()
def build_frozen_head_features(
    reps_by_layer: Dict[int, torch.Tensor],
    lp20: torch.Tensor,
    aa_ids: torch.Tensor,
    preproc: Dict[str, Any],
    stats_mode: str = "logit2",
) -> torch.Tensor:
    """Compute exact per-AA-centered token features `(L, d_in)` for one interior sequence."""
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
        tl = reps_by_layer[l].float()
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
# 4. ProGen3 Backbone Loader + Exact Bidirectional Causal-Shift Extraction
# =============================================================================

def _default_progen3_loader(model_id: str, device: str) -> Tuple[Any, Any, List[int], int, int]:
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM

    dev_t = torch.device(device)
    dtype = torch.bfloat16 if (dev_t.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = ProGen3ForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(dev_t).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    bp = ProGen3BatchPreparer()
    tok = bp.tokenizer
    aa20_ids = []
    for aa in CANONICAL_AA_STR:
        tid = tok.token_to_id(aa)
        if tid is None:
            raise RuntimeError(f"ProGen3 tokenizer missing canonical AA token {aa!r}")
        aa20_ids.append(int(tid))
    return model, bp, aa20_ids, int(model.config.hidden_size), int(model.config.num_hidden_layers)


@torch.no_grad()
def _progen3_forward_aligned(
    model: Any,
    bp: Any,
    batch_specs: Sequence[Tuple[str, str, int]],
    layers: Sequence[int],
    aa20_idx_t: torch.Tensor,
    device: torch.device,
    direction_mode: str = "bidir",
    verify_alignment: bool = False,
) -> Tuple[Dict[int, List[torch.Tensor]], List[torch.Tensor], List[torch.Tensor]]:
    s_ctx_list = [sp[0] for sp in batch_specs]
    kw_fwd = bp.get_batch_kwargs(s_ctx_list, device=device, reverse=False)
    out_fwd = model(
        input_ids=kw_fwd["input_ids"],
        position_ids=kw_fwd["position_ids"],
        sequence_ids=kw_fwd["sequence_ids"],
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    hs_fwd = out_fwd.hidden_states
    lp20_fwd_all = F.log_softmax(out_fwd.logits[:, :, aa20_idx_t].float(), dim=-1)

    hs_rev, lp20_rev_all, kw_rev = None, None, None
    if direction_mode == "bidir":
        kw_rev = bp.get_batch_kwargs(s_ctx_list, device=device, reverse=True)
        out_rev = model(
            input_ids=kw_rev["input_ids"],
            position_ids=kw_rev["position_ids"],
            sequence_ids=kw_rev["sequence_ids"],
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hs_rev = out_rev.hidden_states
        lp20_rev_all = F.log_softmax(out_rev.logits[:, :, aa20_idx_t].float(), dim=-1)

    reps_out: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    lp20_out: List[torch.Tensor] = []
    aa_ids_out: List[torch.Tensor] = []

    for k, (s_ctx, s_int, tok_off) in enumerate(batch_specs):
        M = len(s_ctx)
        L_i = len(s_int)
        esm_off = int(tok_off) - 1
        f_st = 2 + esm_off
        f_en = f_st + L_i
        aa_t = torch.tensor([AA_TO_ID[ch] for ch in s_int], device=device, dtype=torch.long)
        aa_ids_out.append(aa_t)

        if verify_alignment:
            exp_toks = aa20_idx_t[aa_t]
            got_fwd = kw_fwd["input_ids"][k, f_st:f_en]
            if not torch.equal(got_fwd, exp_toks):
                raise RuntimeError("ProGen3 N->C residue alignment mismatch")

        lp_f = lp20_fwd_all[k, f_st - 1 : f_en - 1]
        if direction_mode == "bidir":
            assert hs_rev is not None and lp20_rev_all is not None and kw_rev is not None
            r_st = 2 + M - esm_off - L_i
            r_en = 2 + M - esm_off
            if verify_alignment:
                exp_toks = aa20_idx_t[aa_t]
                got_rev = torch.flip(kw_rev["input_ids"][k, r_st:r_en], dims=[0])
                if not torch.equal(got_rev, exp_toks):
                    raise RuntimeError("ProGen3 C->N residue alignment mismatch")
            lp_r = torch.flip(lp20_rev_all[k, r_st - 1 : r_en - 1], dims=[0])
            p_mix = 0.5 * (torch.exp(lp_f) + torch.exp(lp_r))
            lp20_out.append(torch.log(p_mix.clamp(min=1e-12)))
            for l in layers:
                hf = hs_fwd[l][k, f_st:f_en].float()
                hr = torch.flip(hs_rev[l][k, r_st:r_en].float(), dims=[0])
                reps_out[int(l)].append(0.5 * (hf + hr))
        else:
            lp20_out.append(lp_f)
            for l in layers:
                reps_out[int(l)].append(hs_fwd[l][k, f_st:f_en].float())

    return reps_out, lp20_out, aa_ids_out


# =============================================================================
# 5. End-to-End Inference Runner (`ProteinLensProGen3`)
# =============================================================================

class ProteinLensProGen3:
    """High-level ProteinLens detector using frozen `Profluent-Bio/progen3-3b` + `v4.4` fold-local heads."""

    def __init__(
        self,
        model_dir: str | Path = ".",
        folds: Sequence[int] = (0, 1, 2, 3, 4),
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        progen3_loader_fn: Optional[Callable[[str, str], Tuple[Any, Any, List[int], int, int]]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.folds = tuple(int(f) for f in folds)
        self.model_id = str(model_id)
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        loader = progen3_loader_fn or _default_progen3_loader
        self.backbone, self.bp, aa20_ids, _, _ = loader(self.model_id, str(self.device))
        self.aa20_idx_t = torch.tensor(aa20_ids, device=self.device, dtype=torch.long)

        self.fold_heads: Dict[int, List[V27CleanPerTokenDetector]] = {}
        self.fold_preprocs: Dict[int, Dict[str, Any]] = {}
        self.fold_cals: Dict[int, Dict[str, Any]] = {}
        self.layers: List[int] = []
        self.stats_mode: str = "logit2"
        self.direction_mode: str = "bidir"

        for fi in self.folds:
            ckpt_p = self.model_dir / "frozen_head" / f"fold{fi}__L4+L20+L23_pc64__logit2_ckpt.pt"
            if not ckpt_p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if not self.layers:
                self.layers = [int(l) for l in ck["layers"]]
                self.stats_mode = str(ck["stats_mode"])
                self.direction_mode = str(ck.get("direction_mode", "bidir"))
            heads = []
            for sd in ck["seed_state_dicts"]:
                m = V27CleanPerTokenDetector(
                    d_in=int(ck["d_in"]),
                    d_model=int(ck["d_model"]),
                    n_heads=int(ck["head_n_heads"]),
                    conv_kernel=int(ck["head_conv_kernel"]),
                    dropout=float(ck["head_dropout"]),
                ).to(self.device)
                m.load_state_dict(sd, strict=True)
                m.eval()
                heads.append(m)
            self.fold_heads[fi] = heads
            self.fold_preprocs[fi] = ck["preprocessor"]
            self.fold_cals[fi] = ck["oob_calibration"]

        # Average balanced 1% FPR threshold in OOB-Z units across selected folds
        z_thrs_1 = [
            (c["oob_thr_1pct_bal"] - c["oob_nat_mean"]) / max(c["oob_nat_std"], 1e-8)
            for c in self.fold_cals.values()
        ]
        z_thrs_2 = [
            (c["oob_thr_2pct_bal"] - c["oob_nat_mean"]) / max(c["oob_nat_std"], 1e-8)
            for c in self.fold_cals.values()
        ]
        self.z_thr_1pct_bal = float(np.mean(z_thrs_1))
        self.z_thr_2pct_bal = float(np.mean(z_thrs_2))

    @torch.no_grad()
    def score_sequences(
        self,
        records: Sequence[Tuple[str, str]],
        batch_size: int = 16,
        strip_tags: bool = True,
    ) -> List[Dict[str, Any]]:
        """Score `(seq_id, aa_seq)` pairs and return calibrated OOB-Z scores + per-fold raw logits."""
        if not records:
            return []
        specs = [prepare_progen3_input(seq, strip_tags=strip_tags) for _, seq in records]
        n = len(records)
        fold_raw: Dict[int, np.ndarray] = {fi: np.zeros(n, dtype=np.float64) for fi in self.folds}
        first_batch_verified = False

        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            b_specs = specs[st:en]
            reps_b, lp20_b, aa_b = _progen3_forward_aligned(
                model=self.backbone,
                bp=self.bp,
                batch_specs=b_specs,
                layers=self.layers,
                aa20_idx_t=self.aa20_idx_t,
                device=self.device,
                direction_mode=self.direction_mode,
                verify_alignment=not first_batch_verified,
            )
            first_batch_verified = True
            bs = en - st
            max_l = max(int(a.numel()) for a in aa_b)

            for fi in self.folds:
                pre = self.fold_preprocs[fi]
                d_in = int(pre["mu_f_tok_selected"].shape[1])
                x_pad = torch.zeros((bs, max_l, d_in), device=self.device, dtype=torch.float32)
                m_pad = torch.zeros((bs, max_l), device=self.device, dtype=torch.bool)
                for k in range(bs):
                    l_k = int(aa_b[k].numel())
                    reps_k = {l: reps_b[l][k] for l in self.layers}
                    feat_k = build_frozen_head_features(
                        reps_by_layer=reps_k,
                        lp20=lp20_b[k],
                        aa_ids=aa_b[k],
                        preproc=pre,
                        stats_mode=self.stats_mode,
                    )
                    x_pad[k, :l_k] = feat_k
                    m_pad[k, :l_k] = True

                seed_preds = [head(x_pad, m_pad).detach().cpu().numpy() for head in self.fold_heads[fi]]
                fold_raw[fi][st:en] = np.mean(seed_preds, axis=0)

        results: List[Dict[str, Any]] = []
        for i, (sid, orig_seq) in enumerate(records):
            z_vals = []
            raw_vals = []
            for fi in self.folds:
                c = self.fold_cals[fi]
                r_i = float(fold_raw[fi][i])
                raw_vals.append(r_i)
                z_vals.append((r_i - c["oob_nat_mean"]) / max(c["oob_nat_std"], 1e-8))
            score_z = float(np.mean(z_vals))
            results.append({
                "seq_id": sid,
                "orig_len": len(orig_seq),
                "scored_len": len(specs[i][1]),
                "score_z": score_z,
                "raw_logit_mean": float(np.mean(raw_vals)),
                "flag_1pct_fpr": bool(score_z >= self.z_thr_1pct_bal),
                "flag_2pct_fpr": bool(score_z >= self.z_thr_2pct_bal),
                "thr_1pct_z": self.z_thr_1pct_bal,
            })
        return results


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    chunks: List[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(chunks)))
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if cur_id is not None:
            records.append((cur_id, "".join(chunks)))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="ProteinLens ProGen3-3B Frozen v4.4 inference CLI")
    ap.add_argument("--model-dir", type=Path, default=Path("."))
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-strip-tags", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    recs = read_fasta(args.fasta)
    det = ProteinLensProGen3(model_dir=args.model_dir, folds=folds, model_id=args.model_id, device=args.device)
    rows = det.score_sequences(recs, batch_size=args.batch_size, strip_tags=not args.no_strip_tags)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["seq_id", "orig_len", "scored_len", "score_z", "raw_logit_mean", "flag_1pct_fpr", "flag_2pct_fpr", "thr_1pct_z"]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
    print(f"Scored {len(rows)} sequences -> {args.out}")


if __name__ == "__main__":
    main()
