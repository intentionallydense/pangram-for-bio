#!/usr/bin/env python3
"""Standalone inference CLI & Python API for ProteinLens (ESMC-600M v4.4).

Zero-dependency pure-PyTorch implementation of `biohub/ESMC-600M` (no `esm` SDK or `transformers>=5`
needed — only `torch`, `numpy`, `safetensors`, `huggingface_hub`) supporting three detector modes:
  - `frozen`: Multi-layer (`L6 + L35 + L36`, 64 PCs/layer + geom + lm_head/logit2, `d_in=222`) 3-seed
              PerTokenHead ensemble with strict fold-local PCA preprocessors embedded in each checkpoint.
  - `lora`:   All-36-layer (`L1..36`) Attention-only rsLoRA (`q, k, v, o`, default `r=8`, also `r=16`
              5-fold and `r=4, 32` Fold-0) + `UniversalPangramReadout` (`pooled_plus_eos`).
  - `blend`:  50/50 OOB-Z calibrated ensemble combining `frozen` and `lora` (recommended).

Example CLI:
    python infer_proteinlens_esmc.py --model-dir . --fasta proteins.fasta --mode blend --folds 0,1,2,3,4 --out scores.tsv

Example Python:
    from infer_proteinlens_esmc import ProteinLensESMC
    det = ProteinLensESMC(model_dir=".", mode="blend", folds=(0, 1, 2, 3, 4), device="cuda:0")
    results = det.score_sequences([("seq1", "MKTAYIAKQRQISFVKSHFSRQ...")])
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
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

ESMC_CLS_IDX: int = 0
ESMC_PAD_IDX: int = 1
ESMC_EOS_IDX: int = 2
ESMC_UNK_IDX: int = 3
ESMC_MASK_IDX: int = 32

ESMC_VOCAB: Dict[str, int] = {
    "<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3,
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11,
    "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18, "Y": 19,
    "M": 20, "H": 21, "W": 22, "C": 23, "X": 24, "B": 25, "U": 26, "Z": 27,
    "O": 28, ".": 29, "-": 30, "|": 31, "<mask>": 32,
}
ESMC_AA20_TOKEN_IDS: Tuple[int, ...] = tuple(ESMC_VOCAB[aa] for aa in CANONICAL_AA_STR)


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
# 2. Pure-PyTorch ESMC Backbone (`biohub/ESMC-600M`, Exact Training Parity)
# =============================================================================

@dataclass
class ESMCConfigLite:
    vocab_size: int = 64
    hidden_size: int = 1152
    num_attention_heads: int = 18
    num_hidden_layers: int = 36
    intermediate_size: int = 3072
    pad_token_id: int = ESMC_PAD_IDX
    bos_token_id: int = ESMC_CLS_IDX
    eos_token_id: int = ESMC_EOS_IDX
    mask_token_id: int = ESMC_MASK_IDX
    rope_theta: float = 10000.0
    layer_norm_eps: float = 1e-5
    scale_residue: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ESMCConfigLite":
        hidden_size = int(d.get("hidden_size", d.get("d_model", 1152)))
        num_heads = int(d.get("num_attention_heads", d.get("n_heads", 18)))
        num_layers = int(d.get("num_hidden_layers", d.get("n_layers", 36)))
        default_inter = int(((8.0 / 3.0 * hidden_size) + 255) // 256 * 256)
        inter_size = int(d.get("intermediate_size") or default_inter)
        rope_params = d.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", d.get("rope_theta", 10000.0)))
        return cls(
            vocab_size=int(d.get("vocab_size", 64)),
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=inter_size,
            pad_token_id=int(d.get("pad_token_id", ESMC_PAD_IDX)),
            bos_token_id=int(d.get("bos_token_id", ESMC_CLS_IDX)),
            eos_token_id=int(d.get("eos_token_id", ESMC_EOS_IDX)),
            mask_token_id=int(d.get("mask_token_id", ESMC_MASK_IDX)),
            rope_theta=rope_theta,
            layer_norm_eps=float(d.get("layer_norm_eps", 1e-5)),
            scale_residue=bool(d.get("scale_residue", True)),
        )


class ESMCBatchConverter:
    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        self.vocab = dict(ESMC_VOCAB if vocab is None else vocab)
        self.cls_idx = int(self.vocab["<cls>"])
        self.pad_idx = int(self.vocab["<pad>"])
        self.eos_idx = int(self.vocab["<eos>"])
        self.unk_idx = int(self.vocab["<unk>"])

    def encode_sequence(self, seq: str) -> List[int]:
        v, unk = self.vocab, self.unk_idx
        return [self.cls_idx] + [v.get(ch, unk) for ch in seq.upper()] + [self.eos_idx]

    def __call__(self, raw_batch: Sequence[Tuple[str, str]]) -> Tuple[List[str], List[str], torch.Tensor]:
        labels = [str(lbl) for lbl, _ in raw_batch]
        strs = [str(seq) for _, seq in raw_batch]
        encoded = [self.encode_sequence(s) for s in strs]
        max_len = max((len(e) for e in encoded), default=2)
        toks = torch.full((len(encoded), max_len), self.pad_idx, dtype=torch.long)
        for i, e in enumerate(encoded):
            toks[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        return labels, strs, toks


def _fp32_layernorm(x: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
    w = ln.weight.float() if ln.weight is not None else None
    b = ln.bias.float() if ln.bias is not None else None
    return F.layer_norm(x.float(), ln.normalized_shape, w, b, ln.eps).to(x.dtype)


class ESMCRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0, device=None):
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)
        self._seq_len_cached: int = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None
        self.register_buffer("inv_freq", self._compute_inv_freq(device=device), persistent=False)

    def _compute_inv_freq(self, device=None) -> torch.Tensor:
        return 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim))

    def _apply(self, fn, recurse: bool = True):
        result = super()._apply(fn, recurse=recurse)
        dev = self.inv_freq.device
        if not self.inv_freq.is_meta:
            self.register_buffer("inv_freq", self._compute_inv_freq(device=dev), persistent=False)
        self._seq_len_cached = 0
        self._cos_cached = None
        self._sin_cached = None
        return result

    def _update_cos_sin_cache(self, seqlen: int, device: torch.device, dtype: torch.dtype) -> None:
        if (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._sin_cached is None
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
        ):
            self._seq_len_cached = seqlen
            t = torch.arange(seqlen, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
            self._cos_cached = torch.cat((torch.cos(freqs), torch.cos(freqs)), dim=-1).to(dtype)
            self._sin_cached = torch.cat((torch.sin(freqs), torch.sin(freqs)), dim=-1).to(dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seqlen = q.size(1)
        self._update_cos_sin_cache(seqlen, device=q.device, dtype=q.dtype)
        cos = self._cos_cached[:seqlen].unsqueeze(0).unsqueeze(2)
        sin = self._sin_cached[:seqlen].unsqueeze(0).unsqueeze(2)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class ESMCSelfAttention(nn.Module):
    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.d_model = int(config.hidden_size)
        self.n_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.d_model, eps=config.layer_norm_eps, bias=False)
        self.k_norm = nn.LayerNorm(self.d_model, eps=config.layer_norm_eps, bias=False)
        self.rotary = ESMCRotaryEmbedding(self.head_dim, base=config.rope_theta)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = x.shape
        q = _fp32_layernorm(self.q_proj(x), self.q_norm).view(B, L, self.n_heads, self.head_dim)
        k = _fp32_layernorm(self.k_proj(x), self.k_norm).view(B, L, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim)
        q, k = self.rotary(q, k)
        ctx = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask, dropout_p=0.0
        )
        return self.o_proj(ctx.transpose(1, 2).reshape(B, L, D))


class ESMCMLP(nn.Module):
    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ESMCTransformerLayer(nn.Module):
    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.self_attn = ESMCSelfAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.mlp = ESMCMLP(config)
        self.scaling_factor = math.sqrt(float(config.num_hidden_layers) / 36.0) if config.scale_residue else 1.0

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.self_attn(_fp32_layernorm(x, self.input_layernorm), attn_mask=attn_mask) / self.scaling_factor
        x = x + self.mlp(_fp32_layernorm(x, self.post_attention_layernorm)) / self.scaling_factor
        return x


class ESMCLMHead(nn.Module):
    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(_fp32_layernorm(F.gelu(self.dense(x)), self.layer_norm))


class ESMCBackbone(nn.Module):
    def __init__(self, config: ESMCConfigLite, include_lm_head: bool = True):
        super().__init__()
        self.config = config
        self.embed_dim = int(config.hidden_size)
        self.n_layers = int(config.num_hidden_layers)
        self.pad_idx = int(config.pad_token_id)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([ESMCTransformerLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=False)
        self.lm_head: Optional[ESMCLMHead] = ESMCLMHead(config) if include_lm_head else None

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        repr_layers: Sequence[int] = (),
        return_logits: bool = False,
        use_bf16_autocast: bool = True,
    ) -> Dict[str, Any]:
        dev_t = input_ids.device
        amp_enabled = bool(use_bf16_autocast and dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        bool_mask = input_ids.ne(self.pad_idx)
        attn_mask = None if bool(bool_mask.all().item()) else bool_mask[:, None, None, :]
        want_set = set(int(l) for l in repr_layers)
        reps: Dict[int, torch.Tensor] = {}

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            x = self.embed_tokens(input_ids)
            if 0 in want_set:
                reps[0] = x
            for li, layer_mod in enumerate(self.layers):
                x = layer_mod(x, attn_mask=attn_mask)
                layer_1idx = li + 1
                if layer_1idx < self.n_layers and layer_1idx in want_set:
                    reps[layer_1idx] = x
            h_last = _fp32_layernorm(x, self.norm)
            if self.n_layers in want_set:
                reps[self.n_layers] = h_last
            logits = self.lm_head(h_last) if (return_logits and self.lm_head is not None) else None
        return {"last_hidden_state": h_last, "representations": reps, "logits": logits}


def load_esmc_backbone(
    model_id_or_dir: str | Path = "biohub/ESMC-600M",
    device: str | torch.device = "cpu",
    include_lm_head: bool = True,
) -> Tuple[ESMCBackbone, ESMCBatchConverter]:
    from safetensors.torch import load_file as load_safetensors

    src = Path(model_id_or_dir)
    if src.is_dir() and (src / "config.json").is_file():
        cfg = ESMCConfigLite.from_dict(json.loads((src / "config.json").read_text(encoding="utf-8")))
        st_p = src / "model.safetensors"
        idx_p = src / "model.safetensors.index.json"
        if st_p.is_file():
            raw_sd = load_safetensors(str(st_p), device="cpu")
        elif idx_p.is_file():
            idx = json.loads(idx_p.read_text(encoding="utf-8"))
            raw_sd = {}
            for shard in sorted(set(idx["weight_map"].values())):
                raw_sd.update(load_safetensors(str(src / shard), device="cpu"))
        else:
            raise FileNotFoundError(f"No model.safetensors found in {src}")
    else:
        from huggingface_hub import hf_hub_download

        cfg_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="config.json")
        cfg = ESMCConfigLite.from_dict(json.loads(Path(cfg_p).read_text(encoding="utf-8")))
        wt_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="model.safetensors")
        raw_sd = load_safetensors(str(wt_p), device="cpu")

    mapped: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.endswith("_extra_state"):
            continue
        if k.startswith("esmc."):
            mapped[k[len("esmc.") :]] = v
        elif k.startswith("lm_head."):
            if include_lm_head:
                mapped[k] = v
        elif k.startswith(("embed_tokens.", "layers.", "norm.")):
            mapped[k] = v
    del raw_sd

    model = ESMCBackbone(cfg, include_lm_head=include_lm_head)
    model.load_state_dict(mapped, strict=True)
    del mapped
    for p in model.parameters():
        p.requires_grad_(False)
    dev = torch.device(device)
    model = model.eval().to(dev)
    if dev.type == "cuda":
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = model.to(target_dtype)
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                mod.float()
    return model, ESMCBatchConverter()


# =============================================================================
# 3. Detector Heads & LoRA Adapter (Exact Parity With v4.4 Checkpoints)
# =============================================================================

class V27CleanPerTokenDetector(nn.Module):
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
            nn.Linear(self.d_in, self.d_model), nn.LayerNorm(self.d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.dw_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=self.conv_kernel, padding=self.conv_kernel // 2, groups=self.d_model
        )
        self.pw_conv = nn.Sequential(
            nn.Linear(self.d_model, self.d_model), nn.LayerNorm(self.d_model), nn.GELU(), nn.Dropout(dropout)
        )
        self.att_v = nn.Linear(self.d_model, self.d_model)
        self.att_u = nn.Linear(self.d_model, self.d_model)
        self.att_w = nn.Linear(self.d_model, self.n_heads)
        cat_dim = self.n_heads * self.d_model
        if self.use_pre_bn_norm:
            self.pre_bn_norm = nn.LayerNorm(cat_dim)
        self.bottleneck = nn.Sequential(nn.Linear(cat_dim, self.d_model), nn.GELU(), nn.Dropout(dropout))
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
        return self.seq_head(self.bottleneck(h_att)).squeeze(-1)


class UniversalPangramReadout(nn.Module):
    def __init__(self, d_emb: int = 1152, eos_weight: float = 0.35):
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

    def forward(self, h_res: torch.Tensor, h_eos: torch.Tensor, aa_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)
        h_c = (h_res.float() - self.mu_aa[aa_ids]) * self.inv_rms_tok * mask_f.unsqueeze(-1)
        s_tok = self.w_cls(h_c).squeeze(-1)
        s_mean = (s_tok * mask_f).sum(dim=1) / lengths
        gate_logits = self.w_gate(h_c).squeeze(-1).masked_fill(~mask, -1e9)
        s_attn = (F.softmax(gate_logits, dim=1) * mask_f * s_tok).sum(dim=1)
        s_pool = 0.5 * s_mean + 0.5 * s_attn
        s_eos = self.w_eos((h_eos.float() - self.mu_eos) * self.inv_rms_eos).squeeze(-1)
        return s_pool + self.eos_weight * s_eos


class LoRALinear(nn.Module):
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
            delta = F.linear(F.linear(x, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype)) * self.scaling
            out = out + delta.to(out.dtype)
        return out


@torch.no_grad()
def build_frozen_head_features(
    reps_by_layer: Dict[int, torch.Tensor],
    lp20: torch.Tensor,
    aa_ids: torch.Tensor,
    preproc: Dict[str, Any],
    stats_mode: str = "logit2",
) -> torch.Tensor:
    dev = lp20.device
    sl = [int(l) for l in preproc["layers"]]
    pairs = [(int(a), int(b)) for a, b in preproc["pairs"]]
    eps = 1e-6
    L_i = int(aa_ids.numel())

    proj_map, delta_map, n_raw_map, norm_map, off_map = {}, {}, {}, {}, {}
    c_ref_map, c_ref_B_map = {}, {}
    for l in sl:
        tl = reps_by_layer[l].float()
        B_l = preproc["B_by_layer"][l].to(dev, dtype=torch.float32)
        mu_f = preproc["mu_fold_by_layer"][l].to(dev, dtype=torch.float32)
        mu_r = preproc["mu_ref_by_layer"][l].to(dev, dtype=torch.float32)
        M_B = preproc["M_in_B_by_layer"][l].to(dev, dtype=torch.float32)
        W_B = preproc["W_in_B_scaled_by_layer"][l].to(dev, dtype=torch.float32)
        rms_l = float(preproc["rms_by_layer"][l])

        cf = tl @ B_l
        r_sq = torch.sum((tl - cf @ B_l.T) ** 2, dim=-1)
        c_B = cf - (mu_f @ B_l)[aa_ids]
        c_ref_B_map[l] = c_B + ((mu_f - mu_r) @ B_l)[aa_ids]
        c_Bm = c_B - M_B
        proj = c_Bm @ W_B
        proj_map[l] = proj

        n_raw = torch.sqrt((torch.sum(c_B ** 2, dim=-1) + r_sq).clamp(min=0.0) + eps)
        n_raw_map[l] = n_raw
        norm_map[l] = (n_raw / rms_l).unsqueeze(-1)
        if stats_mode == "all6":
            SD_l = preproc["SD_by_layer"][l].to(dev, dtype=torch.float32)
            tot_m_sq = (torch.sum(c_Bm ** 2, dim=-1) + r_sq).clamp(min=0.0)
            off_map[l] = (torch.sqrt((tot_m_sq - torch.sum((proj * SD_l) ** 2, dim=-1)).clamp(min=0.0) + eps) / rms_l).unsqueeze(-1)

        cl_ref = tl - mu_r[aa_ids]
        c_ref_map[l] = cl_ref
        st_sq = torch.zeros(L_i, device=dev, dtype=torch.float32)
        if L_i > 1:
            st_sq[1:] = torch.sum((cl_ref[1:] - cl_ref[:-1]) ** 2, dim=-1)
            st_sq[0] = st_sq[1]
        delta_map[l] = (torch.sqrt(st_sq.clamp(min=0.0) + eps) / rms_l).unsqueeze(-1)

    cos_list = []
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
    margin_lp = act_lp - lp20_f.max(dim=-1, keepdim=True).values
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
    return raw_feat - preproc["mu_f_tok_selected"].to(dev, dtype=torch.float32)[aa_ids]


# =============================================================================
# 4. End-to-End Inference Runner (`ProteinLensESMC`)
# =============================================================================

class ProteinLensESMC:
    """High-level ProteinLens detector using `biohub/ESMC-600M` + released `v4.4` checkpoints."""

    def __init__(
        self,
        model_dir: str | Path = ".",
        mode: str = "blend",
        folds: Sequence[int] = (0, 1, 2, 3, 4),
        lora_rank: int = 8,
        lora_state: str = "bestwise",
        backbone_id_or_dir: str | Path = "biohub/ESMC-600M",
        device: Optional[str] = None,
    ):
        if mode not in ("frozen", "lora", "blend"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'frozen', 'lora', or 'blend'")
        if lora_state not in ("bestep", "bestwise"):
            raise ValueError(f"Unsupported lora_state={lora_state!r}; expected 'bestep' or 'bestwise'")
        self.model_dir = Path(model_dir)
        self.mode = mode
        self.folds = [int(f) for f in folds]
        self.lora_rank = int(lora_rank)
        self.lora_state = lora_state
        self.backbone_id_or_dir = backbone_id_or_dir
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

        self.frozen_ckpts: Dict[int, Dict[str, Any]] = {}
        self.lora_ckpts: Dict[int, Dict[str, Any]] = {}
        for fi in self.folds:
            if self.mode in ("frozen", "blend"):
                fp = self.model_dir / "frozen_head" / f"fold{fi}__L6+L35+L36_pc64__logit2_ckpt.pt"
                self.frozen_ckpts[fi] = torch.load(fp, map_location="cpu", weights_only=False)
            if self.mode in ("lora", "blend"):
                sub = "lora_all36_r8" if self.lora_rank == 8 else "lora_all36_other_ranks"
                lp = self.model_dir / sub / f"main_r{self.lora_rank}_fold{fi}_ckpt.pt"
                self.lora_ckpts[fi] = torch.load(lp, map_location="cpu", weights_only=False)

        self._model: Optional[ESMCBackbone] = None
        self._bc: Optional[ESMCBatchConverter] = None
        self._aa20_idx: Optional[torch.Tensor] = None

    def _ensure_backbone(self) -> None:
        if self._model is not None:
            return
        self._model, self._bc = load_esmc_backbone(
            self.backbone_id_or_dir, device=self.device, include_lm_head=True
        )
        self._aa20_idx = torch.tensor(ESMC_AA20_TOKEN_IDS, device=self.device, dtype=torch.long)

    def _get_lora_cal(self, ck: Dict[str, Any]) -> Dict[str, Any]:
        key = f"{self.lora_state}_oob_calibration"
        if key in ck:
            return ck[key]
        return ck["oob_calibration"]

    @torch.no_grad()
    def _score_frozen_all_folds(self, specs: List[Tuple[str, str, int]], batch_size: int = 32) -> Dict[int, np.ndarray]:
        self._ensure_backbone()
        assert self._model is not None and self._bc is not None and self._aa20_idx is not None
        N = len(specs)
        req_layers = sorted({l for ck in self.frozen_ckpts.values() for l in ck["layers"]})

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
        for st in range(0, N, batch_size):
            en = min(N, st + batch_size)
            _, _, toks = self._bc([(str(i), specs[i][0]) for i in range(st, en)])
            toks = toks.to(self.device)
            res = self._model.forward_hidden(toks, repr_layers=req_layers, return_logits=True)
            lp20_all = F.log_softmax(res["logits"][:, :, self._aa20_idx].float(), dim=-1)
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
                x_pad = torch.zeros((len(feats_list), max_L, int(ck["d_in"])), device=self.device, dtype=torch.float32)
                m_pad = torch.zeros((len(feats_list), max_L), device=self.device, dtype=torch.bool)
                for k, f_k in enumerate(feats_list):
                    x_pad[k, : lens[k]] = f_k
                    m_pad[k, : lens[k]] = True
                out_by_fold[fi][st:en] = np.mean([h(x_pad, m_pad).detach().cpu().numpy() for h in heads_by_fold[fi]], axis=0)
        return out_by_fold

    @torch.no_grad()
    def _score_lora_all_folds(self, specs: List[Tuple[str, str, int]], batch_size: int = 32) -> Dict[int, np.ndarray]:
        self._ensure_backbone()
        assert self._model is not None and self._bc is not None
        N = len(specs)
        n_layers = self._model.n_layers

        first_ck = self.lora_ckpts[self.folds[0]]
        st0 = max(0, int(first_ck["lora_start_1idx"]) - 1)
        en0 = min(n_layers, int(first_ck["lora_end_1idx"]))
        target_attrs = ("q_proj", "k_proj", "v_proj", "o_proj")
        lora_modules: Dict[str, LoRALinear] = {}
        for li in range(st0, en0):
            attn = self._model.layers[li].self_attn
            for attr in target_attrs:
                cur = getattr(attn, attr)
                if not isinstance(cur, LoRALinear):
                    cur = LoRALinear(cur, r=int(first_ck["rank"]), alpha=float(first_ck["alpha"])).to(self.device)
                    setattr(attn, attr, cur)
                lora_modules[f"layers.{li}.self_attn.{attr}"] = cur

        out_by_fold: Dict[int, np.ndarray] = {fi: np.zeros(N, dtype=np.float64) for fi in self.folds}
        try:
            for fi, ck in self.lora_ckpts.items():
                st_dict = ck[f"{self.lora_state}_state"]
                lsd = st_dict["lora_state_dict"]
                for prefix, mod in lora_modules.items():
                    mod.r = int(ck["rank"])
                    mod.alpha = float(ck["alpha"])
                    mod.scaling = float(ck["alpha"]) / max(1, int(ck["rank"]))
                    mod.lora_A.copy_(lsd[f"{prefix}.lora_A"].to(self.device, dtype=torch.float32))
                    mod.lora_B.copy_(lsd[f"{prefix}.lora_B"].to(self.device, dtype=torch.float32))

                head = UniversalPangramReadout(
                    d_emb=int(self._model.embed_dim),
                    eos_weight=float(ck.get("eos_weight", 0.35)),
                ).to(self.device)
                head.load_state_dict(st_dict["head_state_dict"], strict=True)
                head.eval()

                for st in range(0, N, batch_size):
                    en = min(N, st + batch_size)
                    _, _, toks = self._bc([(str(i), specs[i][0]) for i in range(st, en)])
                    toks = toks.to(self.device)
                    h_last = self._model.forward_hidden(toks, repr_layers=[n_layers], return_logits=False)["last_hidden_state"]
                    B_sz = en - st
                    max_L = max(len(specs[i][1]) for i in range(st, en))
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
            for mod in lora_modules.values():
                mod.lora_B.zero_()
        return out_by_fold

    def score_sequences(
        self,
        records: Sequence[Tuple[str, str]],
        batch_size: int = 32,
        strip_tags: bool = True,
    ) -> List[Dict[str, Any]]:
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
                    cal = self._get_lora_cal(self.lora_ckpts[fi])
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
    ap = argparse.ArgumentParser(description="Score protein sequences with ProteinLens (ESMC-600M v4.4).")
    ap.add_argument("--model-dir", type=str, default=".", help="Directory containing released checkpoints.")
    ap.add_argument("--fasta", type=str, required=True, help="Input FASTA file.")
    ap.add_argument("--mode", type=str, default="blend", choices=("blend", "frozen", "lora"))
    ap.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated CV folds to ensemble.")
    ap.add_argument("--lora-rank", type=int, default=8, choices=(4, 8, 16, 32))
    ap.add_argument("--lora-state", type=str, default="bestwise", choices=("bestep", "bestwise"))
    ap.add_argument("--backbone", type=str, default="biohub/ESMC-600M", help="HF repo ID or local ESMC-600M dir.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--no-strip-tags", action="store_true")
    ap.add_argument("--out", type=str, default="-", help="Output TSV path (default stdout).")
    args = ap.parse_args()

    folds = [int(x) for x in args.folds.split(",") if x.strip()]
    recs = read_fasta(Path(args.fasta))
    det = ProteinLensESMC(
        model_dir=args.model_dir,
        mode=args.mode,
        folds=folds,
        lora_rank=args.lora_rank,
        lora_state=args.lora_state,
        backbone_id_or_dir=args.backbone,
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
