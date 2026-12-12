#!/usr/bin/env python3
"""Universal Pangram-Style Attention-Only LoRA + Last-Layer (`H_last`) Detector Module.

Implements a backbone-agnostic synthetic protein detector inspired by Pangram (arXiv:2607.27183):
  1. Pure-PyTorch `TranceptionBackbone` (`OATML-Markslab/Tranception_Large`, 700M causal pLM with
     Grouped-ALiBi + multi-scale `SpatialDepthWiseConvolution` on heads 5..19), avoiding legacy
     `transformers==4.17` breakage while preserving exact float32 numerical parity with upstream
     `tranception/model_pytorch.py` and maintaining full mantissa precision in `bfloat16` via
     relative `m_h * (j - i)` ALiBi offsets.
  2. Unified Attention-only LoRA (`q, k, v, o`, default `r=16, alpha=16`, **zero** FFN adapters)
     supporting both `ESM-2` (`nn.Linear` `q_proj, k_proj, v_proj, out_proj`) and `Tranception`
     (`GPT2Conv1D` `c_attn` split into independent `q, k, v` rank-`r` adapters + `c_proj` `out`),
     with FP32 master weights, deterministic frozen-backbone `.eval()` mode, layerwise early-layer
     LR taper, and synchronized WiSE-FT scaling (`set_wise_scale_mult`).
  3. `UniversalPangramReadout(d_emb)` (~3.8k trainable params for `d_emb=1280`):
     - Zero intermediate layer taps, zero vocab-logit requirements, zero SVD/PCA hyperparameter
       tuning required for the Pangram path.
     - Fold-local per-AA hidden-state centering (`mu_aa`, `inv_rms_tok`) + `<eos>`/`[SEP]`
       centering (`mu_eos`, `inv_rms_eos`) fitted strictly on each fold's training naturals.
     - Exact algebraic LP-FT equivalence: when `w_gate == 0` at the end of Stage-A LP warmup,
       sequence-mean summary logits match token-level forward logits to float32 precision
       (`max_abs_diff < 1e-5`), guaranteeing zero gradient shock when unfreezing Attention-LoRA.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CANONICAL_AA_STR
from train_lora_detector_v2_3 import LoRALinear, _cast_esm_backbone_cuda, patch_esm2_sdpa
from train_pertoken_detector import AA_TO_ID

# =============================================================================
# 1. Tranception Vocabulary, Tokenizer & Grouped-ALiBi Pure-PyTorch Backbone
# =============================================================================

TRANCEPTION_VOCAB: Dict[str, int] = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "[PAD]": 3,
    "[MASK]": 4,
    "A": 5,
    "C": 6,
    "D": 7,
    "E": 8,
    "F": 9,
    "G": 10,
    "H": 11,
    "I": 12,
    "K": 13,
    "L": 14,
    "M": 15,
    "N": 16,
    "P": 17,
    "Q": 18,
    "R": 19,
    "S": 20,
    "T": 21,
    "V": 22,
    "W": 23,
    "Y": 24,
}
TRANCEPTION_UNK_IDX = 0
TRANCEPTION_CLS_IDX = 1
TRANCEPTION_SEP_IDX = 2
TRANCEPTION_PAD_IDX = 3
TRANCEPTION_MASK_IDX = 4
TRANCEPTION_AA_LUT: Tuple[int, ...] = tuple(TRANCEPTION_VOCAB.get(chr(i), 0) for i in range(128))


class TranceptionBatchConverter:
    """Drop-in batch converter matching `fair-esm`'s `alphabet.get_batch_converter()` signature.

    For each `(label, seq)` pair:
      - Index `0` is `[CLS]` (`1`)
      - Indices `1 .. len(seq)` are canonical amino-acid tokens (`5 .. 24`, or `[UNK]=0`)
      - Index `len(seq) + 1` is `[SEP]` (`2`)
      - Indices `len(seq) + 2 .. T_max - 1` are right-padded with `[PAD]` (`3`)

    Thus interior sequence offsets `tok_off .. tok_off + L_i` from `prepare_esm_input` and terminal
    `<eos>`/`[SEP]` index `len(s_esm) + 1` align residue-for-residue between `ESM-2` and `Tranception`!
    """

    pad_idx: int = TRANCEPTION_PAD_IDX
    cls_idx: int = TRANCEPTION_CLS_IDX
    eos_idx: int = TRANCEPTION_SEP_IDX

    def __call__(
        self, batch: Sequence[Tuple[str, str]]
    ) -> Tuple[List[str], List[str], torch.Tensor]:
        B = len(batch)
        labels = [b[0] for b in batch]
        strs = [b[1] for b in batch]
        max_len = max((len(s) for s in strs), default=0)
        toks = torch.full((B, max_len + 2), TRANCEPTION_PAD_IDX, dtype=torch.long)
        lut = TRANCEPTION_AA_LUT
        for i, s in enumerate(strs):
            L = len(s)
            toks[i, 0] = TRANCEPTION_CLS_IDX
            if L > 0:
                toks[i, 1 : L + 1] = torch.tensor(
                    [lut[ord(ch)] if ord(ch) < 128 else 0 for ch in s], dtype=torch.long
                )
            toks[i, L + 1] = TRANCEPTION_SEP_IDX
        return labels, strs, toks


def get_tranception_alibi_slopes(n_heads: int, mode: str = "grouped_alibi") -> List[float]:
    """Exact port of `get_slopes` from `OATML-Markslab/Tranception/tranception/model_pytorch.py`."""

    def _power_of_2(n: int) -> List[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    n_eff = n_heads // 4 if mode == "grouped_alibi" else n_heads
    if math.log2(n_eff).is_integer():
        res = _power_of_2(n_eff)
    else:
        closest_pow2 = 2 ** math.floor(math.log2(n_eff))
        res = (
            _power_of_2(closest_pow2)
            + get_tranception_alibi_slopes(2 * closest_pow2, mode="standard_alibi")[0::2][: n_eff - closest_pow2]
        )
    if mode == "grouped_alibi":
        res = res * 4
    return res


@dataclass
class TranceptionConfigLite:
    vocab_size: int = 25
    hidden_size: int = 1280
    num_hidden_layers: int = 36
    num_attention_heads: int = 20
    n_inner: int = 5120
    max_position_embeddings: int = 1024
    layer_norm_epsilon: float = 1e-5
    activation_function: str = "squared_relu"
    position_embedding: str = "grouped_alibi"
    attention_mode: str = "tranception"
    scale_attn_weights: bool = True
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    resid_pdrop: float = 0.1

    @classmethod
    def from_json_dict(cls, d: Dict[str, Any]) -> "TranceptionConfigLite":
        hidden_size = int(d.get("n_embd", d.get("hidden_size", 1280)))
        n_inner_raw = d.get("n_inner", None)
        return cls(
            vocab_size=int(d.get("vocab_size", 25)),
            hidden_size=hidden_size,
            num_hidden_layers=int(d.get("n_layer", d.get("num_hidden_layers", 36))),
            num_attention_heads=int(d.get("n_head", d.get("num_attention_heads", 20))),
            n_inner=int(n_inner_raw) if n_inner_raw is not None else 4 * hidden_size,
            max_position_embeddings=int(d.get("n_positions", d.get("max_position_embeddings", 1024))),
            layer_norm_epsilon=float(d.get("layer_norm_epsilon", 1e-5)),
            activation_function=str(d.get("activation_function", "squared_relu")),
            position_embedding=str(d.get("position_embedding", "grouped_alibi")),
            attention_mode=str(d.get("attention_mode", "tranception")),
            scale_attn_weights=bool(d.get("scale_attn_weights", True)),
            embd_pdrop=float(d.get("embd_pdrop", 0.1)),
            attn_pdrop=float(d.get("attn_pdrop", 0.1)),
            resid_pdrop=float(d.get("resid_pdrop", 0.1)),
        )

    @classmethod
    def from_pretrained_dir(cls, ckpt_dir: Path | str) -> "TranceptionConfigLite":
        cfg_path = Path(ckpt_dir) / "config.json"
        return cls.from_json_dict(json.loads(cfg_path.read_text(encoding="utf-8")))


class GPT2Conv1D(nn.Module):
    """Exact pure-PyTorch equivalent of HuggingFace `transformers.modeling_utils.Conv1D`.

    Stores `weight` as `(nx=in_features, nf=out_features)` and `bias` as `(nf,)` so HuggingFace
    GPT-2 / Tranception checkpoints load directly without weight transposition.
    """

    def __init__(self, nf: int, nx: int):
        super().__init__()
        self.nf = int(nf)
        self.nx = int(nx)
        self.in_features = self.nx
        self.out_features = self.nf
        self.weight = nn.Parameter(torch.empty(self.nx, self.nf))
        self.bias = nn.Parameter(torch.zeros(self.nf))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size_out = x.size()[:-1] + (self.nf,)
        w = self.weight.to(dtype=x.dtype) if self.weight.dtype != x.dtype else self.weight
        b = self.bias.to(dtype=x.dtype) if self.bias.dtype != x.dtype else self.bias
        out = torch.addmm(b, x.reshape(-1, x.size(-1)), w)
        return out.view(size_out)


class SpatialDepthWiseConvolution(nn.Module):
    """Causal multi-scale depthwise 1D convolution matching `Tranception` state_dict layout."""

    def __init__(self, head_dim: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(
            in_channels=head_dim,
            out_channels=head_dim,
            kernel_size=(self.kernel_size,),
            padding=(self.kernel_size - 1,),
            groups=head_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, heads, seq_len, head_dim = x.shape
        x_p = x.permute(0, 1, 3, 2).contiguous().view(batch_size * heads, head_dim, seq_len)
        w = self.conv.weight.to(dtype=x_p.dtype) if self.conv.weight.dtype != x_p.dtype else self.conv.weight
        b = (
            self.conv.bias.to(dtype=x_p.dtype)
            if (self.conv.bias is not None and self.conv.bias.dtype != x_p.dtype)
            else self.conv.bias
        )
        y = F.conv1d(x_p, w, b, stride=1, padding=self.kernel_size - 1, groups=head_dim)
        if self.kernel_size > 1:
            y = y[:, :, : -(self.kernel_size - 1)]
        return y.view(batch_size, heads, head_dim, seq_len).permute(0, 1, 3, 2)


class TranceptionSelfAttention(nn.Module):
    def __init__(self, config: TranceptionConfigLite):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.split_size = self.embed_dim
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(f"embed_dim={self.embed_dim} not divisible by num_heads={self.num_heads}")

        self.scale_attn_weights = config.scale_attn_weights
        self.c_attn = GPT2Conv1D(3 * self.embed_dim, self.embed_dim)
        self.c_proj = GPT2Conv1D(self.embed_dim, self.embed_dim)
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.attention_mode = config.attention_mode

        if self.attention_mode == "tranception":
            if self.num_heads % 4 != 0:
                raise ValueError("Tranception attention_mode requires num_heads divisible by 4")
            self.num_heads_per_kernel_size = self.num_heads // 4
            self.query_depthwiseconv = nn.ModuleDict()
            self.key_depthwiseconv = nn.ModuleDict()
            self.value_depthwiseconv = nn.ModuleDict()
            for kernel_idx, kernel in enumerate((3, 5, 7)):
                k_str = str(kernel_idx)
                self.query_depthwiseconv[k_str] = SpatialDepthWiseConvolution(self.head_dim, kernel)
                self.key_depthwiseconv[k_str] = SpatialDepthWiseConvolution(self.head_dim, kernel)
                self.value_depthwiseconv[k_str] = SpatialDepthWiseConvolution(self.head_dim, kernel)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        new_shape = t.size()[:-1] + (self.num_heads, self.head_dim)
        return t.view(*new_shape).permute(0, 2, 1, 3)

    def _merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        t_p = t.permute(0, 2, 1, 3).contiguous()
        return t_p.view(*(t_p.size()[:-2] + (self.embed_dim,)))

    def forward(
        self,
        hidden_states: torch.Tensor,
        sdpa_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query, key, value = self.c_attn(hidden_states).split(self.split_size, dim=2)
        query = self._split_heads(query)
        key = self._split_heads(key)
        value = self._split_heads(value)

        if self.attention_mode == "tranception":
            g = self.num_heads_per_kernel_size
            q_list = [query[:, :g, :, :]]
            k_list = [key[:, :g, :, :]]
            v_list = [value[:, :g, :, :]]
            for k_idx in range(3):
                sl = slice((k_idx + 1) * g, (k_idx + 2) * g)
                ks = str(k_idx)
                q_list.append(self.query_depthwiseconv[ks](query[:, sl, :, :]))
                k_list.append(self.key_depthwiseconv[ks](key[:, sl, :, :]))
                v_list.append(self.value_depthwiseconv[ks](value[:, sl, :, :]))
            query = torch.cat(q_list, dim=1)
            key = torch.cat(k_list, dim=1)
            value = torch.cat(v_list, dim=1)

        scale = (1.0 / math.sqrt(float(self.head_dim))) if self.scale_attn_weights else 1.0
        drop_p = float(self.attn_dropout.p) if self.training else 0.0
        bias = (
            sdpa_attn_bias.to(dtype=query.dtype)
            if (sdpa_attn_bias is not None and sdpa_attn_bias.dtype != query.dtype)
            else sdpa_attn_bias
        )
        attn_out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=bias,
            dropout_p=drop_p,
            is_causal=(bias is None),
            scale=scale,
        )
        attn_out = self._merge_heads(attn_out)
        attn_out = self.c_proj(attn_out)
        return self.resid_dropout(attn_out)


def _squared_relu(x: torch.Tensor) -> torch.Tensor:
    r = F.relu(x)
    return r * r


class TranceptionMLP(nn.Module):
    def __init__(self, intermediate_size: int, config: TranceptionConfigLite):
        super().__init__()
        embed_dim = config.hidden_size
        self.c_fc = GPT2Conv1D(intermediate_size, embed_dim)
        self.c_proj = GPT2Conv1D(embed_dim, intermediate_size)
        self.act_name = config.activation_function
        self.dropout = nn.Dropout(config.resid_pdrop)

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_name == "squared_relu":
            return _squared_relu(x)
        if self.act_name in ("gelu", "gelu_new"):
            return F.gelu(x)
        if self.act_name == "relu":
            return F.relu(x)
        raise ValueError(f"Unsupported Tranception activation {self.act_name!r}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.c_fc(hidden_states)
        hidden_states = self._act(hidden_states)
        hidden_states = self.c_proj(hidden_states)
        return self.dropout(hidden_states)


class TranceptionBlock(nn.Module):
    def __init__(self, config: TranceptionConfigLite):
        super().__init__()
        hidden_size = config.hidden_size
        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = TranceptionSelfAttention(config)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = TranceptionMLP(config.n_inner, config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sdpa_attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.ln_1(hidden_states), sdpa_attn_bias=sdpa_attn_bias)
        hidden_states = hidden_states + self.mlp(self.ln_2(hidden_states))
        return hidden_states


class TranceptionTransformer(nn.Module):
    def __init__(self, config: TranceptionConfigLite):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.position_embedding = config.position_embedding
        if self.position_embedding == "learned":
            self.wpe: Optional[nn.Embedding] = nn.Embedding(config.max_position_embeddings, self.embed_dim)
            self.register_buffer("slopes", torch.zeros(config.num_attention_heads), persistent=False)
        elif self.position_embedding == "grouped_alibi":
            self.wpe = None
            slopes_t = torch.tensor(
                get_tranception_alibi_slopes(config.num_attention_heads, mode="grouped_alibi"),
                dtype=torch.float32,
            )
            self.register_buffer("slopes", slopes_t, persistent=False)
        else:
            raise ValueError(f"Unsupported position_embedding {self.position_embedding!r}")

        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([TranceptionBlock(config) for _ in range(config.num_hidden_layers)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)

    def build_sdpa_attn_bias(
        self,
        seq_len: int,
        attention_mask: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build `(1 or B, n_heads, T, T)` causal + relative Grouped-ALiBi (+ optional key pad) additive bias.

        Uses translation-equivalent relative offsets `m_h * (j - i)` (`<= 0` on the causal lower triangle `j <= i`)
        so softmax probabilities are mathematically identical to upstream `m_h * j` while avoiding `bfloat16`
        mantissa precision loss at large sequence indices `j >= 256`.
        """
        idx = torch.arange(seq_len, device=device, dtype=torch.float32)
        rel_pos = idx.unsqueeze(0) - idx.unsqueeze(1)  # (T, T): j - i
        causal_ok = rel_pos <= 0
        if self.position_embedding == "grouped_alibi":
            slopes_f = self.slopes.to(device=device, dtype=torch.float32).view(1, -1, 1, 1)
            bias_f = slopes_f * rel_pos.view(1, 1, seq_len, seq_len)
        else:
            bias_f = torch.zeros((1, self.config.num_attention_heads, seq_len, seq_len), device=device, dtype=torch.float32)
        bias_f = bias_f.masked_fill(~causal_ok.view(1, 1, seq_len, seq_len), -1e4)

        if attention_mask is not None:
            # attention_mask: (B, T) with 1/True for keep, 0/False for pad
            keep_k = attention_mask.to(device=device, dtype=torch.bool).view(-1, 1, 1, seq_len)
            if not bool(keep_k.all().item()):
                bias_f = bias_f + torch.where(keep_k, 0.0, -1e4)
        return bias_f.to(dtype=dtype)


class TranceptionBackbone(nn.Module):
    """Top-level `TranceptionLMHeadModel`-compatible pure-PyTorch container."""

    pad_idx: int = TRANCEPTION_PAD_IDX

    def __init__(self, config: TranceptionConfigLite):
        super().__init__()
        self.config = config
        self.transformer = TranceptionTransformer(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        split_idx: int = 0,
        ckpt_every_n: int = 2,
        use_bf16_autocast: bool = True,
    ) -> torch.Tensor:
        """Run `layers[0 .. split_idx - 1]` under `no_grad()`, detach, then run `layers[split_idx .. N-1]`
        (with optional gradient checkpointing when `torch.is_grad_enabled()`) -> `ln_f(x)` `(B, T, d_emb)`.
        """
        device = input_ids.device
        B, T = input_ids.shape
        amp_enabled = bool(use_bf16_autocast and device.type == "cuda" and torch.cuda.is_bf16_supported())
        bias_dtype = torch.bfloat16 if amp_enabled else self.transformer.wte.weight.dtype

        sdpa_bias = self.transformer.build_sdpa_attn_bias(
            seq_len=T,
            attention_mask=attention_mask,
            device=device,
            dtype=bias_dtype,
        )

        n_layers = len(self.transformer.h)
        sp = max(0, min(n_layers, int(split_idx)))

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                x = self.transformer.wte(input_ids)
                if self.transformer.wpe is not None:
                    pos_ids = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
                    x = x + self.transformer.wpe(pos_ids)
                x = self.transformer.drop(x)
                for li in range(0, sp):
                    x = self.transformer.h[li](x, sdpa_attn_bias=sdpa_bias)

        if sp < n_layers:
            x = x.detach()
            use_ckpt = torch.is_grad_enabled() and ckpt_every_n > 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                for li in range(sp, n_layers):
                    blk = self.transformer.h[li]
                    if use_ckpt and ((li - sp) % ckpt_every_n == 0):
                        x = torch.utils.checkpoint.checkpoint(
                            lambda h, _b=blk, _m=sdpa_bias: _b(h, sdpa_attn_bias=_m),
                            x,
                            use_reentrant=False,
                        )
                    else:
                        x = blk(x, sdpa_attn_bias=sdpa_bias)
                x = self.transformer.ln_f(x)
        else:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    x = self.transformer.ln_f(x)
        return x


def _cast_tranception_backbone_cuda(
    model: TranceptionBackbone,
    device: str | torch.device,
    force_dtype: Optional[torch.dtype] = None,
) -> TranceptionBackbone:
    """Cast frozen Tranception weights to `bf16`/`fp16` on CUDA while keeping ALiBi `slopes` and
    `LayerNorm` parameters in `fp32` for numerical stability.
    """
    dev = torch.device(device)
    model = model.eval().to(dev)
    target_dtype = force_dtype
    if target_dtype is None and dev.type == "cuda":
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if target_dtype is not None:
        model = model.to(target_dtype)
        model.transformer.slopes = model.transformer.slopes.float()
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                mod.float()
    return model


def load_tranception_pretrained(
    ckpt_dir: Path | str,
    device: str | torch.device = "cpu",
    force_dtype: Optional[torch.dtype] = None,
) -> Tuple[TranceptionBackbone, TranceptionBatchConverter]:
    """Load `OATML-Markslab/Tranception_Large` (`config.json` + `pytorch_model.bin`) into `TranceptionBackbone`
    with strict key validation (zero unexpected learned weights, zero missing learned weights).
    """
    ckpt_p = Path(ckpt_dir)
    cfg = TranceptionConfigLite.from_pretrained_dir(ckpt_p)
    model = TranceptionBackbone(cfg)

    bin_p = ckpt_p / "pytorch_model.bin"
    raw_sd = torch.load(bin_p, map_location="cpu", weights_only=True)

    ignore_suffixes = (".attn.bias", ".attn.masked_bias")
    ignore_exact = {"transformer.alibi", "lm_head.weight"}
    filtered_sd = {
        k: v
        for k, v in raw_sd.items()
        if (k not in ignore_exact) and not any(k.endswith(suf) for suf in ignore_suffixes)
    }
    missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
    missing_real = [k for k in missing if k not in ignore_exact and not k.endswith("slopes")]
    if unexpected or missing_real:
        raise RuntimeError(
            f"Tranception state_dict mismatch on {bin_p}: missing={missing_real[:10]}, unexpected={unexpected[:10]}"
        )
    model.lm_head.weight = model.transformer.wte.weight
    del raw_sd, filtered_sd
    model = _cast_tranception_backbone_cuda(model, device=device, force_dtype=force_dtype)
    return model, TranceptionBatchConverter()


# =============================================================================
# 1b. Ankh3 (`ElnaggarLab/ankh3-large`) Pure-PyTorch T5 Encoder + SDPA Backbone
# =============================================================================

ANKH3_VOCAB: Dict[str, int] = {
    "<pad>": 0,
    "</s>": 1,
    "<unk>": 2,
    "O": 3,
    "[NLU]": 4,
    "[NLG]": 5,
    "[S2S]": 6,
    "L": 7,
    "A": 8,
    "G": 9,
    "S": 10,
    "V": 11,
    "E": 12,
    "R": 13,
    "T": 14,
    "I": 15,
    "D": 16,
    "P": 17,
    "K": 18,
    "N": 19,
    "F": 20,
    "Q": 21,
    "Y": 22,
    "H": 23,
    "M": 24,
    "C": 25,
    "W": 26,
    "X": 27,
    "B": 28,
    "Z": 29,
    "U": 30,
}
ANKH3_PAD_IDX = 0
ANKH3_EOS_IDX = 1
ANKH3_UNK_IDX = 2
ANKH3_NLU_IDX = 4
ANKH3_NLG_IDX = 5
ANKH3_S2S_IDX = 6
ANKH3_AA_LUT: Tuple[int, ...] = tuple(ANKH3_VOCAB.get(chr(i), ANKH3_UNK_IDX) for i in range(128))


class Ankh3BatchConverter:
    """Drop-in batch converter matching `fair-esm`'s `alphabet.get_batch_converter()` signature
    for `ElnaggarLab/ankh3-large` (and `ankh3-xl`).

    For each `(label, seq)` pair (default `prefix_token="[NLU]"`):
      - Index `0` is `[NLU]` (`4`) (or `[S2S]`=`6`, `[NLG]`=`5`)
      - Indices `1 .. len(seq)` are exact single-character AA token IDs matching `T5Tokenizer`
      - Index `len(seq) + 1` is `</s>` (`1`)
      - Indices `len(seq) + 2 .. T_max - 1` are right-padded with `<pad>` (`0`)

    Interior sequence offsets `tok_off .. tok_off + L_i` from `prepare_esm_input` and terminal
    `<eos>` index `len(s_esm) + 1` align residue-for-residue with `ESM-2` and `Tranception`!
    """

    pad_idx: int = ANKH3_PAD_IDX
    eos_idx: int = ANKH3_EOS_IDX

    def __init__(self, prefix_token: str = "[NLU]"):
        if prefix_token not in ("[NLU]", "[S2S]", "[NLG]"):
            raise ValueError(f"Unsupported Ankh3 prefix_token={prefix_token!r}; expected '[NLU]', '[S2S]', or '[NLG]'")
        self.prefix_token = str(prefix_token)
        self.cls_idx = int(ANKH3_VOCAB[self.prefix_token])

    def __call__(
        self, batch: Sequence[Tuple[str, str]]
    ) -> Tuple[List[str], List[str], torch.Tensor]:
        B = len(batch)
        labels = [b[0] for b in batch]
        strs = [b[1] for b in batch]
        max_len = max((len(s) for s in strs), default=0)
        toks = torch.full((B, max_len + 2), ANKH3_PAD_IDX, dtype=torch.long)
        lut = ANKH3_AA_LUT
        p_id = self.cls_idx
        for i, s in enumerate(strs):
            s_u = s.upper()
            L = len(s_u)
            toks[i, 0] = p_id
            if L > 0:
                toks[i, 1 : L + 1] = torch.tensor(
                    [lut[ord(ch)] if ord(ch) < 128 else ANKH3_UNK_IDX for ch in s_u], dtype=torch.long
                )
            toks[i, L + 1] = ANKH3_EOS_IDX
        return labels, strs, toks


@dataclass
class Ankh3T5Config:
    vocab_size: int = 256
    d_model: int = 1536
    d_kv: int = 64
    d_ff: int = 3840
    num_layers: int = 48
    num_heads: int = 16
    relative_attention_num_buckets: int = 64
    relative_attention_max_distance: int = 128
    layer_norm_epsilon: float = 1e-6
    is_gated_act: bool = True
    dense_act_fn: str = "silu"
    pad_token_id: int = 0
    eos_token_id: int = 1

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Ankh3T5Config":
        ff_proj = str(raw.get("feed_forward_proj", "gated-silu")).lower()
        is_gated = bool(raw.get("is_gated_act", ff_proj.startswith("gated-")))
        act_fn = str(raw.get("dense_act_fn", ff_proj.replace("gated-", "") or "silu")).lower()
        return cls(
            vocab_size=int(raw.get("vocab_size", 256)),
            d_model=int(raw.get("d_model", 1536)),
            d_kv=int(raw.get("d_kv", 64)),
            d_ff=int(raw.get("d_ff", 3840)),
            num_layers=int(raw.get("num_layers", 48)),
            num_heads=int(raw.get("num_heads", 16)),
            relative_attention_num_buckets=int(raw.get("relative_attention_num_buckets", 64)),
            relative_attention_max_distance=int(raw.get("relative_attention_max_distance", 128)),
            layer_norm_epsilon=float(raw.get("layer_norm_epsilon", 1e-6)),
            is_gated_act=is_gated,
            dense_act_fn=act_fn,
            pad_token_id=int(raw.get("pad_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
        )

    @classmethod
    def from_pretrained_dir(cls, ckpt_dir: Path | str) -> "Ankh3T5Config":
        with open(Path(ckpt_dir) / "config.json", "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


class Ankh3T5LayerNorm(nn.Module):
    """Exact HuggingFace `T5LayerNorm` (bias-free RMSNorm computing variance in float32)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(int(hidden_size)))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        in_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        normed = hidden_states.to(torch.float32) * torch.rsqrt(variance + self.variance_epsilon)
        w = self.weight.to(torch.float32)
        return (w * normed).to(in_dtype)


def _t5_relative_position_bucket(
    relative_position: torch.Tensor,
    bidirectional: bool = True,
    num_buckets: int = 64,
    max_distance: int = 128,
) -> torch.Tensor:
    """Exact port of HuggingFace `T5Attention._relative_position_bucket`."""
    relative_buckets = torch.zeros_like(relative_position, dtype=torch.long)
    if bidirectional:
        num_buckets //= 2
        relative_buckets = relative_buckets + (relative_position > 0).to(torch.long) * num_buckets
        relative_position = torch.abs(relative_position)
    else:
        relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))

    max_exact = num_buckets // 2
    is_small = relative_position < max_exact

    relative_position_if_large = max_exact + (
        torch.log(relative_position.float().clamp(min=1.0) / float(max_exact))
        / math.log(float(max_distance) / float(max_exact))
        * float(num_buckets - max_exact)
    ).to(torch.long)
    relative_position_if_large = torch.min(
        relative_position_if_large,
        torch.full_like(relative_position_if_large, num_buckets - 1),
    )
    relative_buckets = relative_buckets + torch.where(is_small, relative_position, relative_position_if_large)
    return relative_buckets


class Ankh3T5Attention(nn.Module):
    """Exact T5 multi-head self-attention using `F.scaled_dot_product_attention(..., scale=1.0)`
    to preserve T5's unscaled `Q @ K^T + position_bias` math while avoiding eager `O(L^2)` score materialization.
    """

    def __init__(self, cfg: Ankh3T5Config, has_relative_attention_bias: bool = False):
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.key_value_proj_dim = int(cfg.d_kv)
        self.n_heads = int(cfg.num_heads)
        self.inner_dim = self.n_heads * self.key_value_proj_dim
        self.has_relative_attention_bias = bool(has_relative_attention_bias)
        self.relative_attention_num_buckets = int(cfg.relative_attention_num_buckets)
        self.relative_attention_max_distance = int(cfg.relative_attention_max_distance)

        self.q = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, self.d_model, bias=False)
        if self.has_relative_attention_bias:
            self.relative_attention_bias = nn.Embedding(self.relative_attention_num_buckets, self.n_heads)

    def compute_bias(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ctx_pos = torch.arange(seq_len, dtype=torch.long, device=device)[:, None]
        mem_pos = torch.arange(seq_len, dtype=torch.long, device=device)[None, :]
        rel_pos = mem_pos - ctx_pos  # (L, L)
        buckets = _t5_relative_position_bucket(
            rel_pos,
            bidirectional=True,
            num_buckets=self.relative_attention_num_buckets,
            max_distance=self.relative_attention_max_distance,
        )
        values = self.relative_attention_bias(buckets)  # (L, L, H)
        return values.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)  # (1, H, L, L)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_bias: Optional[torch.Tensor] = None,
        extended_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = hidden_states.shape
        q = self.q(hidden_states).view(B, L, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        k = self.k(hidden_states).view(B, L, self.n_heads, self.key_value_proj_dim).transpose(1, 2)
        v = self.v(hidden_states).view(B, L, self.n_heads, self.key_value_proj_dim).transpose(1, 2)

        if position_bias is None:
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros((1, self.n_heads, L, L), device=q.device, dtype=q.dtype)
            else:
                position_bias = self.compute_bias(L, device=q.device, dtype=q.dtype)
            if extended_mask is not None:
                position_bias = position_bias + extended_mask.to(dtype=q.dtype)
        elif position_bias.dtype != q.dtype:
            position_bias = position_bias.to(dtype=q.dtype)

        # T5 does NOT divide Q@K^T by sqrt(d_kv); scale=1.0 preserves exact HF T5Attention parity.
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=position_bias,
            dropout_p=0.0,
            is_causal=False,
            scale=1.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, self.inner_dim)
        return self.o(attn_out), position_bias


class Ankh3T5DenseGatedActDense(nn.Module):
    def __init__(self, cfg: Ankh3T5Config):
        super().__init__()
        self.wi_0 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wi_1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        act_name = str(cfg.dense_act_fn).lower()
        if act_name in ("silu", "swish"):
            self.act = F.silu
        elif act_name in ("gelu", "gelu_new"):
            self.act = lambda x: F.gelu(x, approximate="tanh")
        elif act_name == "relu":
            self.act = F.relu
        else:
            raise ValueError(f"Unsupported T5 gated activation: {cfg.dense_act_fn!r}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.wo(self.act(self.wi_0(hidden_states)) * self.wi_1(hidden_states))


class Ankh3T5DenseActDense(nn.Module):
    def __init__(self, cfg: Ankh3T5Config):
        super().__init__()
        self.wi = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        act_name = str(cfg.dense_act_fn).lower()
        if act_name == "relu":
            self.act = F.relu
        elif act_name in ("silu", "swish"):
            self.act = F.silu
        elif act_name in ("gelu", "gelu_new"):
            self.act = lambda x: F.gelu(x, approximate="tanh")
        else:
            raise ValueError(f"Unsupported T5 activation: {cfg.dense_act_fn!r}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.wo(self.act(self.wi(hidden_states)))


class Ankh3T5Block(nn.Module):
    def __init__(self, cfg: Ankh3T5Config, has_relative_attention_bias: bool = False):
        super().__init__()
        self.attn_ln = Ankh3T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.self_attn = Ankh3T5Attention(cfg, has_relative_attention_bias=has_relative_attention_bias)
        self.ffn_ln = Ankh3T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)
        self.ffn: nn.Module = Ankh3T5DenseGatedActDense(cfg) if cfg.is_gated_act else Ankh3T5DenseActDense(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_bias: Optional[torch.Tensor] = None,
        extended_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = self.attn_ln(hidden_states)
        attn_out, position_bias = self.self_attn(normed, position_bias=position_bias, extended_mask=extended_mask)
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.ffn(self.ffn_ln(hidden_states))
        return hidden_states, position_bias


class Ankh3T5EncoderBackbone(nn.Module):
    """Pure-PyTorch encoder-only T5 backbone matching HuggingFace `T5EncoderModel`
    (`ElnaggarLab/ankh3-large`, `ankh3-xl`, `ProtT5-XL-U50`) with SDPA attention and
    split-depth frozen prefix + gradient checkpointing support.
    """

    def __init__(self, cfg: Ankh3T5Config):
        super().__init__()
        self.config = cfg
        self.embed_dim = int(cfg.d_model)
        self.n_layers = int(cfg.num_layers)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Ankh3T5Block(cfg, has_relative_attention_bias=(i == 0)) for i in range(cfg.num_layers)]
        )
        self.final_layer_norm = Ankh3T5LayerNorm(cfg.d_model, eps=cfg.layer_norm_epsilon)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        split_idx: int = 0,
        ckpt_every_n: int = 0,
        use_bf16_autocast: bool = True,
    ) -> torch.Tensor:
        dev = input_ids.device
        amp_enabled = bool(use_bf16_autocast and dev.type == "cuda" and torch.cuda.is_bf16_supported())
        sp = max(0, min(self.n_layers, int(split_idx)))

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                x = self.embed_tokens(input_ids)
                ext_mask: Optional[torch.Tensor] = None
                if attention_mask is not None and not bool(attention_mask.all().item()):
                    # Use -1e9 (not finfo.min) so pos_bias + ext_mask never overflows bf16/SDPA backward
                    # while exp(-1e9) == 0.0 identically even for unscaled T5 Q@K^T.
                    ext_mask = (~attention_mask.bool()).to(dtype=x.dtype)[:, None, None, :] * (-1e9)
                pos_bias = self.blocks[0].self_attn.compute_bias(input_ids.size(1), device=dev, dtype=x.dtype)
                if ext_mask is not None:
                    pos_bias = pos_bias + ext_mask
                for li in range(0, sp):
                    x, pos_bias = self.blocks[li](x, position_bias=pos_bias, extended_mask=None)

        if sp < self.n_layers:
            x = x.detach()
            pos_bias = pos_bias.detach()
            use_ckpt = torch.is_grad_enabled() and int(ckpt_every_n) > 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                for li in range(sp, self.n_layers):
                    blk = self.blocks[li]
                    if use_ckpt and ((li - sp) % int(ckpt_every_n) == 0):
                        x = torch.utils.checkpoint.checkpoint(
                            lambda h, _b=blk, _pb=pos_bias: _b(h, position_bias=_pb, extended_mask=None)[0],
                            x,
                            use_reentrant=False,
                        )
                    else:
                        x, _ = blk(x, position_bias=pos_bias, extended_mask=None)
                x = self.final_layer_norm(x)
        else:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    x = self.final_layer_norm(x)
        return x


def _cast_ankh3_backbone_cuda(
    model: Ankh3T5EncoderBackbone,
    device: str | torch.device,
    force_dtype: Optional[torch.dtype] = None,
) -> Ankh3T5EncoderBackbone:
    """Cast frozen Ankh3 T5 encoder weights to `bf16` on CUDA while keeping RMSNorm weights in `fp32`."""
    dev = torch.device(device)
    model = model.eval().to(dev)
    target_dtype = force_dtype
    if target_dtype is None and dev.type == "cuda":
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if target_dtype is not None:
        model = model.to(target_dtype)
        for mod in model.modules():
            if isinstance(mod, Ankh3T5LayerNorm):
                mod.float()
    return model


def map_hf_t5_encoder_state_dict(
    raw_sd: Dict[str, torch.Tensor],
    cfg: Ankh3T5Config,
) -> Dict[str, torch.Tensor]:
    """Translate a HuggingFace `T5ForConditionalGeneration` or `T5EncoderModel` state_dict into
    `Ankh3T5EncoderBackbone`'s exact state_dict keys (dropping decoder & lm_head weights).
    """
    mapped: Dict[str, torch.Tensor] = {}

    if "encoder.embed_tokens.weight" in raw_sd:
        mapped["embed_tokens.weight"] = raw_sd["encoder.embed_tokens.weight"]
    elif "embed_tokens.weight" in raw_sd:
        mapped["embed_tokens.weight"] = raw_sd["embed_tokens.weight"]
    elif "shared.weight" in raw_sd:
        mapped["embed_tokens.weight"] = raw_sd["shared.weight"]
    else:
        raise KeyError("Missing encoder embedding weight ('encoder.embed_tokens.weight' or 'shared.weight')")

    pfx = "encoder." if "encoder.final_layer_norm.weight" in raw_sd else ""
    mapped["final_layer_norm.weight"] = raw_sd[f"{pfx}final_layer_norm.weight"]

    for i in range(int(cfg.num_layers)):
        b_in = f"{pfx}block.{i}."
        b_out = f"blocks.{i}."
        mapped[f"{b_out}attn_ln.weight"] = raw_sd[f"{b_in}layer.0.layer_norm.weight"]
        for p in ("q", "k", "v", "o"):
            mapped[f"{b_out}self_attn.{p}.weight"] = raw_sd[f"{b_in}layer.0.SelfAttention.{p}.weight"]
        if i == 0:
            mapped[f"{b_out}self_attn.relative_attention_bias.weight"] = raw_sd[
                f"{b_in}layer.0.SelfAttention.relative_attention_bias.weight"
            ]
        mapped[f"{b_out}ffn_ln.weight"] = raw_sd[f"{b_in}layer.1.layer_norm.weight"]
        if cfg.is_gated_act:
            for p in ("wi_0", "wi_1", "wo"):
                mapped[f"{b_out}ffn.{p}.weight"] = raw_sd[f"{b_in}layer.1.DenseReluDense.{p}.weight"]
        else:
            for p in ("wi", "wo"):
                mapped[f"{b_out}ffn.{p}.weight"] = raw_sd[f"{b_in}layer.1.DenseReluDense.{p}.weight"]
    return mapped


def load_ankh3_encoder_pretrained(
    model_id_or_dir: str | Path = "ElnaggarLab/ankh3-large",
    device: str | torch.device = "cpu",
    prefix_token: str = "[NLU]",
    force_dtype: Optional[torch.dtype] = None,
) -> Tuple[Ankh3T5EncoderBackbone, Ankh3BatchConverter]:
    """Load `ElnaggarLab/ankh3-large` (from a local dir or HuggingFace Hub) into
    `Ankh3T5EncoderBackbone` with strict 100% key verification (dropping decoder weights).
    """
    src = Path(model_id_or_dir)
    if src.is_dir() and (src / "config.json").is_file():
        cfg = Ankh3T5Config.from_pretrained_dir(src)
        st_p = src / "model.safetensors"
        bin_p = src / "pytorch_model.bin"
        if st_p.is_file():
            from safetensors.torch import load_file as load_safetensors
            raw_sd = load_safetensors(str(st_p), device="cpu")
        elif bin_p.is_file():
            raw_sd = torch.load(bin_p, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"No model.safetensors or pytorch_model.bin found in {src}")
    else:
        from huggingface_hub import hf_hub_download

        cfg_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="config.json")
        with open(cfg_p, "r", encoding="utf-8") as fh:
            cfg = Ankh3T5Config.from_dict(json.load(fh))
        try:
            wt_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="pytorch_model.bin")
            raw_sd = torch.load(wt_p, map_location="cpu", weights_only=True)
        except Exception:
            wt_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="model.safetensors")
            from safetensors.torch import load_file as load_safetensors
            raw_sd = load_safetensors(str(wt_p), device="cpu")

    model = Ankh3T5EncoderBackbone(cfg)
    mapped_sd = map_hf_t5_encoder_state_dict(raw_sd, cfg)
    del raw_sd
    model.load_state_dict(mapped_sd, strict=True)
    del mapped_sd
    model = _cast_ankh3_backbone_cuda(model, device=device, force_dtype=force_dtype)
    return model, Ankh3BatchConverter(prefix_token=prefix_token)


# =============================================================================
# 1c. ProGen3 (`Profluent-Bio/progen3-3b`) Causal MoE Batch Converter & LoRA
# =============================================================================

PROGEN3_PROJ_MAP: Dict[str, str] = {
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "out_proj": "o_proj",
}


class ProGen3BatchConverter:
    """Drop-in batch converter for `Profluent-Bio/progen3-3b` supporting native bidirectional
    `N->C` (`<bos> 1 aa_1..aa_L 2 <eos>`) and `C->N` (`<bos> 2 aa_L..aa_1 1 <eos>`) sequences.

    Note on reversed sequences:
      - `batch_converter(batch, reverse_flags=...)` assumes each sequence string in `batch` is
        ALREADY ordered in the orientation it will be read (i.e. `s_esm` when `is_rev=False`,
        and `s_esm[::-1]` produced by `reverse_view_spec` when `is_rev=True`).
      - When `is_rev=False`, wraps as `<bos> 1 + seq + 2 <eos>`.
      - When `is_rev=True`, wraps as `<bos> 2 + seq + 1 <eos>` (matching `ProGen3BatchPreparer`
        `prepare_clm(orig_seq, reverse_sequence=True)` bit-for-bit!).
      - Token indices for length `L = len(seq)`:
          * `0`: `<bos>`
          * `1`: `1` (fwd) or `2` (rev)
          * `2 .. L + 1`: residues (`tok_off + 1 .. tok_off + 1 + len(s_int)`)
          * `L + 2`: `2` (fwd) or `1` (rev)
          * `L + 3`: `<eos>`
    """

    def __init__(self, token_to_id_map: Dict[str, int]):
        self.bos_idx = int(token_to_id_map["<bos>"])
        self.eos_idx = int(token_to_id_map["<eos>"])
        self.pad_idx = int(token_to_id_map["<pad>"])
        self.dir1_idx = int(token_to_id_map["1"])
        self.dir2_idx = int(token_to_id_map["2"])
        self.unk_idx = int(token_to_id_map.get("X", token_to_id_map.get("<unk>", self.pad_idx)))
        lut = [self.unk_idx] * 128
        for ch, tid in token_to_id_map.items():
            if len(ch) == 1 and ord(ch) < 128:
                lut[ord(ch)] = int(tid)
        self._lut = tuple(lut)

    @classmethod
    def from_progen3_tokenizer(cls, tokenizer: Any) -> "ProGen3BatchConverter":
        tok_map: Dict[str, int] = {}
        for key in ("<bos>", "<eos>", "<pad>", "<unk>", "1", "2", "X", "B", "Z", "U", "O", "J"):
            tid = tokenizer.token_to_id(key)
            if tid is not None:
                tok_map[key] = int(tid)
        for aa in CANONICAL_AA_STR:
            tid = tokenizer.token_to_id(aa)
            if tid is None:
                raise RuntimeError(f"ProGen3 tokenizer missing canonical AA token {aa!r}")
            tok_map[aa] = int(tid)
        return cls(tok_map)

    def __call__(
        self,
        batch: Sequence[Tuple[str, str]],
        reverse_flags: Optional[Sequence[bool]] = None,
    ) -> Tuple[List[str], List[str], torch.Tensor]:
        B = len(batch)
        labels = [b[0] for b in batch]
        strs = [b[1] for b in batch]
        max_len = max((len(s) for s in strs), default=0)
        toks = torch.full((B, max_len + 4), self.pad_idx, dtype=torch.long)
        lut = self._lut
        for i, s in enumerate(strs):
            is_rev = bool(reverse_flags[i]) if reverse_flags is not None else False
            s_u = s.upper()
            L = len(s_u)
            toks[i, 0] = self.bos_idx
            toks[i, 1] = self.dir2_idx if is_rev else self.dir1_idx
            if L > 0:
                toks[i, 2 : L + 2] = torch.tensor(
                    [lut[ord(ch)] if ord(ch) < 128 else self.unk_idx for ch in s_u], dtype=torch.long
                )
            toks[i, L + 2] = self.dir1_idx if is_rev else self.dir2_idx
            toks[i, L + 3] = self.eos_idx
        return labels, strs, toks


def get_progen3_layer_attn(layer: nn.Module) -> nn.Module:
    """Return the `Attention` submodule of a ProGen3 `DecoderLayer` (handles `fused_attention_norm=True/False`)."""
    if getattr(layer, "fused_attention_norm", False) and hasattr(layer, "norm_attn_norm"):
        return layer.norm_attn_norm.self_attn
    return layer.self_attn


def load_progen3_backbone_pretrained(
    model_id: str = "Profluent-Bio/progen3-3b",
    device: str | torch.device = "cuda",
) -> Tuple[nn.Module, ProGen3BatchConverter]:
    """Load `ProGen3ForCausalLM` (`bf16` on CUDA) and extract its base `ProGen3Model` (dropping `lm_head`)."""
    from progen3.batch_preparer import ProGen3BatchPreparer
    from progen3.modeling import ProGen3ForCausalLM

    dev_t = torch.device(device)
    dtype = torch.bfloat16 if (dev_t.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    full_model = ProGen3ForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    base_model = full_model.model.to(dev_t).eval()
    del full_model
    for p in base_model.parameters():
        p.requires_grad_(False)
    bp = ProGen3BatchPreparer()
    bc = ProGen3BatchConverter.from_progen3_tokenizer(bp.tokenizer)
    return base_model, bc


def _clear_megablocks_aux_loss() -> None:
    try:
        import megablocks.layers.moe as mb_moe
        mb_moe.clear_load_balancing_loss()
    except Exception:
        pass


# =============================================================================
# 1d. Pure-PyTorch ESMC (`biohub/ESMC-600M`, 36-Layer SwiGLU + QK-LN + RoPE MLM)
# =============================================================================

ESMC_CLS_IDX: int = 0
ESMC_PAD_IDX: int = 1
ESMC_EOS_IDX: int = 2
ESMC_UNK_IDX: int = 3
ESMC_MASK_IDX: int = 32

ESMC_VOCAB: Dict[str, int] = {
    "<cls>": 0,
    "<pad>": 1,
    "<eos>": 2,
    "<unk>": 3,
    "L": 4,
    "A": 5,
    "G": 6,
    "V": 7,
    "S": 8,
    "E": 9,
    "R": 10,
    "T": 11,
    "I": 12,
    "D": 13,
    "P": 14,
    "K": 15,
    "Q": 16,
    "N": 17,
    "F": 18,
    "Y": 19,
    "M": 20,
    "H": 21,
    "W": 22,
    "C": 23,
    "X": 24,
    "B": 25,
    "U": 26,
    "Z": 27,
    "O": 28,
    ".": 29,
    "-": 30,
    "|": 31,
    "<mask>": 32,
}

# Canonical 20-AA token IDs ordered by `CANONICAL_AA_STR` ("ACDEFGHIKLMNPQRSTVWY")
ESMC_AA20_TOKEN_IDS: Tuple[int, ...] = tuple(ESMC_VOCAB[aa] for aa in CANONICAL_AA_STR)

ESMC_PROJ_MAP: Dict[str, str] = {
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "out_proj": "o_proj",
}


@dataclass
class ESMCConfigLite:
    """Minimal configuration for `ESMCBackbone` matching `biohub/ESMC-600M/config.json`."""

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

    @classmethod
    def from_pretrained_dir(cls, ckpt_dir: Path | str) -> "ESMCConfigLite":
        with open(Path(ckpt_dir) / "config.json", "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


class ESMCBatchConverter:
    """Drop-in batch converter for `biohub/ESMC-*` matching `ESM-2` token positions bit-for-bit.

    Token layout for sequence `s` of length `L`:
      - index `0`: `<cls>` (0)
      - indices `1 .. L`: amino acids (`ESMC_VOCAB[aa]`, fallback `<unk>` = 3)
      - index `L + 1`: `<eos>` (2)
      - indices `> L + 1`: `<pad>` (1)
    """

    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        self.vocab: Dict[str, int] = dict(ESMC_VOCAB if vocab is None else vocab)
        self.cls_idx: int = int(self.vocab["<cls>"])
        self.pad_idx: int = int(self.vocab["<pad>"])
        self.eos_idx: int = int(self.vocab["<eos>"])
        self.unk_idx: int = int(self.vocab["<unk>"])
        self.mask_idx: int = int(self.vocab["<mask>"])

    def encode_sequence(self, seq: str) -> List[int]:
        v = self.vocab
        unk = self.unk_idx
        return [self.cls_idx] + [v.get(ch, unk) for ch in seq.upper()] + [self.eos_idx]

    def __call__(
        self, raw_batch: Sequence[Tuple[str, str]]
    ) -> Tuple[List[str], List[str], torch.Tensor]:
        labels = [str(lbl) for lbl, _ in raw_batch]
        strs = [str(seq) for _, seq in raw_batch]
        encoded = [self.encode_sequence(s) for s in strs]
        max_len = max((len(e) for e in encoded), default=2)
        toks = torch.full((len(encoded), max_len), self.pad_idx, dtype=torch.long)
        for i, e in enumerate(encoded):
            toks[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        return labels, strs, toks


def _fp32_layernorm(x: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
    """Run `nn.LayerNorm` with exact fp32 statistics and cast back to `x.dtype`."""
    w = ln.weight.float() if ln.weight is not None else None
    b = ln.bias.float() if ln.bias is not None else None
    return F.layer_norm(x.float(), ln.normalized_shape, w, b, ln.eps).to(x.dtype)


class ESMCRotaryEmbedding(nn.Module):
    """Exact pure-PyTorch GPT-NeoX RoPE matching `esm.models.esmc.layers.EsmcRotaryEmbedding`.

    Recomputes `inv_freq` in fp32 on device moves and avoids saving inference-mode tensors across
    grad boundaries.
    """

    def __init__(self, dim: int, base: float = 10000.0, device=None):
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)
        self._seq_len_cached: int = 0
        self._cos_cached: Optional[torch.Tensor] = None
        self._sin_cached: Optional[torch.Tensor] = None
        self.register_buffer("inv_freq", self._compute_inv_freq(device=device), persistent=False)

    def _compute_inv_freq(self, device=None) -> torch.Tensor:
        return 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim)
        )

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
        need_refresh = (
            seqlen > self._seq_len_cached
            or self._cos_cached is None
            or self._sin_cached is None
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
            or (not torch.is_inference_mode_enabled() and self._cos_cached.is_inference())
        )
        if need_refresh:
            self._seq_len_cached = seqlen
            t = torch.arange(seqlen, device=device, dtype=torch.float32)
            inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            # Repeat [cos, cos] along last dim matching `einops.repeat(cos, "s d -> s 1 (2 d)")`
            self._cos_cached = torch.cat((torch.cos(freqs), torch.cos(freqs)), dim=-1).to(dtype)
            self._sin_cached = torch.cat((torch.sin(freqs), torch.sin(freqs)), dim=-1).to(dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to `q, k` of shape `(B, L, H, head_dim)`."""
        seqlen = q.size(1)
        self._update_cos_sin_cache(seqlen, device=q.device, dtype=q.dtype)
        assert self._cos_cached is not None and self._sin_cached is not None
        cos = self._cos_cached[:seqlen].unsqueeze(0).unsqueeze(2)  # (1, L, 1, head_dim)
        sin = self._sin_cached[:seqlen].unsqueeze(0).unsqueeze(2)
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return q_rot, k_rot


class ESMCSelfAttention(nn.Module):
    """Unfused Q/K/V/O multi-head self-attention with full-`d_model` QK LayerNorm + RoPE + SDPA."""

    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.d_model = int(config.hidden_size)
        self.n_heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(f"hidden_size {self.d_model} not divisible by n_heads {self.n_heads}")

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.d_model, eps=config.layer_norm_eps, bias=False)
        self.k_norm = nn.LayerNorm(self.d_model, eps=config.layer_norm_eps, bias=False)
        self.rotary = ESMCRotaryEmbedding(self.head_dim, base=config.rope_theta)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = x.shape
        q = _fp32_layernorm(self.q_proj(x), self.q_norm)
        k = _fp32_layernorm(self.k_proj(x), self.k_norm)
        v = self.v_proj(x)

        q = q.view(B, L, self.n_heads, self.head_dim)
        k = k.view(B, L, self.n_heads, self.head_dim)
        v = v.view(B, L, self.n_heads, self.head_dim)

        q, k = self.rotary(q, k)

        q = q.transpose(1, 2)  # (B, H, L, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        ctx = ctx.transpose(1, 2).reshape(B, L, D)
        return self.o_proj(ctx)


class ESMCMLP(nn.Module):
    """Unfused SwiGLU MLP matching `biohub/ESMC-*` (`down_proj(silu(gate_proj(x)) * up_proj(x))`)."""

    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ESMCTransformerLayer(nn.Module):
    """Pre-LN Attention + Pre-LN SwiGLU block with exact `sqrt(n_layers / 36)` residue scaling."""

    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.self_attn = ESMCSelfAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.mlp = ESMCMLP(config)
        self.scaling_factor: float = (
            math.sqrt(float(config.num_hidden_layers) / 36.0) if config.scale_residue else 1.0
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out = self.self_attn(_fp32_layernorm(x, self.input_layernorm), attn_mask=attn_mask)
        x = x + attn_out / self.scaling_factor
        ffn_out = self.mlp(_fp32_layernorm(x, self.post_attention_layernorm))
        x = x + ffn_out / self.scaling_factor
        return x


class ESMCLMHead(nn.Module):
    """Masked-LM head matching `biohub/ESMC-*`: `Linear -> GELU -> LayerNorm -> Linear`."""

    def __init__(self, config: ESMCConfigLite):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=True)
        self.decoder = nn.Linear(config.hidden_size, config.vocab_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dense(x))
        h = _fp32_layernorm(h, self.layer_norm)
        return self.decoder(h)


class ESMCBackbone(nn.Module):
    """Pure-PyTorch `biohub/ESMC-600M` encoder + optional `lm_head` with exact multi-layer tapping,
    gradient checkpointing, and zero dependency on `esm` or `transformers>=5.x`.
    """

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

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        split_idx: int = 0,
        ckpt_every_n: int = 0,
        use_bf16_autocast: bool = True,
        repr_layers: Optional[Sequence[int]] = None,
        return_logits: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        """Run the ESMC stack.

        - When `repr_layers is None and not return_logits`: returns final post-`norm` tensor `(B, L, D)`.
        - Otherwise: returns `{"last_hidden_state": h_last, "representations": {layer_idx: Tensor}, "logits": Tensor|None}`
          where layer `0` is raw embeddings, `1..n_layers-1` is post-block `i-1` (pre-norm), and
          `n_layers` (`36`) is post-`self.norm` (matching both `EsmcModel` and `ESM-2`).
        """
        dev_t = input_ids.device
        amp_enabled = bool(use_bf16_autocast and dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
        if attention_mask is None:
            bool_mask = input_ids.ne(self.pad_idx)
        else:
            bool_mask = attention_mask.bool()
        # Exact `EsmcModel.forward` mask convention: `None` when unpadded, else `(B, 1, 1, L)` bool (`True`=attend).
        attn_mask = None if bool(bool_mask.all().item()) else bool_mask[:, None, None, :]

        want_set = set(int(l) for l in repr_layers) if repr_layers is not None else set()
        reps: Dict[int, torch.Tensor] = {}
        sp = max(0, min(self.n_layers, int(split_idx)))

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                x = self.embed_tokens(input_ids)
                if 0 in want_set:
                    reps[0] = x
                for li in range(0, sp):
                    x = self.layers[li](x, attn_mask=attn_mask)
                    layer_1idx = li + 1
                    if layer_1idx < self.n_layers and layer_1idx in want_set:
                        reps[layer_1idx] = x

        if sp < self.n_layers:
            x = x.detach()
            use_ckpt = torch.is_grad_enabled() and int(ckpt_every_n) > 0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                for li in range(sp, self.n_layers):
                    layer_mod = self.layers[li]
                    if use_ckpt and ((li - sp) % int(ckpt_every_n) == 0):
                        x = torch.utils.checkpoint.checkpoint(
                            lambda h, _m=layer_mod, _am=attn_mask: _m(h, attn_mask=_am),
                            x,
                            use_reentrant=False,
                        )
                    else:
                        x = layer_mod(x, attn_mask=attn_mask)
                    layer_1idx = li + 1
                    if layer_1idx < self.n_layers and layer_1idx in want_set:
                        reps[layer_1idx] = x
                h_last = _fp32_layernorm(x, self.norm)
        else:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    h_last = _fp32_layernorm(x, self.norm)

        if self.n_layers in want_set:
            reps[self.n_layers] = h_last

        if repr_layers is None and not return_logits:
            return h_last

        logits = None
        if return_logits:
            if self.lm_head is None:
                raise RuntimeError("return_logits=True requested on ESMCBackbone with include_lm_head=False!")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = self.lm_head(h_last)
        return {
            "last_hidden_state": h_last,
            "representations": reps,
            "logits": logits,
        }


def _cast_esmc_backbone_cuda(
    model: ESMCBackbone,
    device: str | torch.device,
    force_dtype: Optional[torch.dtype] = None,
) -> ESMCBackbone:
    """Cast frozen ESMC weights to `bf16` on CUDA while keeping `nn.LayerNorm` weights/biases in `fp32`."""
    dev = torch.device(device)
    model = model.eval().to(dev)
    target_dtype = force_dtype
    if target_dtype is None and dev.type == "cuda":
        target_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if target_dtype is not None:
        model = model.to(target_dtype)
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                mod.float()
    return model


def map_hf_esmc_state_dict(
    raw_sd: Dict[str, torch.Tensor],
    cfg: ESMCConfigLite,
    include_lm_head: bool = True,
) -> Dict[str, torch.Tensor]:
    """Translate a `biohub/ESMC-*` published safetensors (or native fused `.pth`) state_dict into
    `ESMCBackbone`'s exact state_dict keys."""
    mapped: Dict[str, torch.Tensor] = {}
    is_published = any(k.startswith("esmc.layers.0.") or k.startswith("layers.0.") for k in raw_sd)

    if is_published:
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
    else:
        # Legacy fused `.pth` layout (`embed.weight`, `transformer.blocks.{i}.*`, `sequence_head.*`)
        mapped["embed_tokens.weight"] = raw_sd["embed.weight"]
        mapped["norm.weight"] = raw_sd["transformer.norm.weight"]
        for i in range(int(cfg.num_hidden_layers)):
            bi = f"transformer.blocks.{i}."
            bo = f"layers.{i}."
            mapped[f"{bo}input_layernorm.weight"] = raw_sd[f"{bi}attn.layernorm_qkv.0.weight"] if f"{bi}attn.layernorm_qkv.0.weight" in raw_sd else raw_sd[f"{bi}attn.layernorm_qkv.layer_norm_weight"]
            mapped[f"{bo}input_layernorm.bias"] = raw_sd[f"{bi}attn.layernorm_qkv.0.bias"] if f"{bi}attn.layernorm_qkv.0.bias" in raw_sd else raw_sd[f"{bi}attn.layernorm_qkv.layer_norm_bias"]
            qkv_w = raw_sd[f"{bi}attn.layernorm_qkv.1.weight"] if f"{bi}attn.layernorm_qkv.1.weight" in raw_sd else raw_sd[f"{bi}attn.layernorm_qkv.weight"]
            q_w, k_w, v_w = torch.chunk(qkv_w, 3, dim=0)
            mapped[f"{bo}self_attn.q_proj.weight"] = q_w.clone()
            mapped[f"{bo}self_attn.k_proj.weight"] = k_w.clone()
            mapped[f"{bo}self_attn.v_proj.weight"] = v_w.clone()
            mapped[f"{bo}self_attn.o_proj.weight"] = raw_sd[f"{bi}attn.out_proj.weight"]
            mapped[f"{bo}self_attn.q_norm.weight"] = raw_sd[f"{bi}attn.q_ln.weight"]
            mapped[f"{bo}self_attn.k_norm.weight"] = raw_sd[f"{bi}attn.k_ln.weight"]
            mapped[f"{bo}post_attention_layernorm.weight"] = raw_sd[f"{bi}ffn.0.weight"] if f"{bi}ffn.0.weight" in raw_sd else raw_sd[f"{bi}ffn.layer_norm_weight"]
            mapped[f"{bo}post_attention_layernorm.bias"] = raw_sd[f"{bi}ffn.0.bias"] if f"{bi}ffn.0.bias" in raw_sd else raw_sd[f"{bi}ffn.layer_norm_bias"]
            fc1_w = raw_sd[f"{bi}ffn.1.weight"] if f"{bi}ffn.1.weight" in raw_sd else raw_sd[f"{bi}ffn.fc1_weight"]
            g_w, u_w = torch.chunk(fc1_w, 2, dim=0)
            mapped[f"{bo}mlp.gate_proj.weight"] = g_w.clone()
            mapped[f"{bo}mlp.up_proj.weight"] = u_w.clone()
            mapped[f"{bo}mlp.down_proj.weight"] = raw_sd[f"{bi}ffn.3.weight"] if f"{bi}ffn.3.weight" in raw_sd else raw_sd[f"{bi}ffn.fc2_weight"]
        if include_lm_head:
            pfx = "sequence_head." if "sequence_head.0.weight" in raw_sd else "lm_head."
            mapped["lm_head.dense.weight"] = raw_sd[f"{pfx}0.weight"]
            mapped["lm_head.dense.bias"] = raw_sd[f"{pfx}0.bias"]
            mapped["lm_head.layer_norm.weight"] = raw_sd[f"{pfx}2.weight"]
            mapped["lm_head.layer_norm.bias"] = raw_sd[f"{pfx}2.bias"]
            mapped["lm_head.decoder.weight"] = raw_sd[f"{pfx}3.weight"]
            mapped["lm_head.decoder.bias"] = raw_sd[f"{pfx}3.bias"]

    return mapped


def load_esmc_backbone_pretrained(
    model_id_or_dir: str | Path = "biohub/ESMC-600M",
    device: str | torch.device = "cpu",
    include_lm_head: bool = True,
    force_dtype: Optional[torch.dtype] = None,
) -> Tuple[ESMCBackbone, ESMCBatchConverter]:
    """Load `biohub/ESMC-600M` (from local dir or HuggingFace Hub) into `ESMCBackbone`
    with strict 100% key verification (`476` tensors with `include_lm_head=True`, `470` without).
    """
    src = Path(model_id_or_dir)
    if src.is_dir() and (src / "config.json").is_file():
        cfg = ESMCConfigLite.from_pretrained_dir(src)
        st_p = src / "model.safetensors"
        idx_p = src / "model.safetensors.index.json"
        if st_p.is_file():
            from safetensors.torch import load_file as load_safetensors
            raw_sd = load_safetensors(str(st_p), device="cpu")
        elif idx_p.is_file():
            from safetensors.torch import load_file as load_safetensors
            idx = json.loads(idx_p.read_text(encoding="utf-8"))
            raw_sd = {}
            for shard_name in sorted(set(idx["weight_map"].values())):
                raw_sd.update(load_safetensors(str(src / shard_name), device="cpu"))
        else:
            raise FileNotFoundError(f"No model.safetensors found in {src}")
    else:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file as load_safetensors

        cfg_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="config.json")
        with open(cfg_p, "r", encoding="utf-8") as fh:
            cfg = ESMCConfigLite.from_dict(json.load(fh))
        wt_p = hf_hub_download(repo_id=str(model_id_or_dir), filename="model.safetensors")
        raw_sd = load_safetensors(str(wt_p), device="cpu")

    model = ESMCBackbone(cfg, include_lm_head=include_lm_head)
    mapped_sd = map_hf_esmc_state_dict(raw_sd, cfg, include_lm_head=include_lm_head)
    del raw_sd
    model.load_state_dict(mapped_sd, strict=True)
    del mapped_sd
    for p in model.parameters():
        p.requires_grad_(False)
    model = _cast_esmc_backbone_cuda(model, device=device, force_dtype=force_dtype)
    return model, ESMCBatchConverter()


# =============================================================================
# 2. Unified Attention-Only LoRA (`q, k, v, o`, Zero FFN) Across pLM Backbones
# =============================================================================

class LoRADelta(nn.Module):
    """Single rank-`r` FP32-master-weight adapter `(in_features -> out_features)` initialized to exact zero (`B=0`)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.10,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.lora_scale_mult: float = 1.0
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def reset_lora_zero(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.lora_scale_mult = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.r <= 0 or self.lora_scale_mult == 0.0:
            return x.new_zeros(x.size()[:-1] + (self.out_features,))
        x_d = self.drop(x)
        a_w = self.lora_A.to(dtype=x_d.dtype)
        b_w = self.lora_B.to(dtype=x_d.dtype)
        return F.linear(F.linear(x_d, a_w), b_w) * (self.scaling * self.lora_scale_mult)


class LoRAConv1D(nn.Module):
    """FP32-master-weight LoRA wrapper around a frozen `GPT2Conv1D` (`c_proj` output projection)."""

    def __init__(
        self,
        base_conv1d: GPT2Conv1D,
        r: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.base = base_conv1d
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.adapter = LoRADelta(
            in_features=base_conv1d.nx,
            out_features=base_conv1d.nf,
            r=r,
            alpha=alpha,
            dropout=dropout,
            device=base_conv1d.weight.device,
        )

    def reset_lora_zero(self) -> None:
        self.adapter.reset_lora_zero()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.adapter.r > 0 and self.adapter.lora_scale_mult != 0.0:
            out = out + self.adapter(x).to(out.dtype)
        return out


class LoRASplitQKVConv1D(nn.Module):
    """Wraps a fused `3 * d_emb` `GPT2Conv1D` (`c_attn`) with three independent rank-`r` adapters
    (`q_lora`, `k_lora`, `v_lora`) so `Tranception` receives exact parameter, rank, and Kaiming-init
    parity with `ESM-2`'s separate `q_proj, k_proj, v_proj` `LoRALinear` modules!
    """

    def __init__(
        self,
        base_conv1d: GPT2Conv1D,
        r: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.10,
    ):
        super().__init__()
        if base_conv1d.nf != 3 * base_conv1d.nx:
            raise ValueError(f"Expected 3*d_emb fused QKV Conv1D, got nx={base_conv1d.nx}, nf={base_conv1d.nf}")
        self.base = base_conv1d
        for p in self.base.parameters():
            p.requires_grad_(False)
        d = base_conv1d.nx
        dev = base_conv1d.weight.device
        self.q_lora = LoRADelta(d, d, r=r, alpha=alpha, dropout=dropout, device=dev)
        self.k_lora = LoRADelta(d, d, r=r, alpha=alpha, dropout=dropout, device=dev)
        self.v_lora = LoRADelta(d, d, r=r, alpha=alpha, dropout=dropout, device=dev)

    def reset_lora_zero(self) -> None:
        self.q_lora.reset_lora_zero()
        self.k_lora.reset_lora_zero()
        self.v_lora.reset_lora_zero()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.q_lora.r > 0 and self.q_lora.lora_scale_mult != 0.0:
            dq = self.q_lora(x)
            dk = self.k_lora(x)
            dv = self.v_lora(x)
            out = out + torch.cat([dq, dk, dv], dim=-1).to(out.dtype)
        return out


def iter_pangram_lora_units(model: nn.Module) -> Iterator[Tuple[str, nn.Module]]:
    """Yield `(module_name, adapter_unit)` for every `LoRALinear` or `LoRADelta` inside `model`."""
    for name, mod in model.named_modules():
        if isinstance(mod, (LoRALinear, LoRADelta)):
            yield name, mod


def inject_tranception_attn_lora(
    model: TranceptionBackbone,
    start_layer_1idx: int = 13,
    end_layer_1idx: int = 36,
    r: int = 16,
    alpha: float = 16.0,
    attn_dropout: float = 0.10,
    target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRADelta]:
    """Freeze 100% of `TranceptionBackbone` (including all FFN `mlp.c_fc / c_proj` and depthwise convs)
    and inject rank-`r` Attention-only LoRA (`q, k, v, o`) across 1-indexed `layers[start..end]`.
    """
    allowed = {"q_proj", "k_proj", "v_proj", "out_proj"}
    bad = [p for p in target_projs if p not in allowed]
    if bad:
        raise ValueError(f"Pangram Attention-only LoRA forbids non-attention targets {bad}; allowed={sorted(allowed)}")

    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.transformer.h)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    units: List[LoRADelta] = []

    want_qkv = any(p in target_projs for p in ("q_proj", "k_proj", "v_proj"))
    want_out = "out_proj" in target_projs

    for li in range(st0, en0):
        attn = model.transformer.h[li].attn
        if want_qkv:
            if isinstance(attn.c_attn, LoRASplitQKVConv1D):
                attn.c_attn.reset_lora_zero()
            elif isinstance(attn.c_attn, GPT2Conv1D):
                attn.c_attn = LoRASplitQKVConv1D(attn.c_attn, r=r, alpha=alpha, dropout=attn_dropout)  # type: ignore[assignment]
            else:
                raise TypeError(f"Unexpected c_attn type on layer {li + 1}: {type(attn.c_attn)}")
            assert isinstance(attn.c_attn, LoRASplitQKVConv1D)
            for p_nm, sub in (("q_proj", attn.c_attn.q_lora), ("k_proj", attn.c_attn.k_lora), ("v_proj", attn.c_attn.v_lora)):
                if p_nm in target_projs:
                    units.append(sub)
                else:
                    for p in sub.parameters():
                        p.requires_grad_(False)
                    sub.lora_scale_mult = 0.0
        if want_out:
            if isinstance(attn.c_proj, LoRAConv1D):
                attn.c_proj.reset_lora_zero()
            elif isinstance(attn.c_proj, GPT2Conv1D):
                attn.c_proj = LoRAConv1D(attn.c_proj, r=r, alpha=alpha, dropout=attn_dropout)  # type: ignore[assignment]
            else:
                raise TypeError(f"Unexpected c_proj type on layer {li + 1}: {type(attn.c_proj)}")
            assert isinstance(attn.c_proj, LoRAConv1D)
            units.append(attn.c_proj.adapter)
    return units


def inject_esm2_attn_lora(
    esm_model: nn.Module,
    start_layer_1idx: int = 12,
    end_layer_1idx: int = 33,
    r: int = 16,
    alpha: float = 16.0,
    attn_dropout: float = 0.10,
    target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRALinear]:
    """Freeze 100% of `esm_model` (strictly ZERO FFN `fc1/fc2` adapters) and wrap attention projections
    across 1-indexed `layers[start..end]` with FP32-master `LoRALinear`.
    """
    allowed = {"q_proj", "k_proj", "v_proj", "out_proj"}
    bad = [p for p in target_projs if p not in allowed]
    if bad:
        raise ValueError(f"Pangram Attention-only LoRA forbids non-attention targets {bad}; allowed={sorted(allowed)}")

    for p in esm_model.parameters():
        p.requires_grad_(False)

    n_layers = len(esm_model.layers)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    units: List[LoRALinear] = []
    for li in range(st0, en0):
        mha = esm_model.layers[li].self_attn
        mha.enable_torch_version = False
        for pname in target_projs:
            mod = getattr(mha, pname)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                units.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=attn_dropout)
                setattr(mha, pname, wrapped)
                units.append(wrapped)
            else:
                raise TypeError(f"Unexpected module on layer {li + 1} {pname}: {type(mod)}")
    return units


ANKH3_PROJ_MAP: Dict[str, str] = {
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "o",
}


def inject_ankh3_attn_lora(
    model: Ankh3T5EncoderBackbone,
    start_layer_1idx: int = 1,
    end_layer_1idx: int = 48,
    r: int = 8,
    alpha: float = 11.3137085,
    attn_dropout: float = 0.10,
    target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRALinear]:
    """Freeze 100% of `Ankh3T5EncoderBackbone` (strictly ZERO FFN `wi_0/wi_1/wo` adapters) and wrap
    attention projections (`q, k, v, o`) across 1-indexed `blocks[start..end]` with FP32-master `LoRALinear`.
    """
    bad = [p for p in target_projs if p not in ANKH3_PROJ_MAP]
    if bad:
        raise ValueError(
            f"Pangram Attention-only LoRA forbids non-attention targets {bad}; allowed={sorted(ANKH3_PROJ_MAP)}"
        )

    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.blocks)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    units: List[LoRALinear] = []
    for li in range(st0, en0):
        attn = model.blocks[li].self_attn
        for pname in target_projs:
            attr = ANKH3_PROJ_MAP[pname]
            mod = getattr(attn, attr)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                units.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=attn_dropout)
                setattr(attn, attr, wrapped)
                units.append(wrapped)
            else:
                raise TypeError(f"Unexpected module on Ankh3 layer {li + 1} {attr}: {type(mod)}")
    return units


def _disable_progen3_memory_optimized_mlp(model: nn.Module) -> int:
    """Disable MegaBlocks `memory_optimized_mlp` on frozen ProGen3 MoE layers.

    In `megablocks==0.7.0`, `MemoryOptimizedGroupedGLU.backward` raises
    `ValueError('Expected all MLP inputs to need grad.')` when `w1/v1/w2` have
    `requires_grad=False`. Setting `memory_optimized_mlp=False` routes `GroupedGLU`
    through `grouped_gemm.ops.gmm`, whose backward explicitly guards
    `ctx.needs_input_grad[0]` / `[1]` so gradients flow cleanly through `dx`
    without computing wasted MoE weight gradients.
    """
    n_flipped = 0
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "moe_memory_optimized", False):
        cfg.moe_memory_optimized = False
    mb_args = getattr(model, "mb_args", None)
    if mb_args is not None and getattr(mb_args, "memory_optimized_mlp", False):
        mb_args.memory_optimized_mlp = False
    for layer in getattr(model, "layers", ()):
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        for obj in (
            getattr(moe, "args", None),
            getattr(getattr(moe, "experts", None), "args", None),
            getattr(getattr(getattr(moe, "experts", None), "mlp", None), "args", None),
        ):
            if obj is not None and getattr(obj, "memory_optimized_mlp", False):
                obj.memory_optimized_mlp = False
                n_flipped += 1
    return n_flipped


def inject_progen3_attn_lora(
    model: nn.Module,
    start_layer_1idx: int = 1,
    end_layer_1idx: int = 24,
    r: int = 8,
    alpha: float = 11.3137085,
    attn_dropout: float = 0.10,
    target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRALinear]:
    """Freeze 100% of `ProGen3Model` (strictly ZERO MoE/FFN/router adapters) and wrap attention
    projections (`q_proj, k_proj, v_proj, o_proj`) across 1-indexed `layers[start..end]` with
    FP32-master `LoRALinear`.
    """
    bad = [p for p in target_projs if p not in PROGEN3_PROJ_MAP]
    if bad:
        raise ValueError(
            f"Pangram Attention-only LoRA forbids non-attention targets {bad}; allowed={sorted(PROGEN3_PROJ_MAP)}"
        )

    for p in model.parameters():
        p.requires_grad_(False)
    _disable_progen3_memory_optimized_mlp(model)

    n_layers = len(model.layers)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    units: List[LoRALinear] = []
    for li in range(st0, en0):
        attn = get_progen3_layer_attn(model.layers[li])
        for pname in target_projs:
            attr = PROGEN3_PROJ_MAP[pname]
            mod = getattr(attn, attr)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                units.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=attn_dropout)
                setattr(attn, attr, wrapped)
                units.append(wrapped)
            else:
                raise TypeError(f"Unexpected module on ProGen3 layer {li + 1} {attr}: {type(mod)}")
    return units


def inject_esmc_attn_lora(
    model: ESMCBackbone,
    start_layer_1idx: int = 1,
    end_layer_1idx: int = 36,
    r: int = 8,
    alpha: float = 11.3137085,
    attn_dropout: float = 0.10,
    target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
) -> List[LoRALinear]:
    """Freeze 100% of `ESMCBackbone` (strictly ZERO SwiGLU/FFN/LayerNorm/lm_head adapters) and
    wrap attention projections (`q_proj, k_proj, v_proj, o_proj`) across 1-indexed `layers[start..end]`
    with FP32-master `LoRALinear`.
    """
    bad = [p for p in target_projs if p not in ESMC_PROJ_MAP]
    if bad:
        raise ValueError(
            f"Pangram Attention-only LoRA forbids non-attention targets {bad}; allowed={sorted(ESMC_PROJ_MAP)}"
        )

    for p in model.parameters():
        p.requires_grad_(False)

    n_layers = len(model.layers)
    st0 = max(0, int(start_layer_1idx) - 1)
    en0 = min(n_layers, int(end_layer_1idx))
    units: List[LoRALinear] = []
    for li in range(st0, en0):
        attn = model.layers[li].self_attn
        for pname in target_projs:
            attr = ESMC_PROJ_MAP[pname]
            mod = getattr(attn, attr)
            if isinstance(mod, LoRALinear):
                mod.reset_lora_zero()
                units.append(mod)
            elif isinstance(mod, nn.Linear):
                wrapped = LoRALinear(mod, r=r, alpha=alpha, dropout=attn_dropout)
                setattr(attn, attr, wrapped)
                units.append(wrapped)
            else:
                raise TypeError(f"Unexpected module on ESMC layer {li + 1} {attr}: {type(mod)}")
    return units


def set_pangram_lora_train_mode(backbone: nn.Module, training: bool) -> None:
    """Keep frozen backbone layers deterministic (`eval()`), toggling ONLY LoRA dropout."""
    backbone.eval()
    for _, unit in iter_pangram_lora_units(backbone):
        unit.drop.train(training)


def set_pangram_lora_scale_mult(backbone: nn.Module, scale_mult: float) -> None:
    s = float(scale_mult)
    for _, unit in iter_pangram_lora_units(backbone):
        if any(p.requires_grad for p in unit.parameters()):
            unit.lora_scale_mult = s


def extract_pangram_lora_state_dict(backbone: nn.Module) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for name, unit in iter_pangram_lora_units(backbone):
        out[f"{name}.lora_A"] = unit.lora_A.detach().cpu().clone()
        out[f"{name}.lora_B"] = unit.lora_B.detach().cpu().clone()
    return out


def load_pangram_lora_state_dict(backbone: nn.Module, lora_sd: Dict[str, torch.Tensor]) -> None:
    mod_map = dict(backbone.named_modules())
    for key, val in lora_sd.items():
        mod_name, param_name = key.rsplit(".", 1)
        unit = mod_map[mod_name]
        assert isinstance(unit, (LoRALinear, LoRADelta))
        getattr(unit, param_name).data.copy_(val.to(getattr(unit, param_name).device))


@torch.no_grad()
def summarize_pangram_lora_spectrum(backbone: nn.Module) -> Dict[str, float]:
    """Compute effective singular-value rank (`erank`), `S_8/S_1`, `S_r/S_1`, and `mean_frob_attn`
    across all active Attention-LoRA adapters (matching Section 1c of `train_lora_detector_v2_7.py`).
    """
    eranks, s8_ratios, sr_ratios, frobs = [], [], [], []
    r_val = 0
    for _, unit in iter_pangram_lora_units(backbone):
        if not any(p.requires_grad for p in unit.parameters()):
            continue
        A = unit.lora_A.detach().float()
        B = unit.lora_B.detach().float()
        r_val = int(A.size(0))
        scale = float(unit.scaling * unit.lora_scale_mult)
        if scale == 0.0:
            continue
        # QR + r x r SVD avoids materializing (d_out, d_in)
        Qb, Rb = torch.linalg.qr(B, mode="reduced")
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        del Qb, Qa
        core = (Rb @ Ra.T) * scale
        sv = torch.linalg.svdvals(core).cpu().numpy()
        frob = float(np.linalg.norm(sv))
        frobs.append(frob)
        if sv.size > 0 and sv[0] > 1e-8:
            p = (sv ** 2) / max(1e-12, float(np.sum(sv ** 2)))
            ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
            eranks.append(float(math.exp(ent)))
            s8_ratios.append(float(sv[min(7, len(sv) - 1)] / sv[0]))
            sr_ratios.append(float(sv[-1] / sv[0]))
    return {
        "r": float(r_val),
        "erank": float(np.mean(eranks)) if eranks else 0.0,
        "s8_over_s1": float(np.mean(s8_ratios)) if s8_ratios else 0.0,
        "send_over_s1": float(np.mean(sr_ratios)) if sr_ratios else 0.0,
        "mean_frob_attn": float(np.mean(frobs)) if frobs else 0.0,
        "mean_frob_ffn": 0.0,
        "b_attn_norm": float(math.sqrt(sum(f * f for f in frobs))) if frobs else 0.0,
    }


# =============================================================================
# 3. Universal Pangram Last-Layer Readout (`UniversalPangramReadout`, ~3.8k params)
# =============================================================================

class UniversalPangramReadout(nn.Module):
    """Minimal, backbone-agnostic `H_last` readout supporting two modes:
      - `pooled_plus_eos` (default for bidirectional MLMs like ESM-2, `3 * d_emb + 1 = 3,841` params):
        per-residue linear classifier `s_tok = H_c @ w_cls + b_cls` blended 50/50 between uniform
        mean pooling and 1-vector gated residue pooling (`alpha = softmax(H_c @ w_gate)`), plus a
        dropout-regularized centered `<eos>`/`[SEP]` linear term `eos_weight * (drop(e_c) @ w_eos)`.
      - `eos_only` (Pangram 4 Stage-1 style for causal backbones like Tranception, `d_emb + 1 = 1,281` params):
        single linear layer strictly on the final `[SEP]`/`<eos>` position `drop(e_c) @ w_eos + b_cls`,
        the only causal position with full-sequence context (`w_cls.weight` and `w_gate.weight` frozen at 0).

    In both modes, Stage-A LP warmup on `forward_from_means(mean_H_raw, aa_freq, h_eos_raw)` is
    **100% algebraically identical** to `forward(H_res, h_eos, aa_ids, mask)` (`max_abs_diff < 1e-5`).
    """

    def __init__(
        self,
        d_emb: int = 1280,
        eos_weight: float = 0.35,
        eos_dropout: float = 0.25,
        tok_dropout: float = 0.15,
        readout_mode: str = "pooled_plus_eos",
    ):
        super().__init__()
        if readout_mode not in ("pooled_plus_eos", "eos_only"):
            raise ValueError(f"Unsupported readout_mode {readout_mode!r}; expected 'pooled_plus_eos' or 'eos_only'")
        self.d_emb = int(d_emb)
        self.readout_mode = str(readout_mode)
        self.eos_weight = 1.0 if self.readout_mode == "eos_only" else float(eos_weight)
        self.tok_drop = nn.Dropout(tok_dropout) if tok_dropout > 0.0 else nn.Identity()
        self.eos_drop = nn.Dropout(eos_dropout) if eos_dropout > 0.0 else nn.Identity()

        self.register_buffer("mu_aa", torch.zeros(20, self.d_emb))
        self.register_buffer("inv_rms_tok", torch.ones(1))
        self.register_buffer("mu_eos", torch.zeros(self.d_emb))
        self.register_buffer("inv_rms_eos", torch.ones(1))

        self.w_cls = nn.Linear(self.d_emb, 1, bias=True)
        self.w_gate = nn.Linear(self.d_emb, 1, bias=False)
        self.w_eos = nn.Linear(self.d_emb, 1, bias=False)
        self.reset_trainable_parameters()

    def reset_trainable_parameters(self) -> None:
        if self.readout_mode == "eos_only":
            nn.init.zeros_(self.w_cls.weight)
            nn.init.zeros_(self.w_cls.bias)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.normal_(self.w_eos.weight, std=0.01)
            self.w_cls.weight.requires_grad_(False)
            self.w_gate.weight.requires_grad_(False)
        else:
            nn.init.normal_(self.w_cls.weight, std=0.01)
            nn.init.zeros_(self.w_cls.bias)
            nn.init.zeros_(self.w_gate.weight)
            nn.init.normal_(self.w_eos.weight, std=0.01)
            self.w_cls.weight.requires_grad_(True)
            self.w_gate.weight.requires_grad_(True)

    @torch.no_grad()
    def set_fold_natural_stats(
        self,
        mu_aa: torch.Tensor | np.ndarray,
        rms_tok: float,
        mu_eos: torch.Tensor | np.ndarray,
        rms_eos: float,
    ) -> None:
        dev = self.mu_aa.device
        self.mu_aa.copy_(torch.as_tensor(mu_aa, dtype=torch.float32, device=dev))
        self.inv_rms_tok.fill_(1.0 / max(1e-4, float(rms_tok)))
        self.mu_eos.copy_(torch.as_tensor(mu_eos, dtype=torch.float32, device=dev))
        self.inv_rms_eos.fill_(1.0 / max(1e-4, float(rms_eos)))

    def transform_summary_means(
        self,
        mean_h_raw: torch.Tensor,
        aa_freq: torch.Tensor,
        h_eos_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact algebraic summary transform matching `(1/L) * sum_t H_c[t]` and `e_c`."""
        mean_hc = (mean_h_raw.float() - aa_freq.float() @ self.mu_aa) * self.inv_rms_tok
        ec = (h_eos_raw.float() - self.mu_eos) * self.inv_rms_eos
        return mean_hc, ec

    def forward_from_means(
        self,
        mean_h_raw: torch.Tensor,
        aa_freq: torch.Tensor,
        h_eos_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Fast exact Stage-A LP forward pass when `w_gate == 0` (or `eos_only` mode)."""
        if self.readout_mode == "eos_only":
            ec = (h_eos_raw.float() - self.mu_eos) * self.inv_rms_eos
            return self.w_eos(self.eos_drop(ec)).squeeze(-1) + self.w_cls.bias
        mean_hc, ec = self.transform_summary_means(mean_h_raw, aa_freq, h_eos_raw)
        s_mean = self.w_cls(self.tok_drop(mean_hc)).squeeze(-1)
        s_eos = self.w_eos(self.eos_drop(ec)).squeeze(-1)
        return s_mean + self.eos_weight * s_eos

    def forward_with_attention(
        self,
        h_res: torch.Tensor,
        h_eos: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full token-level forward pass returning `(s_seq, s_tok, alpha)`."""
        if self.readout_mode == "eos_only":
            ec = (h_eos.float() - self.mu_eos) * self.inv_rms_eos
            s_seq = self.w_eos(self.eos_drop(ec)).squeeze(-1) + self.w_cls.bias
            B, L = mask.shape
            s_tok = s_seq.unsqueeze(1).expand(B, L)
            alpha = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            return s_seq, s_tok, alpha

        mask_f = mask.float()
        lengths = mask_f.sum(dim=1).clamp(min=1.0)

        h_c = (h_res.float() - self.mu_aa[aa_ids]) * self.inv_rms_tok
        h_c = h_c * mask_f.unsqueeze(-1)
        h_c_d = self.tok_drop(h_c) * mask_f.unsqueeze(-1)

        s_tok = self.w_cls(h_c_d).squeeze(-1)
        s_mean = (s_tok * mask_f).sum(dim=1) / lengths

        gate_logits = self.w_gate(h_c).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = F.softmax(gate_logits, dim=1) * mask_f
        s_attn = (alpha * s_tok).sum(dim=1)
        s_pool = 0.5 * s_mean + 0.5 * s_attn

        ec = (h_eos.float() - self.mu_eos) * self.inv_rms_eos
        s_eos = self.w_eos(self.eos_drop(ec)).squeeze(-1)
        s_seq = s_pool + self.eos_weight * s_eos
        return s_seq, s_tok, alpha

    def forward(
        self,
        h_res: torch.Tensor,
        h_eos: torch.Tensor,
        aa_ids: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_with_attention(h_res, h_eos, aa_ids, mask)[0]


# =============================================================================
# 4. Unified `PangramBackboneLoRADetector` Wrapper (`ESM-2 650M` & `Tranception_Large`)
# =============================================================================

SUPPORTED_PANGRAM_BACKBONES: Tuple[str, ...] = ("esm2_650m", "esm2_3b", "tranception_large", "ankh3_large", "progen3_3b", "esmc_600m")


def default_lora_layer_bounds(backbone_kind: str, n_layers: int) -> Tuple[int, int, int]:
    """Return `(start_layer_1idx, end_layer_1idx, early_cutoff_1idx)` adapting the upper ~2/3 of
    layers all the way through the final layer `n_layers` (`L12..33` for 33-layer ESM-2, `L13..36`
    for 36-layer Tranception_Large, or proportional for smaller unit-test models).
    """
    del backbone_kind
    if n_layers <= 6:
        st = max(1, n_layers // 2)
        return st, n_layers, st
    st = max(1, int(round(n_layers / 3.0)) + 1)
    early_cut = min(n_layers, st + 3)
    return st, n_layers, early_cut


class PangramBackboneLoRADetector(nn.Module):
    """Unified Attention-only LoRA (`q, k, v, o`, zero FFN) + `UniversalPangramReadout` (`H_last`)
    wrapper supporting both `esm2_650m` and `tranception_large`.
    """

    def __init__(
        self,
        backbone_kind: str,
        backbone: nn.Module,
        batch_converter: Any,
        head: UniversalPangramReadout,
        lora_start_1idx: Optional[int] = None,
        lora_end_1idx: Optional[int] = None,
        early_cutoff_1idx: Optional[int] = None,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        attn_dropout: float = 0.10,
        target_projs: Sequence[str] = ("q_proj", "k_proj", "v_proj", "out_proj"),
        freeze_head_completely: bool = False,
        ckpt_every_n: int = 2,
    ):
        super().__init__()
        if backbone_kind not in SUPPORTED_PANGRAM_BACKBONES:
            raise ValueError(f"Unsupported backbone_kind {backbone_kind!r}; expected {SUPPORTED_PANGRAM_BACKBONES}")
        self.backbone_kind = backbone_kind
        self.batch_converter = batch_converter
        self.head = head
        self.lora_r = int(lora_r)
        self.lora_alpha = float(lora_alpha)
        self.attn_dropout = float(attn_dropout)
        self.target_projs = tuple(target_projs)
        self.freeze_head_completely = bool(freeze_head_completely)
        self.ckpt_every_n = max(0, int(ckpt_every_n))

        if backbone_kind in ("esm2_650m", "esm2_3b"):
            self.backbone = patch_esm2_sdpa(backbone)
            n_layers = len(self.backbone.layers)
            d_st, d_en, d_cut = default_lora_layer_bounds(backbone_kind, n_layers)
            self.lora_start_1idx = int(lora_start_1idx) if lora_start_1idx is not None else d_st
            self.lora_end_1idx = int(lora_end_1idx) if lora_end_1idx is not None else d_en
            self.early_cutoff_1idx = int(early_cutoff_1idx) if early_cutoff_1idx is not None else d_cut
            self.lora_units: Sequence[nn.Module] = inject_esm2_attn_lora(
                self.backbone,
                start_layer_1idx=self.lora_start_1idx,
                end_layer_1idx=self.lora_end_1idx,
                r=self.lora_r,
                alpha=self.lora_alpha,
                attn_dropout=self.attn_dropout,
                target_projs=self.target_projs,
            )
            self.n_layers = n_layers
        elif backbone_kind == "ankh3_large":
            assert isinstance(backbone, Ankh3T5EncoderBackbone)
            self.backbone = backbone
            n_layers = len(self.backbone.blocks)
            d_st, d_en, d_cut = default_lora_layer_bounds(backbone_kind, n_layers)
            self.lora_start_1idx = int(lora_start_1idx) if lora_start_1idx is not None else d_st
            self.lora_end_1idx = int(lora_end_1idx) if lora_end_1idx is not None else d_en
            self.early_cutoff_1idx = int(early_cutoff_1idx) if early_cutoff_1idx is not None else d_cut
            self.lora_units = inject_ankh3_attn_lora(
                self.backbone,
                start_layer_1idx=self.lora_start_1idx,
                end_layer_1idx=self.lora_end_1idx,
                r=self.lora_r,
                alpha=self.lora_alpha,
                attn_dropout=self.attn_dropout,
                target_projs=self.target_projs,
            )
            self.n_layers = n_layers
        elif backbone_kind == "progen3_3b":
            self.backbone = backbone
            n_layers = len(self.backbone.layers)
            d_st, d_en, d_cut = default_lora_layer_bounds(backbone_kind, n_layers)
            self.lora_start_1idx = int(lora_start_1idx) if lora_start_1idx is not None else d_st
            self.lora_end_1idx = int(lora_end_1idx) if lora_end_1idx is not None else d_en
            self.early_cutoff_1idx = int(early_cutoff_1idx) if early_cutoff_1idx is not None else d_cut
            self.lora_units = inject_progen3_attn_lora(
                self.backbone,
                start_layer_1idx=self.lora_start_1idx,
                end_layer_1idx=self.lora_end_1idx,
                r=self.lora_r,
                alpha=self.lora_alpha,
                attn_dropout=self.attn_dropout,
                target_projs=self.target_projs,
            )
            self.n_layers = n_layers
        elif backbone_kind == "esmc_600m":
            assert isinstance(backbone, ESMCBackbone)
            self.backbone = backbone
            n_layers = len(self.backbone.layers)
            d_st, d_en, d_cut = default_lora_layer_bounds(backbone_kind, n_layers)
            self.lora_start_1idx = int(lora_start_1idx) if lora_start_1idx is not None else d_st
            self.lora_end_1idx = int(lora_end_1idx) if lora_end_1idx is not None else d_en
            self.early_cutoff_1idx = int(early_cutoff_1idx) if early_cutoff_1idx is not None else d_cut
            self.lora_units = inject_esmc_attn_lora(
                self.backbone,
                start_layer_1idx=self.lora_start_1idx,
                end_layer_1idx=self.lora_end_1idx,
                r=self.lora_r,
                alpha=self.lora_alpha,
                attn_dropout=self.attn_dropout,
                target_projs=self.target_projs,
            )
            self.n_layers = n_layers
        else:
            assert isinstance(backbone, TranceptionBackbone)
            self.backbone = backbone
            n_layers = len(self.backbone.transformer.h)
            d_st, d_en, d_cut = default_lora_layer_bounds(backbone_kind, n_layers)
            self.lora_start_1idx = int(lora_start_1idx) if lora_start_1idx is not None else d_st
            self.lora_end_1idx = int(lora_end_1idx) if lora_end_1idx is not None else d_en
            self.early_cutoff_1idx = int(early_cutoff_1idx) if early_cutoff_1idx is not None else d_cut
            self.lora_units = inject_tranception_attn_lora(
                self.backbone,
                start_layer_1idx=self.lora_start_1idx,
                end_layer_1idx=self.lora_end_1idx,
                r=self.lora_r,
                alpha=self.lora_alpha,
                attn_dropout=self.attn_dropout,
                target_projs=self.target_projs,
            )
            self.n_layers = n_layers

        self.split_idx = max(0, self.lora_start_1idx - 1)

    def set_mode_train(self, is_train: bool) -> None:
        set_pangram_lora_train_mode(self.backbone, is_train)
        if self.freeze_head_completely:
            self.head.eval()
        else:
            self.head.train(is_train)

    def set_wise_scale_mult(self, alpha: float) -> None:
        set_pangram_lora_scale_mult(self.backbone, float(alpha))

    def extract_stage_b_state_dict(self) -> Dict[str, Any]:
        return {
            "lora_state_dict": extract_pangram_lora_state_dict(self.backbone),
            "head_state_dict": {k: v.detach().cpu().clone() for k, v in self.head.state_dict().items()},
        }

    def load_stage_b_state_dict(self, state: Dict[str, Any], scale_mult: float = 1.0) -> None:
        load_pangram_lora_state_dict(self.backbone, state["lora_state_dict"])
        self.head.load_state_dict(state["head_state_dict"], strict=True)
        self.set_wise_scale_mult(scale_mult)

    @torch.no_grad()
    def apply_wise_interpolation(
        self,
        head_init_sd: Dict[str, torch.Tensor],
        stage_b_state: Dict[str, Any],
        alpha: float,
    ) -> None:
        """Exact WiSE-FT interpolation at `alpha in [0, 1]` between Stage-A LP (`alpha=0`) and
        Stage-B Attention-LoRA (`alpha=1`).
        """
        a = float(alpha)
        load_pangram_lora_state_dict(self.backbone, stage_b_state["lora_state_dict"])
        head_b_sd = stage_b_state["head_state_dict"]
        blended = {}
        for k, v in head_b_sd.items():
            # Non-trainable calibration buffers (`mu_aa`, `inv_rms_*`, `mu_eos`) stay identical
            if k in ("mu_aa", "inv_rms_tok", "mu_eos", "inv_rms_eos"):
                blended[k] = v
            else:
                blended[k] = (1.0 - a) * head_init_sd[k].to(v.device, dtype=v.dtype) + a * v
        self.head.load_state_dict(blended, strict=True)
        self.set_wise_scale_mult(a)

    def build_layerwise_lora_param_groups(
        self,
        attn_lr: float = 1.2e-4,
        attn_wd: float = 0.05,
        early_lr_mult: float = 0.50,
    ) -> List[Dict[str, Any]]:
        early_attn: List[nn.Parameter] = []
        main_attn: List[nn.Parameter] = []
        st0 = max(0, self.lora_start_1idx - 1)
        en0 = min(self.n_layers, self.lora_end_1idx)

        for li in range(st0, en0):
            is_early = (li + 1) <= self.early_cutoff_1idx
            bucket = early_attn if is_early else main_attn
            if self.backbone_kind in ("esm2_650m", "esm2_3b"):
                mha = self.backbone.layers[li].self_attn
                for pname in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    mod = getattr(mha, pname, None)
                    if isinstance(mod, LoRALinear):
                        bucket.extend(p for p in mod.parameters() if p.requires_grad)
            elif self.backbone_kind == "ankh3_large":
                assert isinstance(self.backbone, Ankh3T5EncoderBackbone)
                attn = self.backbone.blocks[li].self_attn
                for attr in ("q", "k", "v", "o"):
                    mod = getattr(attn, attr, None)
                    if isinstance(mod, LoRALinear):
                        bucket.extend(p for p in mod.parameters() if p.requires_grad)
            elif self.backbone_kind == "progen3_3b":
                attn = get_progen3_layer_attn(self.backbone.layers[li])
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    mod = getattr(attn, attr, None)
                    if isinstance(mod, LoRALinear):
                        bucket.extend(p for p in mod.parameters() if p.requires_grad)
            elif self.backbone_kind == "esmc_600m":
                assert isinstance(self.backbone, ESMCBackbone)
                attn = self.backbone.layers[li].self_attn
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    mod = getattr(attn, attr, None)
                    if isinstance(mod, LoRALinear):
                        bucket.extend(p for p in mod.parameters() if p.requires_grad)
            else:
                assert isinstance(self.backbone, TranceptionBackbone)
                attn = self.backbone.transformer.h[li].attn
                for _, unit in iter_pangram_lora_units(attn):
                    bucket.extend(p for p in unit.parameters() if p.requires_grad)

        groups: List[Dict[str, Any]] = []
        if early_attn:
            groups.append({"params": early_attn, "lr": attn_lr * early_lr_mult, "weight_decay": attn_wd})
        if main_attn:
            groups.append({"params": main_attn, "lr": attn_lr, "weight_decay": attn_wd})
        return groups

    def forward_hlast_tokens(
        self,
        b_specs: Sequence[Tuple[str, str, int]],
        device: str | torch.device,
        use_bf16_autocast: bool = True,
        force_no_grad_all: bool = False,
        reverse_flags: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, List[int]]:
        """Run backbone through final normalized layer `H_last` -> `(B, T, d_emb)` float32 + `[len(s_esm)]`."""
        batch_pairs = [(f"x_{i}", sp[0]) for i, sp in enumerate(b_specs)]
        if self.backbone_kind == "progen3_3b":
            _, _, b_toks = self.batch_converter(batch_pairs, reverse_flags=reverse_flags)
        else:
            _, _, b_toks = self.batch_converter(batch_pairs)
        b_toks = b_toks.to(device, non_blocking=True)
        esm_lens = [len(sp[0]) for sp in b_specs]
        sp_idx = self.n_layers if force_no_grad_all else self.split_idx

        if self.backbone_kind in ("esm2_650m", "esm2_3b"):
            padding_mask = b_toks.eq(self.backbone.padding_idx)
            attn_pad_mask = padding_mask if bool(padding_mask.any().item()) else None
            dev_t = torch.device(device)
            amp_enabled = bool(use_bf16_autocast and dev_t.type == "cuda" and torch.cuda.is_bf16_supported())

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    x = self.backbone.embed_scale * self.backbone.embed_tokens(b_toks)
                    if self.backbone.token_dropout:
                        x = x.masked_fill((b_toks == self.backbone.mask_idx).unsqueeze(-1), 0.0)
                        mask_ratio_train = 0.15 * 0.8
                        src_lengths = (~padding_mask).sum(-1).clamp(min=1)
                        mask_ratio_obs = (b_toks == self.backbone.mask_idx).sum(-1).to(x.dtype) / src_lengths
                        x = x * ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_obs)[:, None, None]).to(x.dtype)
                    if attn_pad_mask is not None:
                        x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))
                    x = x.transpose(0, 1)  # (T, B, E)
                    for li in range(0, sp_idx):
                        x, _ = self.backbone.layers[li](
                            x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False
                        )

            if sp_idx < self.n_layers:
                x = x.detach()
                use_ckpt = torch.is_grad_enabled() and self.ckpt_every_n > 0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    for li in range(sp_idx, self.n_layers):
                        layer_mod = self.backbone.layers[li]
                        if use_ckpt and ((li - sp_idx) % self.ckpt_every_n == 0):
                            x = torch.utils.checkpoint.checkpoint(
                                lambda h, _m=layer_mod: _m(
                                    h, self_attn_padding_mask=attn_pad_mask, need_head_weights=False
                                )[0],
                                x,
                                use_reentrant=False,
                            )
                        else:
                            x, _ = layer_mod(x, self_attn_padding_mask=attn_pad_mask, need_head_weights=False)
                    h_last = self.backbone.emb_layer_norm_after(x).transpose(0, 1)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        h_last = self.backbone.emb_layer_norm_after(x).transpose(0, 1)
            return h_last.float(), esm_lens

        if self.backbone_kind == "ankh3_large":
            assert isinstance(self.backbone, Ankh3T5EncoderBackbone)
            attn_mask = b_toks.ne(ANKH3_PAD_IDX)
            h_last = self.backbone.forward_hidden(
                input_ids=b_toks,
                attention_mask=attn_mask,
                split_idx=sp_idx,
                ckpt_every_n=self.ckpt_every_n,
                use_bf16_autocast=use_bf16_autocast,
            )
            return h_last.float(), esm_lens

        if self.backbone_kind == "progen3_3b":
            dev_t = torch.device(device)
            amp_enabled = bool(use_bf16_autocast and dev_t.type == "cuda" and torch.cuda.is_bf16_supported())
            B, T = b_toks.shape
            position_ids = torch.arange(T, device=dev_t, dtype=torch.long).unsqueeze(0).expand(B, T)
            position_ids = position_ids.masked_fill(b_toks.eq(self.batch_converter.pad_idx), 0)
            sequence_ids = torch.zeros((B, T), device=dev_t, dtype=torch.long)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    x = self.backbone.embed_tokens(b_toks) + self.backbone.embed_seq_id(sequence_ids)
                    if not amp_enabled:
                        tgt_dt = get_progen3_layer_attn(self.backbone.layers[0]).q_proj.weight.dtype
                        x = x.to(tgt_dt)
                    for li in range(0, sp_idx):
                        x = self.backbone.layers[li](
                            x,
                            position_ids=position_ids,
                            past_key_value=None,
                            output_attentions=False,
                            output_router_weights=False,
                            use_cache=False,
                        )[0]

            if sp_idx < self.n_layers:
                x = x.detach()
                use_ckpt = torch.is_grad_enabled() and self.ckpt_every_n > 0
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    for li in range(sp_idx, self.n_layers):
                        layer_mod = self.backbone.layers[li]
                        if use_ckpt and ((li - sp_idx) % self.ckpt_every_n == 0):
                            x = torch.utils.checkpoint.checkpoint(
                                lambda h, _m=layer_mod, _p=position_ids: _m(
                                    h,
                                    position_ids=_p,
                                    past_key_value=None,
                                    output_attentions=False,
                                    output_router_weights=False,
                                    use_cache=False,
                                )[0],
                                x,
                                use_reentrant=False,
                            )
                        else:
                            x = layer_mod(
                                x,
                                position_ids=position_ids,
                                past_key_value=None,
                                output_attentions=False,
                                output_router_weights=False,
                                use_cache=False,
                            )[0]
                    h_last = self.backbone.norm(x)
            else:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        h_last = self.backbone.norm(x)
            _clear_megablocks_aux_loss()
            return h_last.float(), esm_lens

        if self.backbone_kind == "esmc_600m":
            assert isinstance(self.backbone, ESMCBackbone)
            attn_mask = b_toks.ne(self.backbone.pad_idx)
            h_last = self.backbone.forward_hidden(
                input_ids=b_toks,
                attention_mask=attn_mask,
                split_idx=sp_idx,
                ckpt_every_n=self.ckpt_every_n,
                use_bf16_autocast=use_bf16_autocast,
            )
            assert isinstance(h_last, torch.Tensor)
            return h_last.float(), esm_lens

        assert isinstance(self.backbone, TranceptionBackbone)
        attn_mask = b_toks.ne(TRANCEPTION_PAD_IDX)
        h_last = self.backbone.forward_hidden(
            input_ids=b_toks,
            attention_mask=attn_mask,
            split_idx=sp_idx,
            ckpt_every_n=self.ckpt_every_n,
            use_bf16_autocast=use_bf16_autocast,
        )
        return h_last.float(), esm_lens

    def gather_interior_and_eos(
        self,
        h_last_f: torch.Tensor,
        b_specs: Sequence[Tuple[str, str, int]],
        esm_lens: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Slice interior residues `tok_off .. tok_off + len(s_int)` and terminal `<eos>`/`[SEP]`
        at `len(s_esm) + 1` identically across `ESM-2` and `Tranception`.
        """
        B, T_tot, D = h_last_f.shape
        dev = h_last_f.device
        int_lens = [len(sp[1]) for sp in b_specs]
        L_max = max(1, max(int_lens))

        gather_idx = torch.zeros((B, L_max), dtype=torch.long)
        aa_mat = torch.zeros((B, L_max), dtype=torch.long)
        mask_mat = torch.zeros((B, L_max), dtype=torch.bool)
        eos_idx = torch.zeros(B, dtype=torch.long)

        prefix_extra = 1 if self.backbone_kind == "progen3_3b" else 0
        eos_offset = 3 if self.backbone_kind == "progen3_3b" else 1
        for i, ((_s_esm, s_int, tok_off), l_esm) in enumerate(zip(b_specs, esm_lens)):
            eos_idx[i] = min(T_tot - 1, l_esm + eos_offset)
            L_i = len(s_int)
            if L_i > 0:
                t0_i = tok_off + prefix_extra
                pos = torch.arange(t0_i, t0_i + L_i, dtype=torch.long).clamp(max=T_tot - 1)
                gather_idx[i, :L_i] = pos
                aa_mat[i, :L_i] = torch.tensor([AA_TO_ID[ch] for ch in s_int], dtype=torch.long)
                mask_mat[i, :L_i] = True

        g_dev = gather_idx.to(dev, non_blocking=True)
        aa_dev = aa_mat.to(dev, non_blocking=True)
        mask_dev = mask_mat.to(dev, non_blocking=True)
        eos_dev = eos_idx.to(dev, non_blocking=True)

        h_res = torch.gather(h_last_f, 1, g_dev.unsqueeze(-1).expand(-1, -1, D))
        h_eos = h_last_f.gather(1, eos_dev.view(B, 1, 1).expand(-1, 1, D)).squeeze(1)
        return h_res, h_eos, aa_dev, mask_dev

    def forward_batch_specs(
        self,
        b_specs: Sequence[Tuple[str, str, int]],
        device: str | torch.device,
        use_bf16_autocast: bool = True,
        reverse_flags: Optional[Sequence[bool]] = None,
    ) -> torch.Tensor:
        h_last_f, esm_lens = self.forward_hlast_tokens(
            b_specs=b_specs,
            device=device,
            use_bf16_autocast=use_bf16_autocast,
            force_no_grad_all=False,
            reverse_flags=reverse_flags,
        )
        h_res, h_eos, aa_dev, mask_dev = self.gather_interior_and_eos(h_last_f, b_specs, esm_lens)
        return self.head(h_res, h_eos, aa_dev, mask_dev)


# =============================================================================
# 5. Fast Single-Pass Frozen `H_last` Cache + Leak-Free Per-Fold Calibration
# =============================================================================

@dataclass
class FrozenHLastCache:
    """Compact (~2.5 GB for 115k views + 128-PC ragged tokens ~7 GB) frozen `H_last` cache enabling:
      1. Exact fold-local natural calibration (`mu_aa`, `rms_tok`, `mu_eos`, `rms_eos`) in <10 ms
         with zero test-fold leakage via the parallel-axis identity.
      2. Exact Stage-A `UniversalPangramReadout` LP warmup (`w_gate == 0`) in ~3 seconds per split,
         whose predictions match live `PangramBackboneLoRADetector` (`alpha=0`) to float32 precision!
      3. Optional frozen-backbone `128-PC` `H_last`-only `V27CleanPerTokenDetector` probe so we can
         benchmark frozen `Tranception_Large` vs frozen `ESM-2 650M` both linearly (`3.8k` params)
         and nonlinearly (`130k` params, 0 intermediate layers) on Fold 0 + 4-Arch Mini-LOAO!
    """

    d_emb: int
    n_naturals: int
    mean_h_raw: np.ndarray        # (N_views, d_emb) float32
    aa_freq: np.ndarray           # (N_views, 20) float32
    h_eos_raw: np.ndarray         # (N_views, d_emb) float32
    nat_aa_sum: np.ndarray        # (n_naturals, 20, d_emb) float32
    nat_aa_cnt: np.ndarray        # (n_naturals, 20) int32
    nat_sum_sq: np.ndarray        # (n_naturals,) float64
    nat_tok_sample: np.ndarray    # (M_sample, d_emb) float32
    nat_tok_sample_aa: np.ndarray # (M_sample,) int16
    nat_tok_sample_seq: np.ndarray # (M_sample,) int32 (index in 0..n_naturals-1 for strict fold filtering!)
    basis_k: np.ndarray           # (d_emb, K_basis) float32 global orthonormal span for compact token projection
    ragged_proj: np.ndarray       # (Total_tokens, K_basis) float16
    ragged_aa: np.ndarray         # (Total_tokens,) uint8
    view_offsets: np.ndarray      # (N_views + 1,) int64
    split_version: str = ""
    split_sha256: str = ""


def verify_frozen_hlast_cache_provenance(cache: FrozenHLastCache, expected_split_sha256: str) -> None:
    """Refuse to reuse a `FrozenHLastCache` whose `split_sha256` disagrees with (or is missing for) the active split."""
    if expected_split_sha256 and cache.split_sha256 != expected_split_sha256:
        raise RuntimeError(
            f"FrozenHLastCache provenance mismatch: cache split_sha256={cache.split_sha256!r} != "
            f"dataset split_sha256={expected_split_sha256!r}!"
        )


@torch.no_grad()
def extract_frozen_hlast_cache(
    det: PangramBackboneLoRADetector,
    view_specs: Sequence[Tuple[str, str, int]],
    n_naturals: int,
    device: str | torch.device = "cuda",
    batch_size: int = 80,
    k_basis: int = 160,
    samples_per_nat: int = 16,
    seed: int = 42,
    log_prefix: str = "",
    split_version: str = "",
    split_sha256: str = "",
) -> FrozenHLastCache:
    """Run two fast `no_grad` passes (`Pass 1`: `n_naturals` for exact per-natural AA stats & `k_basis`
    span; `Pass 2`: all `view_specs` sorted by length for exact `mean_h_raw`, `h_eos_raw`, and ragged
    `k_basis` token projections).
    """
    det.set_mode_train(False)
    det.set_wise_scale_mult(0.0)
    dev = torch.device(device)
    d_emb = det.head.d_emb
    N_views = len(view_specs)
    rng = np.random.RandomState(seed + 911)

    # Pass 1: Natural stats + token reservoir for k_basis orthonormal span
    nat_aa_sum = np.zeros((n_naturals, 20, d_emb), dtype=np.float32)
    nat_aa_cnt = np.zeros((n_naturals, 20), dtype=np.int32)
    nat_sum_sq = np.zeros(n_naturals, dtype=np.float64)
    samp_h_parts: List[np.ndarray] = []
    samp_aa_parts: List[np.ndarray] = []
    samp_seq_parts: List[np.ndarray] = []

    nat_order = np.argsort([len(view_specs[i][0]) for i in range(n_naturals)])[::-1]
    for st in range(0, n_naturals, batch_size):
        ord_sel = nat_order[st : st + batch_size]
        b_specs = [view_specs[int(i)] for i in ord_sel]
        h_last_f, esm_lens = det.forward_hlast_tokens(b_specs, device=dev, force_no_grad_all=True)
        h_res, _, aa_dev, mask_dev = det.gather_interior_and_eos(h_last_f, b_specs, esm_lens)
        h_np = h_res.cpu().numpy()
        aa_np = aa_dev.cpu().numpy()
        m_np = mask_dev.cpu().numpy()

        for bi, nat_idx in enumerate(ord_sel.tolist()):
            L_i = int(np.sum(m_np[bi]))
            if L_i <= 0:
                continue
            hi = h_np[bi, :L_i]
            ai = aa_np[bi, :L_i]
            nat_sum_sq[nat_idx] = float(np.sum(hi.astype(np.float64) ** 2))
            np.add.at(nat_aa_sum[nat_idx], ai, hi)
            np.add.at(nat_aa_cnt[nat_idx], ai, 1)

            take = min(L_i, samples_per_nat)
            pick = rng.choice(L_i, size=take, replace=False) if L_i > take else np.arange(L_i)
            samp_h_parts.append(hi[pick])
            samp_aa_parts.append(ai[pick].astype(np.int16))
            samp_seq_parts.append(np.full(len(pick), nat_idx, dtype=np.int32))

    nat_tok_sample = np.concatenate(samp_h_parts, axis=0) if samp_h_parts else np.zeros((1, d_emb), dtype=np.float32)
    nat_tok_sample_aa = np.concatenate(samp_aa_parts, axis=0) if samp_aa_parts else np.zeros(1, dtype=np.int16)
    nat_tok_sample_seq = np.concatenate(samp_seq_parts, axis=0) if samp_seq_parts else np.zeros(1, dtype=np.int32)

    # Global un-labeled span `basis_k` purely for lossless-like 160d ragged compression of H_last
    eff_k = min(int(k_basis), d_emb, max(1, len(nat_tok_sample)))
    glob_aa_cnt = np.maximum(1, nat_aa_cnt.sum(axis=0))[:, None]
    glob_mu_aa = nat_aa_sum.sum(axis=0) / glob_aa_cnt
    centered_samp = nat_tok_sample - glob_mu_aa[nat_tok_sample_aa]
    samp_t = torch.from_numpy(centered_samp).to(device=dev, dtype=torch.float32)
    samp_t = samp_t - samp_t.mean(dim=0, keepdim=True)
    if samp_t.size(0) >= eff_k and eff_k > 0:
        _, _, Vh = torch.linalg.svd(samp_t, full_matrices=False)
        basis_k_t = Vh[:eff_k].T.contiguous()  # (d_emb, eff_k)
    else:
        basis_k_t = torch.eye(d_emb, eff_k, device=dev, dtype=torch.float32)
    del samp_t
    basis_k_np = basis_k_t.cpu().numpy()

    # Pass 2: All views -> exact `mean_h_raw`, `aa_freq`, `h_eos_raw` + ragged `basis_k` projections
    lengths_int = np.array([max(1, len(sp[1])) for sp in view_specs], dtype=np.int64)
    view_offsets = np.zeros(N_views + 1, dtype=np.int64)
    np.cumsum(lengths_int, out=view_offsets[1:])
    tot_tokens = int(view_offsets[-1])

    mean_h_raw = np.zeros((N_views, d_emb), dtype=np.float32)
    aa_freq = np.zeros((N_views, 20), dtype=np.float32)
    h_eos_raw = np.zeros((N_views, d_emb), dtype=np.float32)
    ragged_proj = np.zeros((tot_tokens, eff_k), dtype=np.float16)
    ragged_aa = np.zeros(tot_tokens, dtype=np.uint8)

    all_order = np.argsort([len(sp[0]) for sp in view_specs])[::-1]
    last_log = 0
    for st in range(0, N_views, batch_size):
        ord_sel = all_order[st : st + batch_size]
        b_specs = [view_specs[int(i)] for i in ord_sel]
        h_last_f, esm_lens = det.forward_hlast_tokens(b_specs, device=dev, force_no_grad_all=True)
        h_res, h_eos, aa_dev, mask_dev = det.gather_interior_and_eos(h_last_f, b_specs, esm_lens)

        mask_f = mask_dev.unsqueeze(-1).float()
        lens_b = mask_f.sum(dim=1).clamp(min=1.0)
        mean_b = ((h_res * mask_f).sum(dim=1) / lens_b).cpu().numpy()
        eos_b = h_eos.cpu().numpy()
        proj_b = (h_res @ basis_k_t).to(torch.float16).cpu().numpy()
        aa_b = aa_dev.cpu().numpy()
        m_b = mask_dev.cpu().numpy()

        for bi, v_idx in enumerate(ord_sel.tolist()):
            mean_h_raw[v_idx] = mean_b[bi]
            h_eos_raw[v_idx] = eos_b[bi]
            L_act = len(view_specs[v_idx][1])
            o0, o1 = int(view_offsets[v_idx]), int(view_offsets[v_idx + 1])
            if L_act > 0:
                ai = aa_b[bi, :L_act]
                bc = np.bincount(ai, minlength=20).astype(np.float32)
                aa_freq[v_idx] = bc / float(L_act)
                ragged_proj[o0:o1] = proj_b[bi, :L_act]
                ragged_aa[o0:o1] = ai.astype(np.uint8)
            else:
                ragged_proj[o0:o1] = 0.0
                ragged_aa[o0:o1] = 0

        done = min(N_views, st + batch_size)
        if log_prefix and (done - last_log >= 25000 or done == N_views):
            print(f"{log_prefix} frozen H_last stream: {done:,}/{N_views:,} views", flush=True)
            last_log = done

    det.set_wise_scale_mult(1.0)
    return FrozenHLastCache(
        d_emb=d_emb,
        n_naturals=n_naturals,
        mean_h_raw=mean_h_raw,
        aa_freq=aa_freq,
        h_eos_raw=h_eos_raw,
        nat_aa_sum=nat_aa_sum,
        nat_aa_cnt=nat_aa_cnt,
        nat_sum_sq=nat_sum_sq,
        nat_tok_sample=nat_tok_sample,
        nat_tok_sample_aa=nat_tok_sample_aa,
        nat_tok_sample_seq=nat_tok_sample_seq,
        basis_k=basis_k_np,
        ragged_proj=ragged_proj,
        ragged_aa=ragged_aa,
        view_offsets=view_offsets,
        split_version=str(split_version),
        split_sha256=str(split_sha256),
    )


def fit_fold_calibration_from_hlast_cache(
    cache: FrozenHLastCache,
    nat_train_local: np.ndarray,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """Compute exact fold-local `(mu_aa, rms_tok, mu_eos, rms_eos)` strictly on `nat_train_local`
    (`0 .. n_naturals - 1`), with zero test-fold leakage!
    """
    idx = np.asarray(nat_train_local, dtype=np.int64)
    sum_aa = cache.nat_aa_sum[idx].astype(np.float64).sum(axis=0)  # (20, d_emb)
    cnt_aa = cache.nat_aa_cnt[idx].astype(np.float64).sum(axis=0)  # (20,)
    tot_tok = max(1.0, float(np.sum(cnt_aa)))
    glob_mean = sum_aa.sum(axis=0) / tot_tok

    mu_aa = np.zeros_like(sum_aa, dtype=np.float64)
    for a in range(20):
        if cnt_aa[a] >= 1.0:
            mu_aa[a] = sum_aa[a] / cnt_aa[a]
        else:
            mu_aa[a] = glob_mean

    # Exact parallel-axis identity: sum ||x - mu_a||^2 = sum ||x||^2 - sum_a N_a ||mu_a||^2
    tot_sq = float(np.sum(cache.nat_sum_sq[idx]))
    centered_sq = max(1e-6, tot_sq - float(np.sum(cnt_aa[:, None] * (mu_aa ** 2))))
    rms_tok = math.sqrt(centered_sq / (tot_tok * float(cache.d_emb)))

    eos_tr = cache.h_eos_raw[idx].astype(np.float64)
    mu_eos = eos_tr.mean(axis=0)
    rms_eos = math.sqrt(max(1e-6, float(np.mean((eos_tr - mu_eos) ** 2))))
    return mu_aa.astype(np.float32), float(rms_tok), mu_eos.astype(np.float32), float(rms_eos)


def materialize_fold_hlast_pca_tensors(
    cache: FrozenHLastCache,
    nat_train_local: np.ndarray,
    view_indices: np.ndarray,
    n_pcs: int = 128,
    max_len: int = 497,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Materialize fold-fitted `n_pcs` per-AA-centered `H_last` token features `(M, L_max, n_pcs)`
    strictly using `nat_train_local` statistics so `V27CleanPerTokenDetector` can benchmark frozen
    `H_last` nonlinearly with zero intermediate-layer taps.
    """
    mu_aa, _, _, _ = fit_fold_calibration_from_hlast_cache(cache, nat_train_local)
    nat_set = np.zeros(cache.n_naturals, dtype=bool)
    nat_set[np.asarray(nat_train_local, dtype=np.int64)] = True
    keep_s = nat_set[cache.nat_tok_sample_seq]
    samp_c = cache.nat_tok_sample[keep_s] - mu_aa[cache.nat_tok_sample_aa[keep_s]]
    if len(samp_c) < 4:
        samp_c = cache.nat_tok_sample - mu_aa[cache.nat_tok_sample_aa]

    dev = torch.device(device)
    B_k = torch.from_numpy(cache.basis_k).to(device=dev, dtype=torch.float32)  # (d_emb, K)
    samp_k = (torch.from_numpy(samp_c).to(device=dev, dtype=torch.float32)) @ B_k  # (M_s, K)
    m_k = samp_k.mean(dim=0, keepdim=True)
    samp_kc = samp_k - m_k
    eff_pcs = min(int(n_pcs), samp_kc.size(1), max(1, samp_kc.size(0)))
    _, S, Vh = torch.linalg.svd(samp_kc, full_matrices=False)
    W_k = Vh[:eff_pcs].T.contiguous()  # (K, eff_pcs)
    sd = (S[:eff_pcs] / math.sqrt(max(1, samp_kc.size(0) - 1))).clamp(min=1e-4)
    W_scaled = (W_k / sd.unsqueeze(0)).cpu().numpy()  # (K, eff_pcs)
    m_k_np = m_k.squeeze(0).cpu().numpy()
    mu_aa_k = mu_aa @ cache.basis_k  # (20, K)
    shift_by_aa = (mu_aa_k + m_k_np[None, :]) @ W_scaled  # (20, eff_pcs)
    del samp_k, samp_kc

    M = len(view_indices)
    v_arr = np.asarray(view_indices, dtype=np.int64)
    lens = np.minimum(max_len, cache.view_offsets[v_arr + 1] - cache.view_offsets[v_arr])
    L_lim = int(max(1, np.max(lens))) if M > 0 else 1

    tok_out = np.zeros((M, L_lim, eff_pcs), dtype=np.float32)
    mask_out = np.zeros((M, L_lim), dtype=bool)
    for row_i, vi in enumerate(v_arr.tolist()):
        o0 = int(cache.view_offsets[vi])
        o1 = min(int(cache.view_offsets[vi + 1]), o0 + L_lim)
        Li = o1 - o0
        if Li <= 0:
            continue
        p_raw = cache.ragged_proj[o0:o1].astype(np.float32)
        a_i = cache.ragged_aa[o0:o1]
        tok_out[row_i, :Li] = (p_raw @ W_scaled) - shift_by_aa[a_i]
        mask_out[row_i, :Li] = True

    return torch.from_numpy(tok_out), torch.from_numpy(mask_out)
