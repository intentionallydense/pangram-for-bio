#!/usr/bin/env python3
"""Unit & Parity Tests for ESMC-600M (`biohub/ESMC-600M`) v4.4 Frozen + All-Layer Attention-LoRA Pipeline."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import CANONICAL_AA_STR  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_esmc_v44_frozen as ef  # noqa: E402
import train_esmc_v44_lora as el  # noqa: E402
from v4_split_loader import NAT_STRATA_ORDER, V4Dataset  # noqa: E402


# =============================================================================
# Independent Official Reference Implementation (from evolutionaryscale/esm)
# =============================================================================

class _OfficialFusedEsmcRef(nn.Module):
    """Exact copy of `esm.models.esmc.{layers,model}` fused-weight forward math for parity testing."""

    def __init__(self, cfg: pld.ESMCConfigLite):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        h = cfg.num_attention_heads
        hd = cfg.head_dim
        ffn_h = cfg.intermediate_size
        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.blocks = nn.ModuleList()
        self.scaling_factor = math.sqrt(cfg.num_hidden_layers / 36.0) if cfg.scale_residue else 1.0
        for _ in range(cfg.num_hidden_layers):
            blk = nn.Module()
            blk.attn_ln_w = nn.Parameter(torch.ones(d))
            blk.attn_ln_b = nn.Parameter(torch.zeros(d))
            blk.qkv_w = nn.Parameter(torch.randn(3 * d, d) * 0.02)
            blk.q_ln = nn.LayerNorm(d, bias=False)
            blk.k_ln = nn.LayerNorm(d, bias=False)
            blk.out_proj = nn.Linear(d, d, bias=False)
            blk.ffn_ln_w = nn.Parameter(torch.ones(d))
            blk.ffn_ln_b = nn.Parameter(torch.zeros(d))
            blk.fc1_w = nn.Parameter(torch.randn(2 * ffn_h, d) * 0.02)
            blk.fc2_w = nn.Parameter(torch.randn(d, ffn_h) * 0.02)
            self.blocks.append(blk)
        self.norm = nn.LayerNorm(d, bias=False)
        self.lm_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Linear(d, cfg.vocab_size),
        )
        self.n_heads = h
        self.head_dim = hd

    def _rotary(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, H, D = q.shape
        inv_freq = 1.0 / (self.cfg.rope_theta ** (torch.arange(0, D, 2, device=q.device, dtype=torch.float32) / D))
        t = torch.arange(L, device=q.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1).view(1, L, 1, D).to(q.dtype)
        sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1).view(1, L, 1, D).to(q.dtype)

        def rot_half(z: torch.Tensor) -> torch.Tensor:
            z1, z2 = z.chunk(2, dim=-1)
            return torch.cat((-z2, z1), dim=-1)

        return q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin

    def to_published_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "esmc.embed_tokens.weight": self.embed.weight.detach().clone(),
            "esmc.norm.weight": self.norm.weight.detach().clone(),
            "lm_head.dense.weight": self.lm_head[0].weight.detach().clone(),
            "lm_head.dense.bias": self.lm_head[0].bias.detach().clone(),
            "lm_head.layer_norm.weight": self.lm_head[2].weight.detach().clone(),
            "lm_head.layer_norm.bias": self.lm_head[2].bias.detach().clone(),
            "lm_head.decoder.weight": self.lm_head[3].weight.detach().clone(),
            "lm_head.decoder.bias": self.lm_head[3].bias.detach().clone(),
        }
        for i, blk in enumerate(self.blocks):
            qw, kw, vw = torch.chunk(blk.qkv_w.detach(), 3, dim=0)
            gw, uw = torch.chunk(blk.fc1_w.detach(), 2, dim=0)
            p = f"esmc.layers.{i}."
            sd[f"{p}input_layernorm.weight"] = blk.attn_ln_w.detach().clone()
            sd[f"{p}input_layernorm.bias"] = blk.attn_ln_b.detach().clone()
            sd[f"{p}self_attn.q_proj.weight"] = qw.clone()
            sd[f"{p}self_attn.k_proj.weight"] = kw.clone()
            sd[f"{p}self_attn.v_proj.weight"] = vw.clone()
            sd[f"{p}self_attn.o_proj.weight"] = blk.out_proj.weight.detach().clone()
            sd[f"{p}self_attn.q_norm.weight"] = blk.q_ln.weight.detach().clone()
            sd[f"{p}self_attn.k_norm.weight"] = blk.k_ln.weight.detach().clone()
            sd[f"{p}post_attention_layernorm.weight"] = blk.ffn_ln_w.detach().clone()
            sd[f"{p}post_attention_layernorm.bias"] = blk.ffn_ln_b.detach().clone()
            sd[f"{p}mlp.gate_proj.weight"] = gw.clone()
            sd[f"{p}mlp.up_proj.weight"] = uw.clone()
            sd[f"{p}mlp.down_proj.weight"] = blk.fc2_w.detach().clone()
        return sd

    def to_fused_legacy_state_dict(self) -> Dict[str, torch.Tensor]:
        sd: Dict[str, torch.Tensor] = {
            "embed.weight": self.embed.weight.detach().clone(),
            "transformer.norm.weight": self.norm.weight.detach().clone(),
            "sequence_head.0.weight": self.lm_head[0].weight.detach().clone(),
            "sequence_head.0.bias": self.lm_head[0].bias.detach().clone(),
            "sequence_head.2.weight": self.lm_head[2].weight.detach().clone(),
            "sequence_head.2.bias": self.lm_head[2].bias.detach().clone(),
            "sequence_head.3.weight": self.lm_head[3].weight.detach().clone(),
            "sequence_head.3.bias": self.lm_head[3].bias.detach().clone(),
        }
        for i, blk in enumerate(self.blocks):
            p = f"transformer.blocks.{i}."
            sd[f"{p}attn.layernorm_qkv.layer_norm_weight"] = blk.attn_ln_w.detach().clone()
            sd[f"{p}attn.layernorm_qkv.layer_norm_bias"] = blk.attn_ln_b.detach().clone()
            sd[f"{p}attn.layernorm_qkv.weight"] = blk.qkv_w.detach().clone()
            sd[f"{p}attn.q_ln.weight"] = blk.q_ln.weight.detach().clone()
            sd[f"{p}attn.k_ln.weight"] = blk.k_ln.weight.detach().clone()
            sd[f"{p}attn.out_proj.weight"] = blk.out_proj.weight.detach().clone()
            sd[f"{p}ffn.layer_norm_weight"] = blk.ffn_ln_w.detach().clone()
            sd[f"{p}ffn.layer_norm_bias"] = blk.ffn_ln_b.detach().clone()
            sd[f"{p}ffn.fc1_weight"] = blk.fc1_w.detach().clone()
            sd[f"{p}ffn.fc2_weight"] = blk.fc2_w.detach().clone()
        return sd

    def forward(self, input_ids: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        bool_mask = input_ids.ne(self.cfg.pad_token_id)
        seq_id = None if bool(bool_mask.all().item()) else bool_mask[:, None, None, :]
        x = self.embed(input_ids)
        hs = [x]
        B, L, D = x.shape
        for blk in self.blocks:
            h_ln = F.layer_norm(x, (D,), blk.attn_ln_w, blk.attn_ln_b, 1e-5)
            qkv = F.linear(h_ln, blk.qkv_w)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = blk.q_ln(q).to(q.dtype).view(B, L, self.n_heads, self.head_dim)
            k = blk.k_ln(k).to(k.dtype).view(B, L, self.n_heads, self.head_dim)
            v = v.view(B, L, self.n_heads, self.head_dim)
            q, k = self._rotary(q, k)
            ctx = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), seq_id)
            attn_out = blk.out_proj(ctx.transpose(1, 2).reshape(B, L, D))
            x = x + attn_out / self.scaling_factor

            h_f = F.layer_norm(x, (D,), blk.ffn_ln_w, blk.ffn_ln_b, 1e-5)
            x1, x2 = F.linear(h_f, blk.fc1_w).chunk(2, dim=-1)
            ffn_out = F.linear(F.silu(x1) * x2, blk.fc2_w)
            x = x + ffn_out / self.scaling_factor
            hs.append(x)
        norm_x = self.norm(x)
        hs[-1] = norm_x
        logits = self.lm_head(norm_x)
        return hs, logits


# =============================================================================
# Tests
# =============================================================================

def test_esmc_reference_parity() -> None:
    torch.manual_seed(123)
    cfg = pld.ESMCConfigLite(
        vocab_size=64, hidden_size=48, num_attention_heads=6, num_hidden_layers=4, intermediate_size=128
    )
    ref = _OfficialFusedEsmcRef(cfg).eval()
    bc = pld.ESMCBatchConverter()
    _, _, toks = bc([("s0", "MKTAYIAKQRQISFVKSHFSRQ"), ("s1", "ACDEFGHIKLM"), ("s2", "WCMHYFNPQK")])

    with torch.no_grad():
        ref_hs, ref_logits = ref(toks)

    for layout_name, raw_sd in [
        ("published", ref.to_published_state_dict()),
        ("legacy_fused", ref.to_fused_legacy_state_dict()),
    ]:
        ours = pld.ESMCBackbone(cfg, include_lm_head=True).eval()
        mapped = pld.map_hf_esmc_state_dict(raw_sd, cfg, include_lm_head=True)
        ours.load_state_dict(mapped, strict=True)
        with torch.no_grad():
            out = ours.forward_hidden(
                toks, split_idx=cfg.num_hidden_layers, repr_layers=list(range(cfg.num_hidden_layers + 1)), return_logits=True
            )
            assert isinstance(out, dict)
            for l_idx in range(cfg.num_hidden_layers + 1):
                d_h = float((ref_hs[l_idx] - out["representations"][l_idx]).abs().max().item())
                assert d_h < 1e-5, f"[{layout_name}] L{l_idx} parity diff={d_h}"
            d_l = float((ref_logits - out["logits"]).abs().max().item())
            assert d_l < 1e-5, f"[{layout_name}] lm_head parity diff={d_l}"
    print("[PASS] test_esmc_reference_parity (both published & legacy fused layouts, diff < 1e-5)")


def test_esmc_padding_invariance() -> None:
    torch.manual_seed(7)
    cfg = pld.ESMCConfigLite(
        vocab_size=64, hidden_size=48, num_attention_heads=6, num_hidden_layers=4, intermediate_size=128
    )
    m = pld.ESMCBackbone(cfg, include_lm_head=True).eval()
    bc = pld.ESMCBatchConverter()
    s_short = "ACDEFGHIKLMNP"
    s_long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ"
    _, _, t_solo = bc([("short", s_short)])
    _, _, t_pair = bc([("long", s_long), ("short", s_short)])
    with torch.no_grad():
        o_solo = m.forward_hidden(t_solo, split_idx=4, repr_layers=[2, 4], return_logits=True)
        o_pair = m.forward_hidden(t_pair, split_idx=4, repr_layers=[2, 4], return_logits=True)
        L = t_solo.size(1)
        dh = float((o_solo["last_hidden_state"][0, :L] - o_pair["last_hidden_state"][1, :L]).abs().max().item())
        dl = float((o_solo["logits"][0, :L] - o_pair["logits"][1, :L]).abs().max().item())
        assert dh < 1e-5 and dl < 1e-5, f"Padding invariance failed: dh={dh}, dl={dl}"
    print(f"[PASS] test_esmc_padding_invariance (dh={dh:.2e}, dl={dl:.2e})")


def test_esmc_batch_converter_and_gather() -> None:
    bc = pld.ESMCBatchConverter()
    assert bc.cls_idx == 0 and bc.pad_idx == 1 and bc.eos_idx == 2 and bc.unk_idx == 3 and bc.mask_idx == 32
    assert len(pld.ESMC_AA20_TOKEN_IDS) == 20
    for i, aa in enumerate(CANONICAL_AA_STR):
        assert pld.ESMC_AA20_TOKEN_IDS[i] == bc.vocab[aa]
    _, _, toks = bc([("a", "ACDE"), ("b", "MKTAYIAK")])
    assert toks.shape == (2, 10)
    assert toks[0, 0] == 0 and toks[0, 5] == 2 and (toks[0, 6:] == 1).all()
    assert toks[1, 0] == 0 and toks[1, 9] == 2

    cfg = pld.ESMCConfigLite(vocab_size=64, hidden_size=32, num_attention_heads=4, num_hidden_layers=3, intermediate_size=64)
    m = pld.ESMCBackbone(cfg, include_lm_head=False)
    head = pld.UniversalPangramReadout(d_emb=32, readout_mode="pooled_plus_eos")
    det = pld.PangramBackboneLoRADetector("esmc_600m", m, bc, head, lora_start_1idx=1, lora_end_1idx=3, lora_r=4, lora_alpha=8.0)
    specs = [("AAMKTAYAA", "MKTAY", 3), ("GGACDEFGG", "ACDEF", 3)]
    h_last, esm_lens = det.forward_hlast_tokens(specs, device="cpu", use_bf16_autocast=False, force_no_grad_all=True)
    h_res, h_eos, aa_dev, mask_dev = det.gather_interior_and_eos(h_last, specs, esm_lens)
    assert h_res.shape == (2, 5, 32) and h_eos.shape == (2, 32)
    assert torch.equal(h_eos[0], h_last[0, len("AAMKTAYAA") + 1])
    assert torch.equal(h_res[0], h_last[0, 3:8])
    print("[PASS] test_esmc_batch_converter_and_gather")


def test_esmc_lora_injection_grads_and_wise() -> None:
    torch.manual_seed(99)
    cfg = pld.ESMCConfigLite(vocab_size=64, hidden_size=48, num_attention_heads=6, num_hidden_layers=4, intermediate_size=128)
    bc = pld.ESMCBatchConverter()

    for ckpt_n in (0, 2):
        m = pld.ESMCBackbone(cfg, include_lm_head=True)
        # Ensure forbidden targets raise
        try:
            pld.inject_esmc_attn_lora(m, start_layer_1idx=1, end_layer_1idx=4, r=4, alpha=8.0, target_projs=("q_proj", "mlp"))
            raise AssertionError("Expected ValueError for non-attention target!")
        except ValueError:
            pass

        head = pld.UniversalPangramReadout(d_emb=48, readout_mode="pooled_plus_eos")
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="esmc_600m",
            backbone=m,
            batch_converter=bc,
            head=head,
            lora_start_1idx=1,
            lora_end_1idx=4,
            early_cutoff_1idx=2,
            lora_r=4,
            lora_alpha=8.0,
            attn_dropout=0.10,
            ckpt_every_n=ckpt_n,
        )
        groups = det.build_layerwise_lora_param_groups(attn_lr=2.8e-4, attn_wd=0.05, early_lr_mult=0.75)
        assert len(groups) == 2 and abs(groups[0]["lr"] - 2.8e-4 * 0.75) < 1e-12 and abs(groups[1]["lr"] - 2.8e-4) < 1e-12
        # 4 layers * 4 projs * 2 matrices * (48 * 4) = 6144
        n_lp = sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad)
        assert n_lp == 4 * 4 * 2 * 48 * 4, f"Unexpected LoRA param count: {n_lp}"

        specs = [("AAMKTAYIAKQRQISAA", "MKTAYIAKQRQIS", 3), ("GGACDEFGG", "ACDEF", 3)]
        det.set_mode_train(True)
        logits = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
        assert torch.isfinite(logits).all()
        logits.pow(2).mean().backward()

        g0 = det.backbone.layers[0].self_attn.q_proj.lora_B.grad
        g3 = det.backbone.layers[3].self_attn.o_proj.lora_B.grad
        assert g0 is not None and torch.isfinite(g0).all() and float(g0.abs().sum()) > 0
        assert g3 is not None and torch.isfinite(g3).all() and float(g3.abs().sum()) > 0
        assert det.backbone.embed_tokens.weight.grad is None
        assert det.backbone.norm.weight.grad is None
        assert det.backbone.lm_head is not None and all(p.grad is None for p in det.backbone.lm_head.parameters())
        for lyr in det.backbone.layers:
            assert all((not p.requires_grad and p.grad is None) for p in lyr.mlp.parameters())
            for ln in (lyr.input_layernorm, lyr.post_attention_layernorm, lyr.self_attn.q_norm, lyr.self_attn.k_norm):
                assert all((not p.requires_grad and p.grad is None) for p in ln.parameters())

        # Exact WiSE-FT scale_mult=0.0 equivalence to zero LoRA
        det.set_mode_train(False)
        with torch.no_grad():
            for _, u in pld.iter_pangram_lora_units(det.backbone):
                u.lora_B.data.normal_(0.0, 0.1)
            det.set_wise_scale_mult(1.0)
            l_one = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
            det.set_wise_scale_mult(0.0)
            l_zero = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
            assert float((l_one - l_zero).abs().max()) > 1e-4
    print("[PASS] test_esmc_lora_injection_grads_and_wise (ckpt=0 & ckpt=2)")


def _make_mini_v4_dataset() -> V4Dataset:
    rng = np.random.default_rng(42)
    aas = list(CANONICAL_AA_STR)

    def rseq(n: int) -> str:
        return "".join(rng.choice(aas, size=n).tolist())

    # 80 bg_nat (4 strata * 5 folds * 2 subfolds * 2) + 40 syn (2 cells * 5 folds * 2 subfolds * 2)
    n_nat = 80
    n_syn = 40
    N = n_nat + n_syn
    seqs = [rseq(int(rng.integers(24, 38))) for _ in range(N)]
    view_specs = [(s, s[2:-2], 3) for s in seqs]

    roles = ["bg_nat"] * n_nat + ["syn"] * n_syn
    labels = np.array([0] * n_nat + [1] * n_syn, dtype=np.int8)
    nat_strata: List[str] = []
    nat_strata_ids: List[int] = []
    cells: List[str] = []
    archs: List[str] = []
    conds: List[str] = []
    fam_groups: List[str] = []
    waves: List[str] = []
    folds: List[int] = []
    subfolds: List[int] = []
    shards: List[int] = []

    for i in range(n_nat):
        sid = i % 4
        fi = (i // 4) % 5
        sf = (i // 20) % 2
        nat_strata.append(NAT_STRATA_ORDER[sid])
        nat_strata_ids.append(sid)
        cells.append("")
        archs.append("Natural")
        conds.append("natural")
        fam_groups.append("")
        waves.append("nat12k")
        folds.append(fi)
        subfolds.append(sf)
        shards.append(2 * fi + sf)

    cell_defs = [
        ("ProteinMPNN", "ProteinMPNN", "structure", "neutral_other"),
        ("poet2_homolog", "PoET-2", "homolog", "neutral_other"),
    ]
    for j in range(n_syn):
        c_nm, a_nm, cd_nm, fg_nm = cell_defs[j % 2]
        fi = (j // 2) % 5
        sf = (j // 10) % 2
        nat_strata.append("")
        nat_strata_ids.append(-1)
        cells.append(c_nm)
        archs.append(a_nm)
        conds.append(cd_nm)
        fam_groups.append(fg_nm)
        waves.append("wave72")
        folds.append(fi)
        subfolds.append(sf)
        shards.append(2 * fi + sf)

    return V4Dataset(
        split_dir=V4_DIR,
        metadata={"n_folds": 5, "n_subfolds": 2, "n_shards": 10},
        all_seqs=seqs,
        seq_shas=[f"sha_{i}" for i in range(N)],
        labels=labels,
        roles=roles,
        cells=cells,
        archs=archs,
        conditionings=conds,
        family_groups=fam_groups,
        waves=waves,
        nat_strata=nat_strata,
        nat_strata_ids=np.array(nat_strata_ids, dtype=np.int64),
        template_kinds=[""] * N,
        template_ids=[""] * N,
        component_ids=np.arange(N, dtype=np.int64),
        shards=np.array(shards, dtype=np.int64),
        folds=np.array(folds, dtype=np.int64),
        subfolds=np.array(subfolds, dtype=np.int64),
        cell_names=["ProteinMPNN", "poet2_homolog"],
        cell_to_arch={"ProteinMPNN": "ProteinMPNN", "poet2_homolog": "PoET-2"},
        cell_to_cond={"ProteinMPNN": "structure", "poet2_homolog": "homolog"},
        cell_to_family={"ProteinMPNN": "neutral_other", "poet2_homolog": "neutral_other"},
        family_slices={"neutral_19": ["ProteinMPNN", "poet2_homolog"], "non_esm_23": ["ProteinMPNN", "poet2_homolog"]},
        syn_to_nat_idx={},
        view_specs=view_specs,
        crop_view_of=np.full(N, -1, dtype=np.int64),
        split_version="v4.4-test",
        split_sha256="0" * 64,
    )


def test_esmc_lp_ft_equivalence_and_end_to_end() -> None:
    torch.manual_seed(17)
    cfg = pld.ESMCConfigLite(vocab_size=64, hidden_size=48, num_attention_heads=6, num_hidden_layers=3, intermediate_size=128)
    base_m = pld.ESMCBackbone(cfg, include_lm_head=True).eval()
    base_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
    bc = pld.ESMCBatchConverter()

    def _loader_lora(dev: str) -> Tuple[pld.ESMCBackbone, pld.ESMCBatchConverter]:
        m = pld.ESMCBackbone(cfg, include_lm_head=False).eval()
        m.load_state_dict({k: v for k, v in base_sd.items() if not k.startswith("lm_head.")}, strict=True)
        return m.to(dev), bc

    def _loader_frozen(_mid: str, dev: str) -> Tuple[pld.ESMCBackbone, pld.ESMCBatchConverter, List[int], int, int]:
        m = pld.ESMCBackbone(cfg, include_lm_head=True).eval()
        m.load_state_dict(base_sd, strict=True)
        return m.to(dev), bc, list(pld.ESMC_AA20_TOKEN_IDS), cfg.hidden_size, cfg.num_hidden_layers

    ds = _make_mini_v4_dataset()

    # 1. Exact algebraic LP-FT equivalence between cached HLastSummaryCache and live ESMC detector
    hcache = el.extract_esmc_hlast_summary_cache(ds, devices=["cpu"], batch_size=16, esmc_loader_fn=_loader_lora)
    head = pld.UniversalPangramReadout(d_emb=48, eos_weight=0.35, readout_mode="pooled_plus_eos").eval()
    mu_aa, inv_rms_tok, mu_eos, inv_rms_eos = pld.fit_fold_calibration_from_hlast_cache(
        hcache, np.arange(16, dtype=np.int64)
    )
    head.set_fold_natural_stats(mu_aa, inv_rms_tok, mu_eos, inv_rms_eos)
    torch.manual_seed(5)
    head.w_cls.weight.data.normal_(0, 0.2)
    head.w_cls.bias.data.fill_(0.1)
    head.w_eos.weight.data.normal_(0, 0.2)
    head.w_gate.weight.data.zero_()

    m_live, bc_live = _loader_lora("cpu")
    det = pld.PangramBackboneLoRADetector(
        "esmc_600m", m_live, bc_live, head, lora_start_1idx=1, lora_end_1idx=3, lora_r=2, lora_alpha=4.0
    )
    det.set_mode_train(False)
    det.set_wise_scale_mult(0.0)
    with torch.no_grad():
        s_cached = head.forward_from_means(
            torch.from_numpy(hcache.mean_h_raw[:10]),
            torch.from_numpy(hcache.aa_freq[:10]),
            torch.from_numpy(hcache.h_eos_raw[:10]),
        )
        s_live = det.forward_batch_specs(ds.view_specs[:10], device="cpu", use_bf16_autocast=False)
        diff = float((s_cached - s_live).abs().max().item())
        assert diff < 1e-4, f"LP-FT algebraic equivalence violated: diff={diff:.6e}"

    # 2. Frozen extraction + QR([mu_ref; V_top]) orthogonal-residual identity check
    cache_fr = ef.extract_esmc_multilayer_cache(
        ds=ds,
        layers=[1, 2, 3],
        device="cpu",
        batch_size=16,
        k_basis=36,
        samples_per_nat=8,
        basis_n_nat=16,
        basis_exclude_folds=(0,),
        esmc_loader_fn=_loader_frozen,
    )
    assert cache_fr.d_emb == 48 and cache_fr.layers == [1, 2, 3]
    assert cache_fr.lp20_cpu.shape[0] == len(ds.all_seqs) and cache_fr.lp20_cpu.shape[2] == 20
    assert torch.isfinite(cache_fr.lp20_cpu.float()).all()
    for l in [1, 2, 3]:
        B_l = cache_fr.B_by_layer[l]
        mu_l = cache_fr.mu_ref_by_layer[l]
        mu_perp = float((mu_l - (mu_l @ B_l) @ B_l.T).norm().item())
        assert mu_perp < 1e-4, f"L{l} mu_ref not in span(B_l): ||P_perp(mu_ref)||={mu_perp:.3e}"

    # 3. End-to-end Stage-A LP + Stage-B LoRA + checkpoint save + aggregate on mini dataset
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "esmc_lora_mini"
        args = el.build_arg_parser().parse_args([
            "--out-dir", str(out_dir),
            "--esmc-frozen-dir", str(Path(td) / "no_frozen"),
            "--folds", "0",
            "--gen-protocols", "",
            "--lp-seeds", "1",
            "--lp-epochs", "2",
            "--lp-batch-size", "16",
            "--lora-ranks", "2",
            "--lora-epochs", "1",
            "--lora-micro-batch-size", "8",
            "--lora-effective-batch-size", "16",
            "--lora-eval-batch-size", "16",
            "--lora-wise-alphas", "0.50",
            "--lora-start-layer", "1",
            "--lora-early-cutoff", "1",
            "--skip-split-gate",
        ])
        el.run_phase_lp(ds, args, devices=["cpu"], out_dir=out_dir, esmc_loader_fn=_loader_lora)
        el.run_phase_lora(ds, args, devices=["cpu"], out_dir=out_dir, esmc_loader_fn=_loader_lora)
        rep = el.run_phase_aggregate(ds, args, out_dir=out_dir)
        assert rep.is_file() and (out_dir / "sweep_summary.json").is_file()
        assert (out_dir / "oof_predictions_esmc_lora_v44.tsv").is_file()
        ckpt_p = out_dir / "checkpoints" / "main_r2_fold0_ckpt.pt"
        assert ckpt_p.is_file()
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ck["backbone_kind"] == "esmc_600m" and ck["split_sha256"] == ds.split_sha256
        assert "bestep_oob_calibration" in ck and "bestwise_oob_calibration" in ck
        assert "oob_nat_mean_bal" in ck["bestep_oob_calibration"]
        lora_pt = torch.load(out_dir / "lora" / "main_r2_fold0.pt", map_location="cpu", weights_only=False)
        assert "oob_nat_strata" in lora_pt

        # 4. End-to-end frozen Stage-1 GREEDY (--fixed-layers "") + Stage-2 export + factorial aggregate
        fr_dir = Path(td) / "esmc_fr_mini"
        args_fr = ef.build_arg_parser().parse_args([
            "--out-dir", str(fr_dir),
            "--layers", "1,2,3",
            "--fixed-layers", "",
            "--greedy-seeds", "1",
            "--stage1-k-basis", "36",
            "--n-pcs", "16",
            "--k-basis", "36",
            "--samples-per-nat", "8",
            "--extract-batch-size", "16",
            "--folds", "0",
            "--seeds", "1",
            "--gen-protocols", "",
            "--head-d-model", "16",
            "--head-epochs", "1",
            "--head-batch-size", "16",
            "--head-n-heads", "2",
            "--skip-split-gate",
        ])
        orig_load = ef.load_v4_dataset
        try:
            ef.load_v4_dataset = lambda *a, **kw: ds  # type: ignore[assignment]
            ef.run_esmc_frozen_study(args_fr, esmc_loader_fn=_loader_frozen)
        finally:
            ef.load_v4_dataset = orig_load  # type: ignore[assignment]
        assert (fr_dir / "stage1_greedy" / "stage1_greedy_summary.json").is_file()
        assert (fr_dir / "factorial_report.txt").is_file()
        assert "ESMC-600M" in (fr_dir / "factorial_report.txt").read_text(encoding="utf-8")
        assert (fr_dir / "factorial_summary.json").is_file()
        assert (fr_dir / "oof_predictions_head_2x2.tsv").is_file()
        fr_ckpts = list((fr_dir / "checkpoints").glob("fold0__*_ckpt.pt"))
        assert len(fr_ckpts) == 1
        fck = torch.load(fr_ckpts[0], map_location="cpu", weights_only=False)
        assert fck["backbone"] == "esmc_600m" and fck["split_sha256"] == ds.split_sha256
        assert "oob_calibration" in fck and "preprocessor" in fck

        # 5. Cross-paradigm 5-way comparison unit test (uniform OOB-Z + fail-closed missing cal)
        base_root = Path(td) / "mock_baselines"
        for sub_dir, tsv_name, col_name, ck_sub, ck_name, is_lora in [
            ("esm2_v44_head_export", "oof_predictions_head_2x2.tsv", "L6+L32+L33_pc64__logit2", "checkpoints", "fold0__L6+L32+L33_pc64__logit2_ckpt.pt", False),
            ("esm2_v44_lora_all33", "oof_predictions_esm2_v44.tsv", "lora_r8_bestwise", "lora", "main_r8_fold0.pt", True),
            ("progen3_3b_v44_frozen", "oof_predictions_head_2x2.tsv", "L4+L20+L23_pc64__logit2", "checkpoints", "fold0__L4+L20+L23_pc64__logit2_ckpt.pt", False),
        ]:
            (base_root / sub_dir / ck_sub).mkdir(parents=True, exist_ok=True)
            # Reuse ESMC LoRA Fold-0 OOF rows with synthetic column names
            rows_in = (out_dir / "oof_predictions_esmc_lora_v44.tsv").read_text(encoding="utf-8").splitlines()
            hdr = rows_in[0].split("\t")[:7] + [col_name]
            out_lines = ["\t".join(hdr)]
            for ln in rows_in[1:]:
                ps = ln.split("\t")
                out_lines.append("\t".join(ps[:7] + [ps[8]]))
            (base_root / sub_dir / tsv_name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if is_lora:
                torch.save({"oob_nat_logits": {"bestwise": np.array([0.0, 1.0, -1.0], dtype=np.float32)}}, base_root / sub_dir / ck_sub / ck_name)
            else:
                torch.save({"oob_calibration": {"oob_nat_mean": 0.0, "oob_nat_std": 1.0}}, base_root / sub_dir / ck_sub / ck_name)

        ecl_oof = el._load_oof_tsv_column(out_dir / "oof_predictions_esmc_lora_v44.tsv", "lora_r2_bestwise", 0)
        cmp_res = el._evaluate_cross_paradigm_comparison(
            ds=ds,
            oob_shards=1,
            esmc_lora_oof_by_fold={0: ecl_oof},
            esmc_lora_oob_cal_by_fold={0: ck["bestwise_oob_calibration"]},
            folds=[0],
            primary_lora_mode="lora_r2_bestwise",
            esmc_frozen_dir=fr_dir,
            baseline_root=base_root,
        )
        assert cmp_res is not None
        assert cmp_res["oob_z_mode"] == "unweighted_uniform"
        assert cmp_res["esm2_lora_mode"] == "lora_r8_bestwise"
        assert "ESMC_LoRA_r2" in cmp_res["blends"]
        assert "5Way_Equal_20" in cmp_res["blends"] and "2Way_ESMC_50_50" in cmp_res["blends"]
        # Fail-closed check when OOB calibration is missing
        (base_root / "progen3_3b_v44_frozen" / "checkpoints" / "fold0__L4+L20+L23_pc64__logit2_ckpt.pt").unlink()
        try:
            el._evaluate_cross_paradigm_comparison(
                ds=ds,
                oob_shards=1,
                esmc_lora_oof_by_fold={0: ecl_oof},
                esmc_lora_oob_cal_by_fold={0: ck["bestwise_oob_calibration"]},
                folds=[0],
                primary_lora_mode="lora_r2_bestwise",
                esmc_frozen_dir=fr_dir,
                baseline_root=base_root,
            )
            raise AssertionError("Expected RuntimeError when baseline OOB calibration is missing!")
        except RuntimeError:
            pass
    print(f"[PASS] test_esmc_lp_ft_equivalence_and_end_to_end (LP-FT diff={diff:.2e}, QR mu_ref, Stage-1 Greedy + Stage-2 + LoRA + 5-Way Cross-Cmp OK)")


def test_esmc_rank_selection_resume_and_frozen_worker() -> None:
    # 1. _select_primary_lora_mode: strictly OOB on equal fold coverage, prefers higher fold coverage in mixed-fold runs
    mm_eq = {
        "pangram_lp_ens3": {0: {"cb_pauc2_bal": 0.99}},
        "lora_r4_bestwise": {0: {"oob_cb_pauc2": 0.740, "cb_pauc2_bal": 0.700}},
        "lora_r8_bestwise": {0: {"oob_cb_pauc2": 0.760, "cb_pauc2_bal": 0.710}},
        "lora_r16_bestwise": {0: {"oob_cb_pauc2": 0.755, "cb_pauc2_bal": 0.990}},  # higher test, lower OOB -> must NOT win
    }
    assert el._select_primary_lora_mode(list(mm_eq.keys()), mm_eq) == "lora_r8_bestwise"
    mm_mixed = dict(mm_eq)
    mm_mixed["lora_r16_bestwise"] = {
        0: {"oob_cb_pauc2": 0.755},
        1: {"oob_cb_pauc2": 0.752},
    }
    assert el._select_primary_lora_mode(list(mm_mixed.keys()), mm_mixed) == "lora_r16_bestwise"

    # 2. _lora_job_is_complete requires both .pt and _ckpt.pt for main, only .pt for gen
    with tempfile.TemporaryDirectory() as td:
        ld, cd = Path(td) / "lora", Path(td) / "checkpoints"
        ld.mkdir()
        cd.mkdir()
        j_main = {"kind": "main", "job_id": "main_r8_fold0"}
        j_gen = {"kind": "gen", "job_id": "gen_r8_loao_Dayhoff_fold0"}
        (ld / "main_r8_fold0.pt").write_bytes(b"x")
        assert not el._lora_job_is_complete(j_main, ld, cd), "main job without ckpt must not be treated as complete!"
        (cd / "main_r8_fold0_ckpt.pt").write_bytes(b"x")
        assert el._lora_job_is_complete(j_main, ld, cd)
        (ld / "gen_r8_loao_Dayhoff_fold0.pt").write_bytes(b"x")
        assert el._lora_job_is_complete(j_gen, ld, cd)

        # 3. Frozen worker claim helper prevents duplicate fold execution
        cdir = Path(td) / ".fold_claims"
        cdir.mkdir()
        c1 = ef._try_claim_fold(cdir, 2)
        c2 = ef._try_claim_fold(cdir, 2)
        assert c1 is not None and c2 is None
        c1.unlink()
        c3 = ef._try_claim_fold(cdir, 2)
        assert c3 is not None
    print("[PASS] test_esmc_rank_selection_resume_and_frozen_worker")


def main() -> None:
    test_esmc_reference_parity()
    test_esmc_padding_invariance()
    test_esmc_batch_converter_and_gather()
    test_esmc_lora_injection_grads_and_wise()
    test_esmc_lp_ft_equivalence_and_end_to_end()
    test_esmc_rank_selection_resume_and_frozen_worker()
    print("\nALL ESMC-600M v4.4 UNIT & PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
