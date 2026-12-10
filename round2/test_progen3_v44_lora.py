#!/usr/bin/env python3
"""Unit, alignment, bidirectional LP-FT parity & end-to-end tests for `ProGen3-3B` All-Layer LoRA
(`round2/pangram_lora_detector.py` + `round2/train_progen3_v44_lora.py`).

100% local CPU (zero MegaBlocks/FlashAttn/HF download required): uses a faithful pure-PyTorch
`MockProGen3Model` mirroring exact `ProGen3Model` structure (`fused_attention_norm=True`,
`layers[i].norm_attn_norm.self_attn.{q_proj,k_proj,v_proj,o_proj}`, `block_sparse_moe`, causal SDPA).
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pangram_lora_detector as pld  # noqa: E402
import test_esm2_v44_sweep as t_sw  # noqa: E402
import train_esm2_v44_sweep as sw  # noqa: E402
import train_pangram_lora_shootout as pls  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
import train_progen3_v44_lora as p3l  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402
from v4_split_loader import load_v4_dataset  # noqa: E402


def _make_mock_progen3_tok_map() -> Dict[str, int]:
    m = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "1": 3, "2": 4, "X": 25}
    for i, aa in enumerate(CANONICAL_AA_STR):
        m[aa] = 5 + i
    return m


@dataclass
class _MockP3Config:
    vocab_size: int = 32
    hidden_size: int = 128
    num_hidden_layers: int = 3
    num_attention_heads: int = 4
    intermediate_size: int = 256
    fused_attention_norm: bool = True
    moe_memory_optimized: bool = True


@dataclass
class _MockMBArgs:
    memory_optimized_mlp: bool = True


class _MockMemoryOptGuard(torch.autograd.Function):
    """Simulates MegaBlocks `MemoryOptimizedGroupedGLU.backward` failing on frozen weights."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0] or not ctx.needs_input_grad[1]:
            raise ValueError("Expected all MLP inputs to need grad.")
        return grad_out, None


class _MockP3ExpertsMLP(nn.Module):
    def __init__(self, cfg: _MockP3Config, mb_args: _MockMBArgs):
        super().__init__()
        self.args = mb_args
        self.w1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.w2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.args.memory_optimized_mlp and torch.is_grad_enabled():
            x = _MockMemoryOptGuard.apply(x, self.w1.weight)
        return self.w2(F.silu(self.w1(x)))


class _MockP3Experts(nn.Module):
    def __init__(self, cfg: _MockP3Config, mb_args: _MockMBArgs):
        super().__init__()
        self.args = mb_args
        self.mlp = _MockP3ExpertsMLP(cfg, mb_args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _MockP3BlockSparseMoE(nn.Module):
    def __init__(self, cfg: _MockP3Config, mb_args: _MockMBArgs):
        super().__init__()
        self.args = mb_args
        self.experts = _MockP3Experts(cfg, mb_args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.experts(x)


class _MockP3Attn(nn.Module):
    def __init__(self, cfg: _MockP3Config):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2).clamp(-8.0, 8.0)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2).clamp(-8.0, 8.0)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2).clamp(-8.0, 8.0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class _MockP3NormAttnNorm(nn.Module):
    def __init__(self, cfg: _MockP3Config):
        super().__init__()
        self.self_attn = _MockP3Attn(cfg)
        self.input_layernorm = nn.LayerNorm(cfg.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + self.self_attn(self.input_layernorm(x))
        return self.post_attention_layernorm(x), x


class _MockP3DecoderLayer(nn.Module):
    def __init__(self, cfg: _MockP3Config, mb_args: _MockMBArgs):
        super().__init__()
        self.fused_attention_norm = cfg.fused_attention_norm
        self.norm_attn_norm = _MockP3NormAttnNorm(cfg)
        self.block_sparse_moe = _MockP3BlockSparseMoE(cfg, mb_args)
        self.last_position_ids: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_value=None,
        output_attentions: bool = False,
        output_router_weights: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor]:
        del past_key_value, output_attentions, output_router_weights, use_cache
        self.last_position_ids = position_ids.detach().cpu()
        h_norm, residual = self.norm_attn_norm(hidden_states)
        out = residual + self.block_sparse_moe(h_norm)
        return (out,)


class _MockProGen3Model(nn.Module):
    def __init__(self, cfg: _MockP3Config):
        super().__init__()
        self.config = cfg
        self.mb_args = _MockMBArgs(memory_optimized_mlp=cfg.moe_memory_optimized)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_seq_id = nn.Embedding(4, cfg.hidden_size)
        self.layers = nn.ModuleList([_MockP3DecoderLayer(cfg, self.mb_args) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.LayerNorm(cfg.hidden_size)


def test_progen3_batch_converter_and_bidir_alignment() -> None:
    tok_map = _make_mock_progen3_tok_map()
    bc = pld.ProGen3BatchConverter(tok_map)

    s0 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV"
    s1 = "ACDEFGHIKLMNPQRSTVWY"
    _, _, toks_f = bc([("a", s0), ("b", s1)], reverse_flags=[False, False])
    assert toks_f.shape == (2, len(s0) + 4)
    assert int(toks_f[0, 0]) == bc.bos_idx and int(toks_f[0, 1]) == bc.dir1_idx
    assert int(toks_f[0, len(s0) + 2]) == bc.dir2_idx and int(toks_f[0, len(s0) + 3]) == bc.eos_idx
    assert bool((toks_f[1, len(s1) + 4 :] == bc.pad_idx).all())

    # Reverse orientation: pass already-reversed strings with reverse_flags=[True, True]
    _, _, toks_r = bc([("a", s0[::-1]), ("b", s1[::-1])], reverse_flags=[True, True])
    assert int(toks_r[0, 0]) == bc.bos_idx and int(toks_r[0, 1]) == bc.dir2_idx
    assert int(toks_r[0, len(s0) + 2]) == bc.dir1_idx and int(toks_r[0, len(s0) + 3]) == bc.eos_idx
    # Interior residues reversed match exact reverse of forward interior tokens!
    assert torch.equal(toks_r[0, 2 : len(s0) + 2], torch.flip(toks_f[0, 2 : len(s0) + 2], dims=[0]))

    # Verify residue-for-residue alignment with prepare_esm_input + reverse_view_spec + gather_interior_and_eos
    sp_f = base.prepare_esm_input(s0)
    sp_r = pls.reverse_view_spec(sp_f)
    _, _, tf = bc([("f", sp_f[0])], reverse_flags=[False])
    _, _, tr = bc([("r", sp_r[0])], reverse_flags=[True])
    for j, aa in enumerate(sp_f[1]):
        assert int(tf[0, sp_f[2] + 1 + j]) == tok_map[aa]
    for j, aa in enumerate(sp_r[1]):
        assert int(tr[0, sp_r[2] + 1 + j]) == tok_map[aa]
    assert int(tf[0, len(sp_f[0]) + 3]) == bc.eos_idx
    assert int(tr[0, len(sp_r[0]) + 3]) == bc.eos_idx
    print("[PASS] test_progen3_batch_converter_and_bidir_alignment", flush=True)


def test_progen3_lora_injection_param_count_and_grad_parity() -> None:
    # 1. Exact param count & LR group split at full 24L d=1280 ProGen3-3B attention dimensions
    cfg_24 = _MockP3Config(hidden_size=1280, num_hidden_layers=24, num_attention_heads=16, intermediate_size=16)
    m_24 = _MockProGen3Model(cfg_24).eval()
    bc = pld.ProGen3BatchConverter(_make_mock_progen3_tok_map())
    hd_24 = pld.UniversalPangramReadout(d_emb=1280, readout_mode="pooled_plus_eos")
    det_24 = pld.PangramBackboneLoRADetector(
        backbone_kind="progen3_3b",
        backbone=m_24,
        batch_converter=bc,
        head=hd_24,
        lora_start_1idx=1,
        lora_end_1idx=24,
        early_cutoff_1idx=8,
        lora_r=8,
        lora_alpha=sw.resolve_lora_alpha(8, "rslora", 4.0),
    )
    # Check LoRALinear.weight property works and MegaBlocks memory_optimized_mlp was disabled
    q0 = pld.get_progen3_layer_attn(det_24.backbone.layers[0]).q_proj
    assert q0.weight.shape == (1280, 1280)
    assert not det_24.backbone.config.moe_memory_optimized
    assert not det_24.backbone.mb_args.memory_optimized_mlp
    assert all(not lyr.block_sparse_moe.experts.mlp.args.memory_optimized_mlp for lyr in det_24.backbone.layers)

    # Check padded position_ids are masked to 0 (exact ProGen3BatchPreparer parity)
    sp_a = base.prepare_esm_input("MKTAYIAKQRQISFVKSHFS")
    sp_b = base.prepare_esm_input("ACDEFGHIKL")
    det_24.set_mode_train(False)
    with torch.no_grad():
        det_24.forward_hlast_tokens([sp_a, sp_b], device="cpu", force_no_grad_all=True, reverse_flags=[False, True])
    pos = det_24.backbone.layers[0].last_position_ids
    assert pos is not None and pos.shape == (2, len(sp_a[0]) + 4)
    assert torch.equal(pos[0], torch.arange(len(sp_a[0]) + 4))
    assert torch.equal(pos[1, : len(sp_b[0]) + 4], torch.arange(len(sp_b[0]) + 4))
    assert bool((pos[1, len(sp_b[0]) + 4 :] == 0).all()), f"Expected 0-padded position_ids, got {pos[1].tolist()}"

    n_lora = sum(p.numel() for _, u in pld.iter_pangram_lora_units(det_24.backbone) for p in u.parameters() if p.requires_grad)
    expected_lora = 24 * 4 * (1280 + 1280) * 8  # 1,966,080
    assert n_lora == expected_lora, f"Expected {expected_lora:,}, got {n_lora:,}"
    for lyr in det_24.backbone.layers:
        assert all(not p.requires_grad for p in lyr.block_sparse_moe.parameters()), "MoE must stay frozen!"
    groups = det_24.build_layerwise_lora_param_groups(attn_lr=2.8e-4, attn_wd=0.05, early_lr_mult=0.75)
    assert len(groups) == 2
    assert abs(groups[0]["lr"] - 2.8e-4 * 0.75) < 1e-12 and abs(groups[1]["lr"] - 2.8e-4) < 1e-12
    assert sum(p.numel() for p in groups[0]["params"]) == 8 * 4 * 2560 * 8
    assert sum(p.numel() for p in groups[1]["params"]) == 16 * 4 * 2560 * 8
    del det_24, m_24, hd_24

    # 2. Exact zero B=0 perturbation + ckpt_every_n=2 vs 0 grad parity on mixed-direction batch
    torch.manual_seed(41)
    cfg_s = _MockP3Config(hidden_size=48, num_hidden_layers=6, num_attention_heads=4, intermediate_size=64)
    m_base = _MockProGen3Model(cfg_s).eval()
    sd_init = {k: v.clone() for k, v in m_base.state_dict().items()}
    specs = [
        ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN", "DEFGHIKLMNPQRSTVWYACDEFGHIK", 3),
        ("MKTAYIAKQRQISFVKSHFSRQLEERL", "TAYIAKQRQISFVKSHFSRQLE", 3),
    ]
    revs = [False, True]

    grads_by_ckpt = {}
    for ck in (0, 2):
        torch.manual_seed(123)
        m = _MockProGen3Model(cfg_s).eval()
        m.load_state_dict(sd_init, strict=True)
        hd = pld.UniversalPangramReadout(d_emb=48, readout_mode="pooled_plus_eos")
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="progen3_3b",
            backbone=m,
            batch_converter=bc,
            head=hd,
            lora_start_1idx=1,
            lora_end_1idx=6,
            early_cutoff_1idx=2,
            lora_r=4,
            lora_alpha=8.0,
            attn_dropout=0.0,
            ckpt_every_n=ck,
        )
        det.set_mode_train(True)
        out = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False, reverse_flags=revs)
        out.pow(2).mean().backward()
        g1 = pld.get_progen3_layer_attn(det.backbone.layers[0]).q_proj.lora_B.grad.clone()
        g6 = pld.get_progen3_layer_attn(det.backbone.layers[-1]).o_proj.lora_B.grad.clone()
        assert float(g1.abs().sum().item()) > 0.0 and float(g6.abs().sum().item()) > 0.0
        grads_by_ckpt[ck] = (g1, g6)

    diff = max(
        float((grads_by_ckpt[0][0] - grads_by_ckpt[2][0]).abs().max().item()),
        float((grads_by_ckpt[0][1] - grads_by_ckpt[2][1]).abs().max().item()),
    )
    assert diff < 1e-5, f"Grad ckpt mismatch: {diff}"
    print(f"[PASS] test_progen3_lora_injection_param_count_and_grad_parity (24L r=8 params={n_lora:,}, ckpt diff={diff:.2e})", flush=True)


def test_end_to_end_progen3_v44_lora_pipeline() -> None:
    cfg_mini = _MockP3Config(hidden_size=128, num_hidden_layers=3, num_attention_heads=4, intermediate_size=192)
    torch.manual_seed(777)
    base_sd = {k: v.clone() for k, v in _MockProGen3Model(cfg_mini).state_dict().items()}
    tok_map = _make_mock_progen3_tok_map()

    def _mini_loader(device: str) -> Tuple[nn.Module, pld.ProGen3BatchConverter]:
        m = _MockProGen3Model(cfg_mini).eval()
        m.load_state_dict(base_sd, strict=True)
        return m.to(device), pld.ProGen3BatchConverter(tok_map)

    with tempfile.TemporaryDirectory(prefix="test_progen3_v44_") as td:
        tmp = Path(td)
        v4_dir = t_sw._write_synthetic_v4_split(tmp, seed=77)
        out_dir = tmp / "out"

        args = p3l.build_arg_parser().parse_args(
            [
                "--phase", "all",
                "--v4-split-dir", str(v4_dir),
                "--out-dir", str(out_dir),
                "--devices", "cpu",
                "--oob-shards", "1",
                "--folds", "0",
                "--gen-protocols", "loao_PoET-2",
                "--extract-batch-size", "32",
                "--lp-seeds", "2",
                "--lp-epochs", "6",
                "--lp-batch-size", "64",
                "--lora-ranks", "4",
                "--lora-alpha-mode", "rslora",
                "--lora-rslora-alpha", "4.0",
                "--lora-start-layer", "1",
                "--lora-early-cutoff", "1",
                "--lora-rev-prob", "0.5",
                "--lora-epochs", "2",
                "--lora-gen-epochs", "1",
                "--lora-micro-batch-size", "16",
                "--lora-effective-batch-size", "32",
                "--lora-eval-batch-size", "32",
                "--lora-ckpt-every-n", "0",
                "--lora-wise-alphas", "0.50",
                "--skip-split-gate",
            ]
        )
        p3l.run_study(args, progen3_loader_fn=_mini_loader)

        rep = out_dir / "sweep_report.txt"
        js = out_dir / "sweep_summary.json"
        tsv = out_dir / "oof_predictions_progen3_lora_v44.tsv"
        ckpt_p = out_dir / "checkpoints" / "lora" / "main_r4_fold0_ckpt.pt"
        lora_p = out_dir / "lora" / "main_r4_fold0.pt"
        lp_p = out_dir / "lp" / "main_fold0.pt"
        for p in (rep, js, tsv, ckpt_p, lora_p, lp_p):
            assert p.is_file() and p.stat().st_size > 0, f"Missing artifact: {p}"

        rep_text = rep.read_text(encoding="utf-8")
        assert "erank=nan" not in rep_text and "send/s1=nan" not in rep_text, f"NaN in spectrum line:\n{rep_text}"
        summary = json.loads(js.read_text(encoding="utf-8"))
        assert summary["backbone_kind"] == "progen3_3b"
        assert summary["matched_folds"] == [0]
        assert "loao_PoET-2" in summary["generalization_fold0"]

        # Verify EXACT bidirectional LP-FT algebraic equivalence (`0.5*(fwd+rev)` cache vs live bidirectional_avg=True)
        lp_obj = torch.load(lp_p, map_location="cpu", weights_only=False)
        lora_obj = torch.load(lora_p, map_location="cpu", weights_only=False)
        best_s = int(lp_obj["pangram_lp"]["best_seed_idx"])
        lp_eval_best = lp_obj["pangram_lp"]["per_seed_eval_logits"][best_s]
        live_init_eval = lora_obj["logits"]["lp_init"]
        lp_diff = float(np.max(np.abs(lp_eval_best - live_init_eval)))
        assert lp_diff < 1e-4, f"Bidirectional Stage-A LP vs live alpha=0 mismatch: {lp_diff:.6f}"

        # Verify self-contained checkpoint reload reproduces bidirectional `bestep` logits to < 1e-5
        ds = load_v4_dataset(v4_dir, prepare_views=True, crop_jitter_prob=0.35, seed=42, verify_provenance=True)
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert ckpt["bidirectional_eval"] is True and np.isfinite(ckpt["bestep_oob_calibration"]["oob_thr_1pct_bal"])
        m_rel, bc_rel = _mini_loader("cpu")
        hd_rel = pld.UniversalPangramReadout(d_emb=128, eos_weight=0.35, readout_mode="pooled_plus_eos")
        det_rel = pld.PangramBackboneLoRADetector(
            backbone_kind="progen3_3b",
            backbone=m_rel,
            batch_converter=bc_rel,
            head=hd_rel,
            lora_start_1idx=ckpt["lora_start_1idx"],
            lora_end_1idx=ckpt["lora_end_1idx"],
            early_cutoff_1idx=ckpt["early_cutoff_1idx"],
            lora_r=ckpt["rank"],
            lora_alpha=ckpt["alpha"],
            attn_dropout=0.0,
            ckpt_every_n=0,
        )
        det_rel.load_stage_b_state_dict(ckpt["bestep_state"], scale_mult=1.0)
        reloaded_eval = pls.predict_pangram_lora_detector(
            det_rel, ds.view_specs, lora_obj["eval_global"], device="cpu", batch_size=32, bidirectional_avg=True
        )
        reload_diff = float(np.max(np.abs(reloaded_eval - lora_obj["logits"]["bestep"])))
        assert reload_diff < 1e-5, f"Checkpoint reload mismatch: {reload_diff:.6f}"

        # Verify resume skips cleanly AND tampered split_sha256 is rejected
        p3l.run_study(args, progen3_loader_fn=_mini_loader)
        bad_obj = torch.load(lora_p, map_location="cpu", weights_only=False)
        bad_obj["split_sha256"] = "0" * 64
        torch.save(bad_obj, lora_p)
        try:
            p3l.run_study(args, progen3_loader_fn=_mini_loader)
            raise AssertionError("Expected RuntimeError on tampered split_sha256!")
        except RuntimeError as exc:
            assert "split_sha256" in str(exc)

        print(
            f"[PASS] test_end_to_end_progen3_v44_lora_pipeline "
            f"(bidir_lp_ft_diff={lp_diff:.2e}, ckpt_reload_diff={reload_diff:.2e})",
            flush=True,
        )


def main() -> None:
    test_progen3_batch_converter_and_bidir_alignment()
    test_progen3_lora_injection_param_count_and_grad_parity()
    test_end_to_end_progen3_v44_lora_pipeline()
    print("\nALL PROGEN3 v4.4 LORA UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
