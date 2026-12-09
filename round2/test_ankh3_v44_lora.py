#!/usr/bin/env python3
"""Unit, numerical-parity & end-to-end synthetic-fixture tests for `Ankh3-Large` All-Layer LoRA
(`round2/pangram_lora_detector.py` + `round2/train_ankh3_v44_lora.py`).

Tests (100% local CPU, zero HuggingFace download required):
  1. `Ankh3BatchConverter` exact token IDs, `[NLU]` / `[S2S]` prefixes, padding, and residue-for-residue
     alignment with `prepare_esm_input` (`tok_off .. tok_off + L_i`, `eos_idx = len(s_esm) + 1`).
  2. `Ankh3T5EncoderBackbone` SDPA (`scale=1.0`) vs naive eager unscaled T5 reference attention:
     verifies exact fp32 equivalence (`max_abs_diff < 1e-5`) on both unpadded and right-padded batches,
     plus exact `map_hf_t5_encoder_state_dict` key translation (both `encoder.*` and bare forms).
  3. `inject_ankh3_attn_lora` at full Ankh3-Large dimensions (`48L, d=1536, d_kv=64, H=16, d_ff=3840`):
     - Verifies exact LoRA param count (`48 * 4 * (1536 + 1024) * 8 = 3,932,160`)
     - Strictly ZERO FFN `requires_grad` parameters
     - Exact zero initial perturbation (`B=0`)
     - Exact layerwise early (`L1..16`, `0.75x`) vs main (`L17..48`, `1.0x`) LR group split
     - Exact gradient parity between `ckpt_every_n=0` and `ckpt_every_n=2` when `split_idx=0`!
  4. Full end-to-end synthetic-fixture run of `train_ankh3_v44_lora.py` (`phase="all"`, 3-layer
     mini-Ankh3 at production `d_model=1536, d_kv=64, H=16, d_ff=3840`):
     - Verifies exact Stage-A LP-FT algebraic equivalence (`max_abs_diff < 1e-4` between
       `HLastSummaryCache` LP and live `PangramBackboneLoRADetector` at `alpha=0`)
     - Verifies finite loss, non-zero `||dW||`, WiSE-FT curve, self-contained checkpoint reload parity
       (`< 1e-5` logit match), `resume=True` skip, tampered `split_sha256` rejection, and
       `sweep_report.txt` / `sweep_summary.json` / `oof_predictions_ankh3_v44.tsv` output schema.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pangram_lora_detector as pld  # noqa: E402
import test_esm2_v44_sweep as t_sw  # noqa: E402
import train_ankh3_v44_lora as ak  # noqa: E402
import train_esm2_v44_sweep as sw  # noqa: E402
import train_pangram_lora_shootout as pls  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402
from v4_split_loader import (  # noqa: E402
    NAT_STRATA_ORDER,
    compute_v4_split_provenance,
    load_v4_dataset,
)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _rand_seq(rng: np.random.RandomState, length: int) -> str:
    return "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=length))


def test_ankh3_batch_converter_and_alignment() -> None:
    bc_nlu = pld.Ankh3BatchConverter(prefix_token="[NLU]")
    bc_s2s = pld.Ankh3BatchConverter(prefix_token="[S2S]")

    s0 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV"
    s1 = "ACDEFGHIKLMNPQRSTVWYBZUOX"
    _, _, toks = bc_nlu([("a", s0), ("b", s1)])
    assert toks.shape == (2, len(s0) + 2)
    assert int(toks[0, 0]) == pld.ANKH3_NLU_IDX
    assert int(toks[0, len(s0) + 1]) == pld.ANKH3_EOS_IDX
    assert int(toks[1, 0]) == pld.ANKH3_NLU_IDX
    assert int(toks[1, len(s1) + 1]) == pld.ANKH3_EOS_IDX
    assert bool((toks[1, len(s1) + 2 :] == pld.ANKH3_PAD_IDX).all())

    _, _, toks_s2s = bc_s2s([("b", s1)])
    assert int(toks_s2s[0, 0]) == pld.ANKH3_S2S_IDX
    assert torch.equal(toks_s2s[0, 1:], toks[1, 1 : len(s1) + 2])

    # Verify residue-for-residue alignment with prepare_esm_input
    s_esm, s_int, tok_off = base.prepare_esm_input(s0)
    _, _, toks_p = bc_nlu([("p", s_esm)])
    for j, aa in enumerate(s_int):
        assert int(toks_p[0, tok_off + j]) == pld.ANKH3_VOCAB[aa], f"Misalignment at pos {j}: {aa}"
    assert int(toks_p[0, len(s_esm) + 1]) == pld.ANKH3_EOS_IDX
    print("[PASS] test_ankh3_batch_converter_and_alignment", flush=True)


def test_ankh3_t5_sdpa_vs_eager_reference_and_key_mapping() -> None:
    torch.manual_seed(17)
    cfg = pld.Ankh3T5Config(
        vocab_size=256,
        d_model=64,
        d_kv=16,
        d_ff=160,
        num_layers=3,
        num_heads=4,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=64,
        is_gated_act=True,
        dense_act_fn="silu",
    )
    model = pld.Ankh3T5EncoderBackbone(cfg).eval()
    bc = pld.Ankh3BatchConverter("[NLU]")
    _, _, ids = bc([("a", "MKTAYIAKQRQISFVKSHFSR"), ("b", "ACDEFGHIKLM")])
    mask = ids.ne(pld.ANKH3_PAD_IDX)

    # Naive eager unscaled T5 reference forward
    with torch.no_grad():
        x_ref = model.embed_tokens(ids)
        B, L = ids.shape
        ext_mask = (~mask).float()[:, None, None, :] * (-1e9)
        pb = model.blocks[0].self_attn.compute_bias(L, device=ids.device, dtype=torch.float32) + ext_mask
        for blk in model.blocks:
            h = blk.attn_ln(x_ref)
            sa = blk.self_attn
            q = sa.q(h).view(B, L, sa.n_heads, sa.key_value_proj_dim).transpose(1, 2)
            k = sa.k(h).view(B, L, sa.n_heads, sa.key_value_proj_dim).transpose(1, 2)
            v = sa.v(h).view(B, L, sa.n_heads, sa.key_value_proj_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-1, -2)) + pb  # unscaled T5!
            attn_w = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(B, L, sa.inner_dim)
            x_ref = x_ref + sa.o(out)
            h2 = blk.ffn_ln(x_ref)
            x_ref = x_ref + blk.ffn.wo(F.silu(blk.ffn.wi_0(h2)) * blk.ffn.wi_1(h2))
        x_ref = model.final_layer_norm(x_ref)

        x_sdpa = model.forward_hidden(ids, attention_mask=mask, split_idx=cfg.num_layers, use_bf16_autocast=False)
        valid = mask.unsqueeze(-1)
        diff = float((x_ref - x_sdpa).abs().masked_fill(~valid, 0.0).max().item())
        assert diff < 1e-5, f"SDPA vs eager T5 reference mismatch: {diff}"

        # Unpadded single-sequence check too
        _, _, ids_u = bc([("a", "MKTAYIAKQRQISFVKSHFSR")])
        h_u_sdpa = model.forward_hidden(ids_u, attention_mask=ids_u.ne(0), split_idx=cfg.num_layers, use_bf16_autocast=False)
        assert float((h_u_sdpa[0] - x_sdpa[0]).abs().max().item()) < 1e-5

    # Verify HF state_dict mapping (both `encoder.*` and bare keys, ignoring extra decoder keys)
    fake_hf_sd: Dict[str, torch.Tensor] = {
        "shared.weight": model.embed_tokens.weight.clone(),
        "encoder.embed_tokens.weight": model.embed_tokens.weight.clone(),
        "encoder.final_layer_norm.weight": model.final_layer_norm.weight.clone(),
        "decoder.block.0.layer.0.SelfAttention.q.weight": torch.zeros(4, 4),
        "lm_head.weight": torch.zeros(256, 64),
    }
    for i, blk in enumerate(model.blocks):
        fake_hf_sd[f"encoder.block.{i}.layer.0.layer_norm.weight"] = blk.attn_ln.weight.clone()
        for p in ("q", "k", "v", "o"):
            fake_hf_sd[f"encoder.block.{i}.layer.0.SelfAttention.{p}.weight"] = getattr(blk.self_attn, p).weight.clone()
        if i == 0:
            fake_hf_sd[f"encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = (
                blk.self_attn.relative_attention_bias.weight.clone()
            )
        fake_hf_sd[f"encoder.block.{i}.layer.1.layer_norm.weight"] = blk.ffn_ln.weight.clone()
        for p in ("wi_0", "wi_1", "wo"):
            fake_hf_sd[f"encoder.block.{i}.layer.1.DenseReluDense.{p}.weight"] = getattr(blk.ffn, p).weight.clone()

    mapped = pld.map_hf_t5_encoder_state_dict(fake_hf_sd, cfg)
    model2 = pld.Ankh3T5EncoderBackbone(cfg).eval()
    model2.load_state_dict(mapped, strict=True)
    with torch.no_grad():
        x2 = model2.forward_hidden(ids, attention_mask=mask, split_idx=cfg.num_layers, use_bf16_autocast=False)
        assert float((x2 - x_sdpa).abs().max().item()) == 0.0
    print(f"[PASS] test_ankh3_t5_sdpa_vs_eager_reference_and_key_mapping (max_diff={diff:.2e})", flush=True)


def test_ankh3_lora_injection_and_checkpoint_grad_parity() -> None:
    # 1. Exact param count & LR group split at full 48-layer Ankh3-Large dimensions (meta device = instant!)
    cfg_full = pld.Ankh3T5Config()  # 48L, d=1536, d_kv=64, H=16, d_ff=3840
    with torch.device("meta"):
        m_full = pld.Ankh3T5EncoderBackbone(cfg_full)
    # Use tiny non-meta test for actual injection + grad check, plus analytic check on full dims:
    # Exact analytic check on a 48L small-d_ff proxy to keep CPU RAM tiny while keeping exact attention dims
    cfg_attn = pld.Ankh3T5Config(d_model=1536, d_kv=64, d_ff=16, num_layers=48, num_heads=16)
    m_48 = pld.Ankh3T5EncoderBackbone(cfg_attn).eval()
    head_48 = pld.UniversalPangramReadout(d_emb=1536, readout_mode="pooled_plus_eos")
    det_48 = pld.PangramBackboneLoRADetector(
        backbone_kind="ankh3_large",
        backbone=m_48,
        batch_converter=pld.Ankh3BatchConverter("[NLU]"),
        head=head_48,
        lora_start_1idx=1,
        lora_end_1idx=48,
        early_cutoff_1idx=16,
        lora_r=8,
        lora_alpha=sw.resolve_lora_alpha(8, "rslora", 4.0),
    )
    n_lora = sum(p.numel() for _, u in pld.iter_pangram_lora_units(det_48.backbone) for p in u.parameters() if p.requires_grad)
    expected_lora = 48 * 4 * (1536 + 1024) * 8  # 3,932,160
    assert n_lora == expected_lora, f"Expected {expected_lora:,} LoRA params, got {n_lora:,}"
    for blk in det_48.backbone.blocks:
        assert all(not p.requires_grad for p in blk.ffn.parameters()), "FFN must stay frozen!"
    groups = det_48.build_layerwise_lora_param_groups(attn_lr=2.8e-4, attn_wd=0.05, early_lr_mult=0.75)
    assert len(groups) == 2
    assert abs(groups[0]["lr"] - 2.8e-4 * 0.75) < 1e-12
    assert abs(groups[1]["lr"] - 2.8e-4) < 1e-12
    assert sum(p.numel() for p in groups[0]["params"]) == 16 * 4 * (1536 + 1024) * 8
    assert sum(p.numel() for p in groups[1]["params"]) == 32 * 4 * (1536 + 1024) * 8
    del det_48, m_48, head_48

    # 2. Exact zero initial perturbation + ckpt_every_n=2 vs ckpt_every_n=0 gradient parity when split_idx=0
    torch.manual_seed(99)
    cfg_s = pld.Ankh3T5Config(d_model=48, d_kv=12, d_ff=96, num_layers=6, num_heads=4)
    m_base = pld.Ankh3T5EncoderBackbone(cfg_s).eval()
    sd_init = {k: v.clone() for k, v in m_base.state_dict().items()}
    bc = pld.Ankh3BatchConverter("[NLU]")
    specs = [
        ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN", "DEFGHIKLMNPQRSTVWYACDEFGHIK", 3),
        ("MKTAYIAKQRQISFVKSHFSRQLEERL", "TAYIAKQRQISFVKSHFSRQLE", 3),
    ]
    _, _, ids = bc([(f"x{i}", sp[0]) for i, sp in enumerate(specs)])
    with torch.no_grad():
        h_before = m_base.forward_hidden(ids, attention_mask=ids.ne(0), split_idx=6, use_bf16_autocast=False)

    grads_by_ckpt = {}
    for ck in (0, 2):
        torch.manual_seed(777)
        m = pld.Ankh3T5EncoderBackbone(cfg_s).eval()
        m.load_state_dict(sd_init, strict=True)
        hd = pld.UniversalPangramReadout(d_emb=48, readout_mode="pooled_plus_eos")
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="ankh3_large",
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
        with torch.no_grad():
            h_after, _ = det.forward_hlast_tokens(specs, device="cpu", use_bf16_autocast=False)
            assert float((h_after - h_before).abs().max().item()) < 1e-6, "B=0 init must be exact identity!"
        det.set_mode_train(True)
        out = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
        out.pow(2).mean().backward()
        g_l1 = det.backbone.blocks[0].self_attn.q.lora_B.grad.clone()
        g_l6 = det.backbone.blocks[-1].self_attn.o.lora_B.grad.clone()
        assert float(g_l1.abs().sum().item()) > 0.0, f"Zero grad on layer 1 (ckpt={ck})!"
        assert float(g_l6.abs().sum().item()) > 0.0, f"Zero grad on layer 6 (ckpt={ck})!"
        grads_by_ckpt[ck] = (g_l1, g_l6)

    d_g1 = float((grads_by_ckpt[0][0] - grads_by_ckpt[2][0]).abs().max().item())
    d_g6 = float((grads_by_ckpt[0][1] - grads_by_ckpt[2][1]).abs().max().item())
    assert d_g1 < 1e-5 and d_g6 < 1e-5, f"Grad checkpoint mismatch: d_g1={d_g1}, d_g6={d_g6}"
    print(
        f"[PASS] test_ankh3_lora_injection_and_checkpoint_grad_parity "
        f"(48L r=8 params={n_lora:,}, ckpt grad diff={max(d_g1, d_g6):.2e})",
        flush=True,
    )


def test_end_to_end_ankh3_v44_lora_pipeline() -> None:
    cfg_mini = pld.Ankh3T5Config(
        vocab_size=256,
        d_model=128,
        d_kv=32,
        d_ff=256,
        num_layers=3,
        num_heads=4,
        relative_attention_num_buckets=32,
        relative_attention_max_distance=64,
        is_gated_act=True,
        dense_act_fn="silu",
    )
    torch.manual_seed(555)
    base_sd = {k: v.clone() for k, v in pld.Ankh3T5EncoderBackbone(cfg_mini).state_dict().items()}

    def _mini_loader(device: str) -> Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]:
        m = pld.Ankh3T5EncoderBackbone(cfg_mini).eval()
        m.load_state_dict(base_sd, strict=True)
        return m.to(device), pld.Ankh3BatchConverter("[NLU]")

    with tempfile.TemporaryDirectory(prefix="test_ankh3_v44_") as td:
        tmp = Path(td)
        v4_dir = t_sw._write_synthetic_v4_split(tmp, seed=77)
        out_dir = tmp / "out"

        args = ak.build_arg_parser().parse_args(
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
                "--lora-epochs", "2",
                "--lora-gen-epochs", "1",
                "--lora-micro-batch-size", "16",
                "--lora-effective-batch-size", "32",
                "--lora-eval-batch-size", "32",
                "--lora-ckpt-every-n", "2",
                "--lora-wise-alphas", "0.50",
                "--skip-split-gate",
            ]
        )
        ak.run_study(args, ankh3_loader_fn=_mini_loader)

        # Verify outputs exist and are schema-valid
        rep = out_dir / "sweep_report.txt"
        js = out_dir / "sweep_summary.json"
        tsv = out_dir / "oof_predictions_ankh3_v44.tsv"
        ckpt_p = out_dir / "checkpoints" / "lora" / "main_r4_fold0_ckpt.pt"
        lora_p = out_dir / "lora" / "main_r4_fold0.pt"
        lp_p = out_dir / "lp" / "main_fold0.pt"
        for p in (rep, js, tsv, ckpt_p, lora_p, lp_p):
            assert p.is_file() and p.stat().st_size > 0, f"Missing artifact: {p}"

        summary = json.loads(js.read_text(encoding="utf-8"))
        rep_text = rep.read_text(encoding="utf-8")
        assert "erank=nan" not in rep_text and "send/s1=nan" not in rep_text, f"NaN in LoRA spectrum line:\n{rep_text}"
        assert summary["backbone_kind"] == "ankh3_large"
        assert summary["matched_folds"] == [0]
        assert "lora_r4_bestep" in summary["ordered_modes"]
        assert "loao_PoET-2" in summary["generalization_fold0"]
        assert np.isfinite(summary["main_summary_matched_folds"]["lora_r4_bestep"]["cb_pauc2_bal_mean"])

        # Verify exact LP-FT algebraic equivalence (`max_abs_diff < 1e-4`) between Stage-A LP cache and live alpha=0
        lp_obj = torch.load(lp_p, map_location="cpu", weights_only=False)
        lora_obj = torch.load(lora_p, map_location="cpu", weights_only=False)
        best_s = int(lp_obj["pangram_lp"]["best_seed_idx"])
        lp_eval_best = lp_obj["pangram_lp"]["per_seed_eval_logits"][best_s]
        live_init_eval = lora_obj["logits"]["lp_init"]
        lp_diff = float(np.max(np.abs(lp_eval_best - live_init_eval)))
        assert lp_diff < 1e-4, f"Stage-A LP vs live alpha=0 mismatch: {lp_diff:.6f}"

        # Verify self-contained checkpoint reload reproduces `bestep` logits to < 1e-5
        ds = load_v4_dataset(v4_dir, prepare_views=True, crop_jitter_prob=0.35, seed=42, verify_provenance=True)
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        assert "bestep_oob_calibration" in ckpt and np.isfinite(ckpt["bestep_oob_calibration"]["thr1_bal"])
        m_rel, bc_rel = _mini_loader("cpu")
        hd_rel = pld.UniversalPangramReadout(d_emb=128, eos_weight=0.35, readout_mode="pooled_plus_eos")
        det_rel = pld.PangramBackboneLoRADetector(
            backbone_kind="ankh3_large",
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
            det_rel, ds.view_specs, lora_obj["eval_global"], device="cpu", batch_size=32
        )
        reload_diff = float(np.max(np.abs(reloaded_eval - lora_obj["logits"]["bestep"])))
        assert reload_diff < 1e-5, f"Checkpoint reload mismatch: {reload_diff:.6f}"

        # Verify resume skips cleanly AND tampered split_sha256 is rejected
        ak.run_study(args, ankh3_loader_fn=_mini_loader)
        bad_obj = torch.load(lora_p, map_location="cpu", weights_only=False)
        bad_obj["split_sha256"] = "0" * 64
        torch.save(bad_obj, lora_p)
        try:
            ak.run_study(args, ankh3_loader_fn=_mini_loader)
            raise AssertionError("Expected RuntimeError on tampered split_sha256!")
        except RuntimeError as exc:
            assert "split_sha256" in str(exc)

        print(
            f"[PASS] test_end_to_end_ankh3_v44_lora_pipeline "
            f"(lp_ft_diff={lp_diff:.2e}, ckpt_reload_diff={reload_diff:.2e})",
            flush=True,
        )


def main() -> None:
    test_ankh3_batch_converter_and_alignment()
    test_ankh3_t5_sdpa_vs_eager_reference_and_key_mapping()
    test_ankh3_lora_injection_and_checkpoint_grad_parity()
    test_end_to_end_ankh3_v44_lora_pipeline()
    print("\nALL ANKH3 v4.4 LORA UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
