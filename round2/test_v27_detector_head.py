#!/usr/bin/env python3
"""Unit & integration test suite for `detector_head_v2_7.py` (`V27CleanTokenPreprocessor`,
`V27CleanPerTokenDetector`, `StratumNatQuantileTracker`, and `ESM2LoRADetectorV27`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import detector_head_v2_7 as v27  # noqa: E402
import train_lora_detector_v2_4 as v24  # noqa: E402
import train_pertoken_detector as base  # noqa: E402


def test_clean_head_structure_padding_and_uncapped_range() -> None:
    torch.manual_seed(11)
    head_152 = v27.V27CleanPerTokenDetector(d_in=152, d_model=128, n_heads=4, conv_kernel=5)
    head_186 = v27.V27CleanPerTokenDetector(d_in=186, d_model=128, n_heads=4, conv_kernel=5)

    for forbidden in ("global_proj", "tok_head", "q_skip"):
        assert not hasattr(head_152, forbidden), f"Leftover v2.4 scaffolding attribute found: {forbidden}"
    assert isinstance(head_152.pre_bn_norm, torch.nn.LayerNorm) and head_152.pre_bn_norm.normalized_shape == (512,)

    n_152 = sum(p.numel() for p in head_152.parameters() if p.requires_grad)
    n_186 = sum(p.numel() for p in head_186.parameters() if p.requires_grad)
    assert n_152 == 137_733, f"Expected 137,733 params on 152d, got {n_152}"
    assert n_186 == 142_085, f"Expected 142,085 params on 186d, got {n_186}"

    # Exact padding invariance
    head_152.eval()
    x = torch.randn(3, 42, 152)
    m = torch.zeros(3, 42, dtype=torch.bool)
    m[0, :42] = True
    m[1, :17] = True
    m[2, :1] = True
    x = x * m.unsqueeze(-1).float()

    x_pad = torch.cat([x, torch.randn(3, 55, 152)], dim=1)
    m_pad = torch.cat([m, torch.zeros(3, 55, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        s1, h1, a1 = head_152(x, m)
        s2, h2, a2 = head_152(x_pad, m_pad)
    diff = float((s1 - s2).abs().max().item())
    assert diff < 1e-6, f"Padding changed s_seq by {diff}!"
    assert torch.allclose(a1.sum(dim=1), torch.ones(3, 4), atol=1e-5)
    assert float(a2[:, 42:, :].abs().max().item()) == 0.0

    # Verify absence of LayerNorm(512) ceiling: scaling bottleneck input weights scales s_seq linearly
    with torch.no_grad():
        head_152.seq_head.weight.mul_(4.0)
        head_152.seq_head.bias.zero_()
        s_scaled, _, _ = head_152(x, m)
    assert float(s_scaled.abs().max().item()) > float(s1.abs().max().item()) * 2.5
    print(f"[PASS] V27CleanPerTokenDetector: 0 scaffolding attrs, params=152d:{n_152:,} / 186d:{n_186:,}, pad_diff={diff:.2e}")


def test_preprocessor_parity_l12_and_lowrank_adapter() -> None:
    torch.manual_seed(29)
    prep_158 = v24.DiffFoldTokenPreprocessor(n_pcs=64, d_emb=base.D_EMB, d_tok=base.D_TOK)
    with torch.no_grad():
        prep_158.mu_24.normal_(0.0, 0.2)
        prep_158.mu_33.normal_(0.0, 0.2)
        prep_158.M24.normal_(0.0, 0.1)
        prep_158.M33.normal_(0.0, 0.1)
        q24, _ = torch.linalg.qr(torch.randn(base.D_EMB, 64))
        q33, _ = torch.linalg.qr(torch.randn(base.D_EMB, 64))
        prep_158.W24.copy_(q24)
        prep_158.W33.copy_(q33)
        prep_158.SD24.copy_(torch.rand(64) + 0.5)
        prep_158.SD33.copy_(torch.rand(64) + 0.5)
        prep_158.mu_f158.normal_(0.0, 0.05)

    prep_v27 = v27.V27CleanTokenPreprocessor.from_v24_preprocessor(prep_158, adapter_r=16, adapter_dropout=0.0)
    assert len(prep_v27.adapter_parameters()) == 0

    B, L = 3, 24
    t24 = torch.randn(B, L, base.D_EMB)
    t33 = torch.randn(B, L, base.D_EMB)
    lp20 = torch.log_softmax(torch.randn(B, L, 20), dim=-1)
    aa_ids = torch.randint(0, 20, (B, L))
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[2, 14:] = False

    x_ref_158, _ = prep_158(t24, t33, lp20, aa_ids, mask)
    x_ref_152 = x_ref_158.index_select(-1, torch.tensor(v27.V27_CLEAN_152_INDICES, dtype=torch.long))
    x_v27_init, xg = prep_v27(t24, t33, lp20, aa_ids, mask)
    assert xg is None
    init_diff = float((x_ref_152 - x_v27_init).abs().max().item())
    assert init_diff < 1e-5, f"Stage-A parity mismatch: {init_diff}"

    # Unfreeze low-rank adapter, perturb proj_B, and verify WiSE-FT scale_mult=0.0 restores exact frozen basis
    prep_v27.set_adapters_trainable(True)
    assert sum(p.numel() for p in prep_v27.adapter_parameters()) == 2 * (16 * base.D_EMB + 64 * 16)
    with torch.no_grad():
        assert prep_v27.adapter24 is not None
        prep_v27.adapter24.proj_B.normal_(0.0, 0.25)
    x_adapted, _ = prep_v27(t24, t33, lp20, aa_ids, mask)
    assert float((x_adapted - x_ref_152).abs().max().item()) > 1e-2

    prep_v27.set_adapter_scale_mult(0.0)
    x_wise0, _ = prep_v27(t24, t33, lp20, aa_ids, mask)
    wise0_diff = float((x_wise0 - x_ref_152).abs().max().item())
    assert wise0_diff < 1e-5, f"WiSE-FT alpha=0 failed to restore frozen basis: {wise0_diff}"

    # Verify 186d L12 mode + fold-natural fitting (`fit_from_natural_batches`)
    prep_l12 = v27.V27CleanTokenPreprocessor(n_pcs=16, n_pcs_l12=8, d_emb=base.D_EMB, adapter_r=8)
    nat_batches = [
        {
            "t12": torch.randn(4, 20, base.D_EMB),
            "t24": torch.randn(4, 20, base.D_EMB),
            "t33": torch.randn(4, 20, base.D_EMB),
            "lp20": torch.log_softmax(torch.randn(4, 20, 20), dim=-1),
            "aa_ids": torch.randint(0, 20, (4, 20)),
            "mask": torch.ones(4, 20, dtype=torch.bool),
        }
        for _ in range(3)
    ]
    prep_l12.fit_from_natural_batches(nat_batches, tok_sample_cap_per_seq=16, seed=29)
    t12 = torch.randn(B, L, base.D_EMB, requires_grad=True)
    x_186, _ = prep_l12(t24, t33, lp20, aa_ids, mask, t12=t12)
    assert x_186.shape == (B, L, 2 * 16 + 24 + 8 + 2)
    x_186.sum().backward()
    assert t12.grad is not None and torch.isfinite(t12.grad).all()
    print(f"[PASS] V27CleanTokenPreprocessor: 152d parity={init_diff:.2e}, WiSE-FT alpha=0 parity={wise0_diff:.2e}, 186d L12 fit ok")


def test_stratum_tracker_and_stage_a_trainer() -> None:
    trk = v27.StratumNatQuantileTracker(maxlen_per_stratum=128, quantile=0.95, init_tau=1.5, tau_floor=2.8)
    s_fake = torch.tensor([0.5, 4.2, -1.0, 1.2] * 10, dtype=torch.float32)
    y_fake = torch.zeros_like(s_fake)
    st_fake = torch.tensor([0, 0, 1, 1] * 10, dtype=torch.long)
    trk.record_microbatch_detached(s_fake, y_fake, st_fake)
    eff_syn = trk.step_update()
    assert eff_syn >= 2.8, f"Expected OOB floor >= 2.8, got {eff_syn}"
    assert trk.stratum_taus[0] > trk.stratum_taus[1] + 0.5, f"Stratum separation failed: {trk.stratum_taus}"
    # Shared global ceiling in `nat_tau_tensor` (prevents lenient DarkMatter ceiling / sign inversion)
    nt = trk.nat_tau_tensor(st_fake, torch.device("cpu"))
    assert isinstance(nt, float) and abs(nt - trk.effective_nat_tau()) < 1e-6

    torch.manual_seed(77)
    tok = torch.randn(80, 28, 152, dtype=torch.float16)
    tok_f = tok.float()
    tok_f[0::2, 5:14, :12] += 1.4
    tok = tok_f.half()
    mask = torch.ones(80, 28, dtype=torch.bool)
    y = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(64)], dtype=np.float32)
    st_ids = np.array([-1 if i % 2 == 0 else (i // 2) % 4 for i in range(64)], dtype=np.int64)

    net, _ = v27.train_v27_clean_head(
        tok, mask, y, train_slots=np.arange(64), stratum_ids=st_ids, epochs=16, batch_size=16, device="cpu", seed=77
    )
    preds = v27.predict_v27_clean_head(net, tok, mask, slots=np.arange(64, 80), device="cpu")
    assert np.mean(preds[0::2]) > np.mean(preds[1::2]) + 0.8, f"Stage-A trainer failed toy separation: {preds}"
    print("[PASS] StratumNatQuantileTracker (OOB floor + per-stratum tau) & train_v27_clean_head convergence")


def test_esm2_lora_v27_end_to_end_and_layerwise_lr() -> None:
    torch.manual_seed(5)
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    tiny_esm = ESM2(num_layers=6, embed_dim=64, attention_heads=4, alphabet=alphabet, token_dropout=True)

    prep = v27.V27CleanTokenPreprocessor(n_pcs=16, n_pcs_l12=8, d_emb=64, adapter_r=4, adapter_dropout=0.0)
    head = v27.V27CleanPerTokenDetector(d_in=prep.d_tok, d_model=32, n_heads=2, dropout=0.0)

    det = v27.ESM2LoRADetectorV27(
        esm_model=tiny_esm,
        alphabet=alphabet,
        prep=prep,
        head=head,
        lora_start_1idx=3,
        lora_end_1idx=6,
        lora_r=4,
        lora_alpha=4.0,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        train_proj_adapters=True,
        ckpt_every_n=2,
    )

    groups = det.build_layerwise_lora_param_groups(
        attn_lr=1.0e-4, ffn_lr=6.0e-5, early_cutoff_1idx=4, early_lr_mult=0.5
    )
    assert len(groups) == 4, f"Expected 4 (early/main x attn/ffn) param groups, got {len(groups)}"
    assert abs(groups[0]["lr"] - 0.5e-4) < 1e-12 and abs(groups[1]["lr"] - 1.0e-4) < 1e-12

    bc = alphabet.get_batch_converter()
    specs = [
        ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK", "ISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNL", 12),
        ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "LMNPQRSTVWYACDEFGHIKLMNPQ", 11),
    ]

    det.set_mode_train(False)
    head_init_sd = {k: v.clone() for k, v in det.head.state_dict().items()}
    with torch.no_grad():
        s_init = det.forward_batch_specs(specs, bc, "cpu", use_bf16_autocast=False)

    # Single optimizer step updates both LoRA B matrices and LowRankProjAdapter B matrices
    det.set_mode_train(True)
    all_p = (
        [p for g in groups for p in g["params"]]
        + det.prep.adapter_parameters()
        + list(det.head.parameters())
    )
    opt = torch.optim.AdamW(all_p, lr=1e-3)
    s_tr = det.forward_batch_specs(specs, bc, "cpu", use_bf16_autocast=False)
    loss = v27.compute_v27_tail_loss(s_tr, torch.tensor([1.0, 0.0]), tau_syn_base=1.5, tau_nat_base=1.5)
    loss.backward()
    opt.step()

    det.set_mode_train(False)
    stage_b_snap = det.extract_stage_b_state_dict()
    with torch.no_grad():
        s_after = det.forward_batch_specs(specs, bc, "cpu", use_bf16_autocast=False)
    assert float((s_after - s_init).abs().max().item()) > 1e-4

    # WiSE-FT alpha=0.0 via `apply_wise_interpolation` must match initial frozen forward pass bit-for-bit,
    # and alpha=1.0 must match post-step Stage-B forward pass bit-for-bit!
    det.apply_wise_interpolation(head_init_sd, stage_b_snap, alpha=0.0)
    with torch.no_grad():
        s_wise0 = det.forward_batch_specs(specs, bc, "cpu", use_bf16_autocast=False)
    assert float((s_wise0 - s_init).abs().max().item()) < 1e-6, f"WiSE alpha=0 mismatch: {s_wise0 - s_init}"

    det.apply_wise_interpolation(head_init_sd, stage_b_snap, alpha=1.0)
    with torch.no_grad():
        s_wise1 = det.forward_batch_specs(specs, bc, "cpu", use_bf16_autocast=False)
    assert float((s_wise1 - s_after).abs().max().item()) < 1e-6, f"WiSE alpha=1 mismatch: {s_wise1 - s_after}"

    print("[PASS] ESM2LoRADetectorV27 end-to-end L12+L24+L33 forward/backward & layerwise LR groups")


def test_legacy_scalars_158d_and_192d_parity_and_grads() -> None:
    """Verify `include_legacy_scalars=True` matches `DiffFoldTokenPreprocessor` on all 6 legacy scalars
    (`< 1e-5`), produces `192d` with L12, and propagates clean finite gradients in Stage-B LoRA.
    """
    torch.manual_seed(31)
    B, L, D = 2, 16, 1280
    prep_158 = v24.DiffFoldTokenPreprocessor(n_pcs=64, d_emb=D)
    with torch.no_grad():
        prep_158.mu_24.normal_(0, 0.2)
        prep_158.mu_33.normal_(0, 0.2)
        prep_158.M24.normal_(0, 0.1)
        prep_158.M33.normal_(0, 0.1)
        q24, _ = torch.linalg.qr(torch.randn(D, 64))
        q33, _ = torch.linalg.qr(torch.randn(D, 64))
        prep_158.W24.copy_(q24)
        prep_158.W33.copy_(q33)
        prep_158.SD24.uniform_(0.5, 2.0)
        prep_158.SD33.uniform_(0.5, 2.0)
        prep_158.mu_f158.normal_(0, 0.05)

    prep_leg = v27.V27CleanTokenPreprocessor.from_v24_preprocessor(
        prep_158, adapter_r=8, include_legacy_scalars=True
    )
    assert prep_leg.d_tok == 158 and hasattr(prep_leg, "SD24") and hasattr(prep_leg, "SD33")

    t24 = torch.randn(B, L, D, requires_grad=True)
    t33 = torch.randn(B, L, D, requires_grad=True)
    lp20 = torch.log_softmax(torch.randn(B, L, 20), dim=-1).detach().requires_grad_(True)
    aa_ids = torch.randint(0, 20, (B, L))
    mask = torch.ones((B, L), dtype=torch.bool)
    mask[1, 11:] = False

    x_ref, _ = prep_158(t24.detach(), t33.detach(), lp20.detach(), aa_ids, mask)
    x_got, _ = prep_leg(t24, t33, lp20, aa_ids, mask)
    sel_cols = list(v27.V27_CLEAN_152_INDICES) + list(v27.V27_LEGACY_SCALAR_INDICES)
    diff_all = float((x_got.detach() - x_ref[:, :, sel_cols]).abs().max().item())
    diff_leg = float((x_got.detach()[:, :, -6:] - x_ref[:, :, list(v27.V27_LEGACY_SCALAR_INDICES)]).abs().max().item())
    assert diff_all < 1e-5, f"158d legacy-scalar parity mismatch: {diff_all}"
    assert diff_leg < 1e-5, f"6 legacy scalar parity mismatch: {diff_leg}"

    # Verify finite backward gradients through all 6 legacy scalars
    x_got[:, :, -6:].pow(2).sum().backward()
    assert t24.grad is not None and torch.isfinite(t24.grad).all() and float(t24.grad.abs().sum()) > 0
    assert t33.grad is not None and torch.isfinite(t33.grad).all() and float(t33.grad.abs().sum()) > 0
    assert lp20.grad is not None and torch.isfinite(lp20.grad).all() and float(lp20.grad.abs().sum()) > 0

    # Verify 192d (L12 + 6 legacy scalars) natural fit + forward
    prep_192 = v27.V27CleanTokenPreprocessor(
        n_pcs=64, n_pcs_l12=32, d_emb=D, adapter_r=8, include_legacy_scalars=True
    )
    assert prep_192.d_tok == v27.D_TOK_V27_L12_SCALARS == 192
    t12 = torch.randn(B, L, D)
    prep_192.fit_from_natural_batches(
        [{"t12": t12, "t24": t24.detach(), "t33": t33.detach(), "lp20": lp20.detach(), "aa_ids": aa_ids, "mask": mask}]
    )
    x192, _ = prep_192(t24.detach(), t33.detach(), lp20.detach(), aa_ids, mask, t12=t12)
    assert x192.shape == (B, L, 192) and torch.isfinite(x192).all()
    assert v27.infer_legacy_scalar_mode_from_prep_sd(prep_192.state_dict()) == "all6"

    # Verify `logit2` (`margin_lp/3`, `rank_mass` ONLY -> 154d / 188d, zero unsigned norms & zero SD24/SD33 buffers)
    prep_l2 = v27.V27CleanTokenPreprocessor.from_v24_preprocessor(
        prep_158, adapter_r=8, legacy_scalar_mode="logit2"
    )
    assert prep_l2.d_tok == 154 and not hasattr(prep_l2, "SD24") and not hasattr(prep_l2, "SD33")
    assert v27.infer_legacy_scalar_mode_from_prep_sd(prep_l2.state_dict()) == "logit2"
    x_l2, _ = prep_l2(t24.detach(), t33.detach(), lp20.detach(), aa_ids, mask)
    sel_l2 = list(v27.V27_CLEAN_152_INDICES) + list(v27.V27_LOGIT2_SCALAR_INDICES)
    diff_l2 = float((x_l2 - x_ref[:, :, sel_l2]).abs().max().item())
    assert diff_l2 < 1e-5, f"154d logit2 parity mismatch: {diff_l2}"

    prep_188 = v27.V27CleanTokenPreprocessor(
        n_pcs=64, n_pcs_l12=32, d_emb=D, adapter_r=8, legacy_scalar_mode="logit2"
    )
    assert prep_188.d_tok == v27.D_TOK_V27_L12_LOGIT2 == 188
    assert v27.infer_legacy_scalar_mode_from_prep_sd(prep_188.state_dict()) == "logit2"
    prep_188.fit_from_natural_batches(
        [{"t12": t12, "t24": t24.detach(), "t33": t33.detach(), "lp20": lp20.detach(), "aa_ids": aa_ids, "mask": mask}]
    )
    x188, _ = prep_188(t24.detach(), t33.detach(), lp20.detach(), aa_ids, mask, t12=t12)
    assert x188.shape == (B, L, 188) and torch.isfinite(x188).all()
    print(f"[PASS] V27CleanTokenPreprocessor legacy scalars: 158d={diff_all:.2e}, leg6={diff_leg:.2e}, 154d_logit2={diff_l2:.2e}, 188d/192d ok")


def test_crossfit_ensemble_head_routing_and_roundtrip() -> None:
    torch.manual_seed(1337)
    B, L, D_IN = 4, 16, 188
    heads_a = [v27.V27CleanPerTokenDetector(d_in=D_IN, d_model=32, n_heads=2, dropout=0.0).eval() for _ in range(2)]
    heads_b = [v27.V27CleanPerTokenDetector(d_in=D_IN, d_model=32, n_heads=2, dropout=0.0).eval() for _ in range(2)]
    cf = v27.CrossFitEnsembleHead(heads_a=heads_a, heads_b=heads_b).eval()

    x = torch.randn(B, L, D_IN, requires_grad=True)
    m = torch.ones((B, L), dtype=torch.bool)
    m[3, 10:] = False

    s_a_ref = torch.stack([h(x, m, None)[0] for h in heads_a], dim=0).mean(dim=0)
    s_b_ref = torch.stack([h(x, m, None)[0] for h in heads_b], dim=0).mean(dim=0)

    # Eval mode (`half_ids=None`) averages both ensembles equally
    s_eval, _, _ = cf(x, m, None, half_ids=None)
    assert float((s_eval - 0.5 * (s_a_ref + s_b_ref)).abs().max().item()) < 1e-6

    # Training routing: S1 (`half_id == 1`) -> Head_A; S0 (`half_id == 0`) -> Head_B
    half_ids = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    s_route, _, _ = cf(x, m, None, half_ids=half_ids)
    expected = torch.where(half_ids == 1, s_a_ref, s_b_ref)
    assert float((s_route - expected).abs().max().item()) < 1e-6

    # Gradient flows cleanly through routed head into x
    s_route.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().sum()) > 0

    # Round-trip `from_state_dict`
    sd = cf.state_dict()
    assert v27.CrossFitEnsembleHead.is_crossfit_state_dict(sd)
    cf2 = v27.CrossFitEnsembleHead.from_state_dict(sd, d_in=D_IN, d_model=32, n_heads=2, dropout=0.0).eval()
    s_eval2, _, _ = cf2(x.detach(), m, None, half_ids=None)
    assert float((s_eval2 - s_eval.detach()).abs().max().item()) < 1e-6
    print("[PASS] CrossFitEnsembleHead routing (S1->Head_A, S0->Head_B, eval=mean) & from_state_dict round-trip ok")


def test_stage_a_hard_overlap_no_logit_runaway() -> None:
    """Regression test for the v3 Stage-A logit-runaway phase transition:
    1) `StratumNatQuantileTracker` upper caps (`max_syn_tau=4.5, max_nat_tau=4.0`) bound effective taus
       even if raw `train_tau_obs` spikes while preserving `train_tau_obs` as an unclipped diagnostic.
    2) `compute_v27_tail_loss` soft outer wall has zero effect inside `[-10, +10]` and restoring grad outside.
    3) 400+ AdamW steps under hard-overlap matched-family paired training keep logits, `tau`, and
       bottleneck singular value ratio `s1/s2` strictly bounded.
    4) `runaway_q99_abort` fires cleanly when `oob_nat_q99` exceeds the threshold.
    """
    # 1) Tracker upper caps
    trk = v27.StratumNatQuantileTracker(
        maxlen_per_stratum=128, quantile=0.985, init_tau=1.5, max_syn_tau=4.5, max_nat_tau=4.0
    )
    for _ in range(25):
        s_hi = torch.full((64,), 25.0, dtype=torch.float32)
        y_n = torch.zeros(64, dtype=torch.float32)
        trk.record_microbatch_detached(s_hi, y_n)
        trk.step_update()
    assert trk.train_tau_obs > 15.0, f"Expected raw diagnostic train_tau_obs > 15, got {trk.train_tau_obs}"
    assert trk.effective_syn_tau() == 4.5, f"Expected capped syn tau 4.5, got {trk.effective_syn_tau()}"
    assert trk.effective_nat_tau() == 4.0, f"Expected capped nat tau 4.0, got {trk.effective_nat_tau()}"

    # 2) Outer logit wall: zero diff inside [-10, +10], positive penalty & restoring grad outside
    s_in = torch.tensor([-9.5, -2.0, 0.0, 4.0, 9.5], dtype=torch.float32)
    y_in = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    l_wall = v27.compute_v27_tail_loss(s_in, y_in, 3.0, 3.0, logit_wall_thresh=10.0, logit_wall_weight=1e-2)
    l_nowall = v27.compute_v27_tail_loss(s_in, y_in, 3.0, 3.0, logit_wall_thresh=10.0, logit_wall_weight=0.0)
    assert abs(float(l_wall.item() - l_nowall.item())) < 1e-7, "Outer wall must be zero inside [-10, +10]"

    s_out = torch.tensor([15.0, -15.0], dtype=torch.float32, requires_grad=True)
    y_out = torch.tensor([1.0, 0.0], dtype=torch.float32)
    l_out = v27.compute_v27_tail_loss(s_out, y_out, 4.5, 4.0, tail_weight=0.0, label_smooth=0.0, logit_wall_thresh=10.0, logit_wall_weight=1e-2)
    l_out.backward()
    assert s_out.grad is not None and float(s_out.grad[0]) > 0.04 and float(s_out.grad[1]) < -0.04

    # 3) Hard-overlap paired Stage-A stress test (~400 AdamW steps)
    torch.manual_seed(2026)
    n_pairs = 256
    n_tot = 2 * n_pairs + 64  # +64 OOB (32 syn + 32 nat)
    tok = torch.randn(n_tot, 16, 48, dtype=torch.float32)
    # Matched pairs share identical family base signal + weak synthetic delta (hard overlap: P(syn < tau) > 0.5)
    fam_sig = torch.randn(n_pairs, 1, 48) * 0.9
    tok[:n_pairs] = fam_sig + 0.35 * torch.randn(n_pairs, 16, 48)
    tok[:n_pairs, :6, :6] += 0.35  # subtle synthetic signal
    tok[n_pairs : 2 * n_pairs] = fam_sig + 0.35 * torch.randn(n_pairs, 16, 48)
    mask = torch.ones(n_tot, 16, dtype=torch.bool)
    y_tr = np.r_[np.ones(n_pairs, dtype=np.float32), np.zeros(n_pairs, dtype=np.float32)]
    pair_edges = np.column_stack([np.arange(n_pairs, dtype=np.int64), np.arange(n_pairs, 2 * n_pairs, dtype=np.int64)])
    oob_syn = np.arange(2 * n_pairs, 2 * n_pairs + 32, dtype=np.int64)
    oob_nat = np.arange(2 * n_pairs + 32, n_tot, dtype=np.int64)

    def _simple_oob(sn: np.ndarray, ss: np.ndarray) -> dict:
        q99 = float(np.quantile(sn, 0.99))
        return {"oob_score": float(np.mean(ss > q99)), "oob_cb_pauc2": 0.5, "oob_nat_q99": q99}

    net, final_tau = v27.train_v27_clean_head(
        tok.half(),
        mask,
        y_tr,
        train_slots=np.arange(2 * n_pairs, dtype=np.int64),
        d_model=32,
        n_heads=2,
        epochs=16,
        batch_size=24,  # ~22 steps/epoch -> ~352 AdamW steps
        lr=2.0e-3,
        pair_edges=pair_edges,
        paired_co_batch=True,
        paired_loss_weight=0.35,
        oob_nat_slots=oob_nat,
        oob_syn_slots=oob_syn,
        oob_score_fn=_simple_oob,
        select_mode="best_oob",
        min_oob_epoch=3,
        device="cpu",
        seed=2026,
    )
    sn_eval = v27.predict_v27_clean_head(net, tok.half(), mask, slots=oob_nat, device="cpu")
    ss_eval = v27.predict_v27_clean_head(net, tok.half(), mask, slots=oob_syn, device="cpu")
    q99_oob = float(np.quantile(sn_eval, 0.99))
    max_abs = float(max(np.max(np.abs(sn_eval)), np.max(np.abs(ss_eval))))
    w1_sv = torch.linalg.svdvals(net.bottleneck[0].weight.detach().float())
    sv_ratio = float((w1_sv[0] / w1_sv[1].clamp(min=1e-6)).item())

    assert final_tau <= 4.5 + 1e-6, f"final_tau exceeded 4.5 cap: {final_tau}"
    assert q99_oob < 12.0, f"OOB nat q99 runaway: {q99_oob}"
    assert max_abs < 25.0, f"Max |logit| runaway: {max_abs}"
    assert sv_ratio < 3.5, f"Bottleneck rank-1 blowup detected: s1/s2={sv_ratio:.2f}"

    # 4) Verify runaway_q99_abort triggers fast-fail cleanly
    fired = False
    try:
        v27.train_v27_clean_head(
            tok.half(),
            mask,
            y_tr,
            train_slots=np.arange(2 * n_pairs, dtype=np.int64),
            d_model=16,
            n_heads=2,
            epochs=2,
            batch_size=64,
            oob_nat_slots=oob_nat,
            oob_syn_slots=oob_syn,
            oob_score_fn=_simple_oob,
            runaway_q99_abort=1e-6,
            device="cpu",
            seed=2026,
        )
    except RuntimeError as exc:
        fired = "Stage-A logit runaway detected" in str(exc)
    assert fired, "Expected runaway_q99_abort to raise RuntimeError on epoch 1!"
    print(
        f"[PASS] Stage-A runaway regression guard: tau={final_tau:+.2f}, oob_q99={q99_oob:+.2f}, "
        f"max|s|={max_abs:.2f}, W1 s1/s2={sv_ratio:.2f}, fast-fail guard ok"
    )


def main() -> None:
    test_clean_head_structure_padding_and_uncapped_range()
    test_preprocessor_parity_l12_and_lowrank_adapter()
    test_stratum_tracker_and_stage_a_trainer()
    test_esm2_lora_v27_end_to_end_and_layerwise_lr()
    test_legacy_scalars_158d_and_192d_parity_and_grads()
    test_crossfit_ensemble_head_routing_and_roundtrip()
    test_stage_a_hard_overlap_no_logit_runaway()
    print("ALL v2.7 DETECTOR HEAD TESTS PASSED.")


if __name__ == "__main__":
    main()
