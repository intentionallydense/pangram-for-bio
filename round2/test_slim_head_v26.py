#!/usr/bin/env python3
"""Unit & parity test suite for `eval_slim_head_v26.py` (`SlimPerTokenDetector` + `SlimDiffFoldTokenPreprocessor`)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_slim_head_v26 as slim  # noqa: E402
import train_lora_detector_v2_4 as v24  # noqa: E402
import train_lora_detector_v2_6 as v26  # noqa: E402
import train_pertoken_detector as base  # noqa: E402


def test_slim_preprocessor_parity() -> None:
    torch.manual_seed(42)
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

    slim_prep = slim.SlimDiffFoldTokenPreprocessor.from_fold_preprocessor(prep_158)

    B, L = 4, 37
    t24 = torch.randn(B, L, base.D_EMB, requires_grad=True)
    t33 = torch.randn(B, L, base.D_EMB, requires_grad=True)
    lp20 = torch.log_softmax(torch.randn(B, L, 20), dim=-1).detach().requires_grad_(True)
    aa_ids = torch.randint(0, 20, (B, L))
    mask = torch.zeros(B, L, dtype=torch.bool)
    for i, ln in enumerate([37, 29, 12, 1]):
        mask[i, :ln] = True

    x158, _ = prep_158(t24, t33, lp20, aa_ids, mask)
    x152_ref = x158.index_select(-1, torch.tensor(slim.SLIM_152_INDICES, dtype=torch.long))
    x152_got, xg_got = slim_prep(t24, t33, lp20, aa_ids, mask)

    assert xg_got is None
    max_diff = float((x152_ref - x152_got).abs().max().item())
    assert max_diff < 1e-5, f"SlimDiffFoldTokenPreprocessor mismatch: {max_diff}"

    loss = x152_got.sum()
    loss.backward()
    assert t24.grad is not None and torch.isfinite(t24.grad).all()
    assert t33.grad is not None and torch.isfinite(t33.grad).all()
    print(f"[PASS] SlimDiffFoldTokenPreprocessor 152d parity (max_diff={max_diff:.2e}) & clean gradients")


def test_slim_head_properties_and_padding_invariance() -> None:
    torch.manual_seed(7)
    old_head = v24.UncappedPerTokenDetector(d_in=158, d_global=1280, d_model=128, n_heads=4)
    slim_p3 = slim.SlimPerTokenDetector(d_in=152, d_model=112, use_win25_pool=False)
    slim_p4 = slim.SlimPerTokenDetector(d_in=152, d_model=112, use_win25_pool=True)

    n_old = slim.count_trainable_params(old_head)
    n_p3 = slim.count_trainable_params(slim_p3)
    n_p4 = slim.count_trainable_params(slim_p4)
    assert 35_000 <= n_p4 <= 45_000, f"Unexpected slim param count: {n_p4}"
    print(f"[PASS] Parameter counts: old={n_old:,} vs slim_pool3={n_p3:,} vs slim_pool4={n_p4:,} ({100.0*n_p4/n_old:.1f}%)")

    slim_p4.eval()
    for L in (1, 8, 25, 93):
        x = torch.randn(3, L, 152)
        m = torch.ones(3, L, dtype=torch.bool)
        if L >= 8:
            m[1, L // 2 :] = False
        s_seq, p_feats, s_tok = slim_p4(x, m, None)
        assert s_seq.shape == (3,)
        assert p_feats.shape == (3, 4)
        assert s_tok.shape == (3, L)
        assert torch.isfinite(s_seq).all()

    # Exact padding invariance: appending 60 masked-out zero/garbage columns must not change s_seq!
    x_short = torch.randn(2, 40, 152)
    m_short = torch.zeros(2, 40, dtype=torch.bool)
    m_short[0, :40] = True
    m_short[1, :19] = True
    x_short = x_short * m_short.unsqueeze(-1).float()

    x_pad = torch.cat([x_short, torch.randn(2, 60, 152)], dim=1)
    m_pad = torch.cat([m_short, torch.zeros(2, 60, dtype=torch.bool)], dim=1)

    with torch.no_grad():
        s1, pf1, _ = slim_p4(x_short, m_short, None)
        s2, pf2, _ = slim_p4(x_pad, m_pad, None)
    pad_diff = float((s1 - s2).abs().max().item())
    assert pad_diff < 1e-5, f"Padding changed s_seq by {pad_diff}!"
    print(f"[PASS] Exact padding invariance across L in {{1,8,25,93}} (pad_diff={pad_diff:.2e})")


def test_trainer_bit_parity_and_convergence(device: str = "cpu") -> None:
    torch.manual_seed(123)
    N_tot, L, D = 96, 36, 158
    tok_cpu = torch.randn(N_tot, L, D, dtype=torch.float16)
    mask_cpu = torch.ones(N_tot, L, dtype=torch.bool)
    mask_cpu[:, 28:] = False
    glob_cpu = torch.randn(N_tot, base.D_EMB, dtype=torch.float32)

    slots = np.arange(80, dtype=np.int64)
    ev_slots = np.arange(80, 96, dtype=np.int64)
    y = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(80)], dtype=np.float32)
    # Inject synthetic signal in tok_cpu[:80:2, :15, :8]
    tok_f = tok_cpu.float()
    tok_f[0:80:2, :15, :8] += 1.25
    tok_f[80::2, :15, :8] += 1.25
    tok_cpu = tok_f.half()
    w = np.ones(80, dtype=np.float32)

    net_v26, tau_v26 = v26.train_v26_uncapped_head(
        tok_cpu, mask_cpu, glob_cpu, y, train_slots=slots, sample_weights=w, epochs=3, batch_size=32, device=device, seed=999
    )
    net_rep, tau_rep = slim.train_uncapped_ablation_cpu_stream(
        tok_cpu, mask_cpu, glob_cpu, y, train_slots=slots, sample_weights=w, use_global=True, col_indices=None,
        epochs=3, batch_size=32, device=device, seed=999,
    )
    p_v26 = v26.predict_logits_cpu_stream(net_v26, tok_cpu, mask_cpu, glob_cpu, slots=ev_slots, device=device)
    p_rep = slim.predict_head_cpu_stream(net_rep, tok_cpu, mask_cpu, glob_cpu, slots=ev_slots, device=device)
    diff = float(np.max(np.abs(p_v26 - p_rep)))
    assert diff == 0.0 and abs(tau_v26 - tau_rep) < 1e-9, f"Repro trainer diverged: diff={diff}"

    net_slim, _ = slim.train_slim_head_cpu_stream(
        tok_cpu, mask_cpu, y, train_slots=slots, sample_weights=w, col_indices=slim.SLIM_152_INDICES,
        epochs=6, batch_size=32, device=device, seed=999,
    )
    p_slim = slim.predict_head_cpu_stream(
        net_slim, tok_cpu, mask_cpu, None, slots=ev_slots, col_indices=slim.SLIM_152_INDICES, device=device
    )
    assert np.mean(p_slim[0::2]) > np.mean(p_slim[1::2]) + 0.5, f"Slim head failed toy separation: {p_slim}"
    print(f"[PASS] Bit-for-bit v2.6 baseline parity (diff={diff:.1e}) & slim trainer convergence on {device}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-preflight", action="store_true")
    args = ap.parse_args()

    dev = "cuda:0" if (args.fast_preflight and torch.cuda.is_available()) else "cpu"
    test_slim_preprocessor_parity()
    test_slim_head_properties_and_padding_invariance()
    test_trainer_bit_parity_and_convergence(device=dev)
    print("ALL SLIM HEAD PREFLIGHT TESTS PASSED.")


if __name__ == "__main__":
    main()
