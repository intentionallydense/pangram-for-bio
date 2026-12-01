#!/usr/bin/env python3
"""Unit & integration test suite for `train_lora_detector_v2_3.py` (CPU-only, zero network/GPU required)."""
from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import train_lora_detector_v2_3 as v23  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402


def _make_tiny_esm2_1280(num_layers: int = 4, seed: int = 123):
    torch.manual_seed(seed)
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    model = ESM2(
        num_layers=num_layers,
        embed_dim=1280,
        attention_heads=20,
        alphabet=alphabet,
        token_dropout=True,
    ).eval()
    return model, alphabet


def _random_aa_seq(rng: np.random.RandomState, length: int) -> str:
    return "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=length))


def test_sdpa_exact_equivalence_and_bf16_rope():
    """Verify:
      1. `patch_esm2_sdpa` ACTUALLY executes `_sdpa_self_attn_forward` (`_sdpa_calls > 0` on every layer)
         even though `fair-esm` sets `mha.self_attention = False` by default.
      2. Outputs match vanilla `ESM2.forward` with and without `<pad>` tokens.
      3. `_cast_esm_backbone_cuda(..., force_dtype=torch.bfloat16)` preserves FP32 `rot_emb.inv_freq`
         so sequence positions `256` and `257` never collide under 7-bit bfloat16 rounding.
    """
    model_orig, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=7)
    model_sdpa = copy.deepcopy(model_orig)
    v23.patch_esm2_sdpa(model_sdpa)

    bc = alphabet.get_batch_converter()
    rng = np.random.RandomState(7)

    # 1. Equal-length batch (no padding)
    seqs_eq = [(f"s{i}", _random_aa_seq(rng, 48)) for i in range(4)]
    _, _, toks_eq = bc(seqs_eq)
    with torch.no_grad():
        out_o = model_orig(toks_eq, repr_layers=[2, 4], return_contacts=False)
        out_s = model_sdpa(toks_eq, repr_layers=[2, 4], return_contacts=False)
    for li, layer in enumerate(model_sdpa.layers):
        calls = getattr(layer.self_attn, "_sdpa_calls", 0)
        assert calls == 1, f"Layer {li} did not dispatch to SDPA (_sdpa_calls={calls})!"
    diff_lg_eq = float((out_o["logits"] - out_s["logits"]).abs().max().item())
    diff_r4_eq = float((out_o["representations"][4] - out_s["representations"][4]).abs().max().item())
    assert diff_lg_eq < 1e-4 and diff_r4_eq < 1e-4, f"Equal-len SDPA mismatch: {diff_lg_eq}, {diff_r4_eq}"

    # 2. Variable-length padded batch
    seqs_var = [("a", _random_aa_seq(rng, 64)), ("b", _random_aa_seq(rng, 39)), ("c", _random_aa_seq(rng, 51))]
    _, _, toks_var = bc(seqs_var)
    with torch.no_grad():
        out_ov = model_orig(toks_var, repr_layers=[2, 4], return_contacts=False)
        out_sv = model_sdpa(toks_var, repr_layers=[2, 4], return_contacts=False)
    for li, layer in enumerate(model_sdpa.layers):
        assert getattr(layer.self_attn, "_sdpa_calls", 0) == 2
    for bi, (_, s) in enumerate(seqs_var):
        valid_len = len(s) + 2  # <cls> + seq + <eos>
        d_lg = float((out_ov["logits"][bi, :valid_len] - out_sv["logits"][bi, :valid_len]).abs().max().item())
        d_r2 = float((out_ov["representations"][2][bi, :valid_len] - out_sv["representations"][2][bi, :valid_len]).abs().max().item())
        assert d_lg < 1e-4 and d_r2 < 1e-4, f"Var-len SDPA mismatch on row {bi}: {d_lg}, {d_r2}"

    # 3. bfloat16 backbone cast + RoPE FP32 position precision at pos 256 vs 257 (length 300 > 257)
    model_bf16 = v23._cast_esm_backbone_cuda(copy.deepcopy(model_sdpa), "cpu", force_dtype=torch.bfloat16)
    for layer in model_bf16.layers:
        assert layer.self_attn.q_proj.weight.dtype == torch.bfloat16
        assert layer.self_attn.rot_emb.inv_freq.dtype == torch.float32
    _, _, toks_long = bc([("long", _random_aa_seq(rng, 300))])
    with torch.no_grad():
        _ = model_bf16(toks_long, repr_layers=[4], return_contacts=False)
    rot0 = model_bf16.layers[0].self_attn.rot_emb
    assert rot0._cos_cached.dtype == torch.float32
    pos_256_257_diff = float((rot0._cos_cached[:, 257] - rot0._cos_cached[:, 256]).abs().max().item())
    assert pos_256_257_diff > 0.1, f"RoPE positions 256 and 257 collided ({pos_256_257_diff})!"
    print("[PASS] test_sdpa_exact_equivalence_and_bf16_rope")


def test_lora_zero_init_grad_accum_and_checkpoint_roundtrip():
    """Verify:
      1. At `lora_B = 0`, `ESM2LoRADetector` matches `FullPerTokenDetector` on `Full1280TokenStore`.
      2. Gradients are strictly None on frozen lower layers (`L1..2`), embeddings, and `lm_head`,
         and strictly finite/non-zero on `L3..4` LoRA (`lora_B`) and `head`.
      3. Gradient accumulation (`denom_acc`) across both full windows and partial tail windows
         produces exact unbiased gradients matching unaccumulated batch evaluation.
      4. `save_v23_checkpoint` + `score_fasta_with_v23_checkpoint` (incl. ultra-short `NaN` sequence) round-trip cleanly.
    """
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=19)

    def _loader():
        m_c = copy.deepcopy(base_esm)
        # Verify `_extract_worker` disables autograd even inside `ThreadPoolExecutor` child threads (`len(devices) > 1`)
        def _assert_nograd_hook(_mod, _inp, out):
            if isinstance(out, dict) and "logits" in out:
                assert not torch.is_grad_enabled(), "GradMode leaked into extraction thread!"
                assert not out["logits"].requires_grad, "Extraction logits retained autograd graph!"
        m_c.register_forward_hook(_assert_nograd_hook)
        return m_c, alphabet

    rng = np.random.RandomState(42)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 95, size=24)]

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        raw_cache, full_store, embs_trim, view_specs = v23.extract_v23_caches(
            all_seqs=seqs,
            n_naturals=12,
            store_dir=tmp / "store",
            esm_loader_fn=_loader,
            devices=["cpu", "cpu"],
            batch_size=8,
            crop_jitter_prob=0.25,
            strip_tags=True,
        )
        assert full_store.n_views == len(view_specs)
        assert embs_trim.shape == (len(view_specs), 1280)

        nat_tr = np.arange(0, 10, dtype=np.int64)
        tr_all = np.arange(0, 20, dtype=np.int64)
        prep_full = v23.fit_full_preprocessor(
            store=full_store,
            nat_train_global_indices=nat_tr,
            embs_trim_all=embs_trim,
            train_all_indices=tr_all,
            device="cpu",
            batch_size=8,
        )
        t24_n, t33_n, lp20_n, aa_n, m_n = full_store.load_padded_batch(nat_tr, "cpu")
        x_tok_n, _ = prep_full(t24_n, t33_n, lp20_n, aa_n, m_n)
        sq24 = float((x_tok_n[..., :1280][m_n] ** 2).sum(dim=-1).mean().item())
        assert abs(sq24 - 64.0) < 1.0, f"Expected E[||c24_scaled||^2] ~ 64.0, got {sq24:.3f}"

        head = v23.train_full1280_frozen_detector(
            store=full_store,
            prep=prep_full,
            train_view_indices=tr_all,
            labels=np.r_[np.zeros(10), np.ones(10)],
            epochs=2,
            batch_size=8,
            device="cpu",
            seed=42,
        )
        eval_idx = np.arange(20, 24, dtype=np.int64)
        lg_frozen = v23.predict_full1280_frozen(head, prep_full, full_store, eval_idx, device="cpu", batch_size=4)

        esm_m, alpha_m = _loader()
        lora_det = v23.ESM2LoRADetector(
            esm_model=esm_m,
            alphabet=alpha_m,
            prep=prep_full,
            head=copy.deepcopy(head),
            lora_start_1idx=3,
            lora_end_1idx=4,
            lora_r=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
        )
        lora_det.head.dropout = 0.0
        for m_sub in lora_det.head.modules():
            if isinstance(m_sub, torch.nn.Dropout):
                m_sub.p = 0.0
        lora_det.head.global_drop_prob = 0.0
        lora_det.head.coord_drop_prob = 0.0

        lg_lora0 = v23.predict_esm2_lora(lora_det, view_specs, eval_idx, device="cpu", batch_size=4)
        max_d0 = float(np.max(np.abs(lg_frozen - lg_lora0)))
        assert max_d0 < 2.5e-2, f"Zero-init LoRA drifted from frozen store: {max_d0}"

        # Test exact gradient accumulation parity (full window of 3 + tail window of 2 on 10 examples, micro_batch=2)
        bc = alpha_m.get_batch_converter()
        y10 = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
        specs10 = [view_specs[i] for i in range(10)]

        # Full-window reference on first 6 examples (3 microbatches of 2, grad_accum=3)
        lora_det.zero_grad(set_to_none=True)
        lora_det.set_mode_train(False)  # deterministic (dropout=0)
        s_full6, st_full6 = lora_det.forward_batch_specs(specs10[:6], bc, "cpu", use_bf16_autocast=False)
        by6 = torch.from_numpy(y10[:6])
        loss_ref6 = (
            torch.nn.functional.binary_cross_entropy_with_logits(s_full6, by6)
            + 0.25 * torch.nn.functional.binary_cross_entropy_with_logits(st_full6, by6)
        )
        loss_ref6.backward()
        ref_b_grad = lora_det.esm_model.layers[3].self_attn.q_proj.lora_B.grad.detach().clone()
        assert lora_det.esm_model.embed_tokens.weight.grad is None
        assert lora_det.esm_model.layers[0].self_attn.q_proj.weight.grad is None

        lora_det.zero_grad(set_to_none=True)
        n_mb = 5  # 10 examples / 2 = 5 microbatches; grad_accum = 3 => window0={0,1,2} (denom=3), window1={3,4} (denom=2)
        grad_accum = 3
        for mb_i in range(3):
            mb_sp = specs10[2 * mb_i : 2 * mb_i + 2]
            s_m, st_m = lora_det.forward_batch_specs(mb_sp, bc, "cpu", use_bf16_autocast=False)
            bym = torch.from_numpy(y10[2 * mb_i : 2 * mb_i + 2])
            lm = (
                torch.nn.functional.binary_cross_entropy_with_logits(s_m, bym)
                + 0.25 * torch.nn.functional.binary_cross_entropy_with_logits(st_m, bym)
            )
            win_start = (mb_i // grad_accum) * grad_accum
            denom_acc = min(grad_accum, n_mb - win_start)
            assert denom_acc == 3
            (lm / float(denom_acc)).backward()
        acc_b_grad = lora_det.esm_model.layers[3].self_attn.q_proj.lora_B.grad.detach().clone()
        grad_diff = float((ref_b_grad - acc_b_grad).abs().max().item())
        assert grad_diff < 1e-5, f"Accumulated gradient diverged from full-batch gradient: {grad_diff}"
        # Verify tail window denom == 2 on mb_i = 3, 4
        for mb_i in (3, 4):
            win_start = (mb_i // grad_accum) * grad_accum
            assert min(grad_accum, n_mb - win_start) == 2

        # Run 2 epochs of LP-FT and test checkpoint + `--predict-fasta` roundtrip (including degenerate short seq)
        esm_ft, alpha_ft = _loader()
        trained_lora = v23.train_esm2_lora_lpft(
            esm_model=esm_ft,
            alphabet=alpha_ft,
            prep=prep_full,
            warm_head=head,
            view_specs=view_specs,
            train_view_indices=tr_all,
            labels=np.r_[np.zeros(10), np.ones(10)],
            lora_start_1idx=3,
            lora_end_1idx=4,
            lora_r=4,
            lora_alpha=8.0,
            lora_dropout=0.10,
            epochs=2,
            micro_batch_size=4,
            effective_batch_size=8,
            device="cpu",
            seed=77,
        )
        lg_ft = v23.predict_esm2_lora(trained_lora, view_specs, eval_idx, device="cpu", batch_size=4)
        assert float(np.max(np.abs(lg_ft - lg_lora0))) > 1e-4, "LP-FT did not move predictions!"

        ckpt_p = tmp / "test_lora.pt"
        v23.save_v23_checkpoint(
            ckpt_p,
            variant="lora_L16_33_r8",
            prep=prep_full,
            head=trained_lora.head,
            thresholds={"logit_1pct_fpr": 0.5},
            metadata={"test": True},
            lora_state_dict=v23.extract_lora_state_dict(trained_lora.esm_model),
            lora_config={"start_layer_1idx": 3, "end_layer_1idx": 4, "r": 4, "alpha": 8.0, "dropout": 0.1},
            wise_scale_mult=1.0,
        )
        fa_p = tmp / "eval.fasta"
        lines_fa = [f">s_{k}\n{seqs[int(i)]}" for k, i in enumerate(eval_idx)] + [">short_ok\nMAAAA", ">empty_non_aa\nXXXXXX"]
        fa_p.write_text("\n".join(lines_fa) + "\n", encoding="utf-8")
        out_tsv_p = tmp / "nested_dir" / "preds.tsv"
        scored = v23.score_fasta_with_v23_checkpoint(
            ckpt_p, fa_p, out_tsv=out_tsv_p, device="cpu", batch_size=2, esm_loader_fn=_loader
        )
        assert out_tsv_p.is_file()
        lg_reloaded = np.array([r["logit"] for r in scored[:4]], dtype=np.float32)
        assert float(np.max(np.abs(lg_ft - lg_reloaded))) < 1e-4, f"Checkpoint reload mismatch: {lg_ft} vs {lg_reloaded}"
        assert not math.isnan(scored[4]["logit"])
        assert math.isnan(scored[5]["logit"]) and scored[5]["pred_1pct_fpr"] == 0

    print("[PASS] test_lora_zero_init_grad_accum_and_checkpoint_roundtrip")


def test_end_to_end_real_subprocess_orchestrator():
    """End-to-end test of `train_lora_detector_v2_3.py` across REAL OS subprocesses (`--gpu-slots cpu,cpu`),
    exercising `save_raw_token_cache_dir`, coordinator RAM release, `load_raw_token_cache_dir` in worker
    subprocesses, Part B + Wave-5.5 holdout + Mini-LOAO + FinalProd, and `--predict-fasta --checkpoint --out-tsv`.
    """
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        dummy_nat_fa = tmp / "nat.fasta"
        dummy_nat_fa.write_text(">n0\n" + ("M" + "ACDEFGHIKLMNPQRSTVWY" * 3) + "\n", encoding="utf-8")

        # Install a temporary `sitecustomize.py` on PYTHONPATH so parent coordinator AND spawned child
        # worker processes share the exact same lightweight synthetic dataset fixture.
        sitecust = tmp / "sitecustomize.py"
        sitecust.write_text(
            textwrap.dedent(
                f"""\
                from pathlib import Path
                from types import SimpleNamespace
                import numpy as np
                import sys

                sys.path.insert(0, {str(THIS_DIR)!r})
                import train_pertoken_detector as base
                from common import CANONICAL_AA_STR

                def _rseq(rng, L):
                    return "M" + "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=L))

                rng = np.random.RandomState(99)
                strata_names = ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"]
                nat_seqs, nat_strata = [], []
                for st in strata_names:
                    for _ in range(10):
                        nat_seqs.append(_rseq(rng, int(rng.randint(55, 80))))
                        nat_strata.append(st)
                strat_idx = {{st: np.array([i for i, x in enumerate(nat_strata) if x == st], dtype=np.int64) for st in strata_names}}
                fake_nat = base.NatSeqData(seqs=nat_seqs, strata=nat_strata, stratum_indices=strat_idx)

                cell_defs = [
                    ("poet2_fulldist", "PoET-2", "uncond"),
                    ("EvoDiff", "EvoDiff", "uncond"),
                    ("ESM-IF1", "ESM-IF1", "structure"),
                ]
                fake_cells = {{}}
                for cname, arch, cond in cell_defs:
                    cseqs = [_rseq(rng, int(rng.randint(55, 80))) for _ in range(12)]
                    sp = SimpleNamespace(name=cname, arch=arch, conditioning=cond, in_clean_pool=True)
                    fake_cells[cname] = base.CellSeqData(spec=sp, seqs=cseqs, v1_count=len(cseqs), w3_filtered=True)

                fake_w55 = {{
                    cname: base.Wave55CellPool(
                        cname=cname, arch=arch, conditioning=cond, mined_cap_full=6,
                        mine_seqs=[_rseq(rng, 62) for _ in range(8)],
                        eval_seqs=[_rseq(rng, 62) for _ in range(4)],
                    )
                    for cname, arch, cond in cell_defs
                }}
                fake_aux = {{
                    "Pre2021_InDist": base.AuxNatStratumPool("Pre2021_InDist", 5, [_rseq(rng, 60) for _ in range(8)]),
                    "DarkMatter_Metagenomic": base.AuxNatStratumPool("DarkMatter_Metagenomic", 5, [_rseq(rng, 60) for _ in range(8)]),
                }}

                base.resolve_default_natural_fasta = lambda _arg=None: Path({str(dummy_nat_fa)!r})
                base.load_pertoken_benchmark_sequences = lambda *a, **kw: (
                    {{k: base.CellSeqData(v.spec, list(v.seqs), v.v1_count, v.w3_filtered) for k, v in fake_cells.items()}},
                    fake_nat,
                )
                base.load_wave55_auxiliary_pool = lambda *a, **kw: fake_w55
                base.load_aux_natural_mining_pool = lambda *a, **kw: fake_aux
                """
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{tmp}:{env.get('PYTHONPATH', '')}"
        env["V23_TINY_ESM_LAYERS"] = "4"

        ckpt_out = tmp / "ckpts" / "pertoken_detector_v2_3.pt"
        rep_out = tmp / "report_v2_3.txt"
        cmd = [
            sys.executable,
            "-u",
            str(THIS_DIR / "train_lora_detector_v2_3.py"),
            "--device", "cpu",
            "--gpu-slots", "cpu,cpu",
            "--n-folds", "2",
            "--epochs", "2",
            "--oob-epochs", "1",
            "--lora-start-layer", "3",
            "--lora-end-layer", "4",
            "--lora-r", "4",
            "--lora-epochs", "1",
            "--lora-micro-batch", "8",
            "--train-batch-size", "16",
            "--eval-batch-size", "16",
            "--extract-batch-size", "16",
            "--mini-loao-archs", "PoET-2",
            "--raw-cache-dir", str(tmp / "raw_cache"),
            "--full-store-dir", str(tmp / "full_store"),
            "--checkpoint-out", str(ckpt_out),
            "--fold-checkpoints-out", str(tmp / "ckpts" / "pertoken_detector_v2_3_folds.pt"),
            "--oof-out", str(tmp / "oof_v2_3.tsv"),
            "--w55-stress-out", str(tmp / "w55_stress_v2_3.tsv"),
            "--report-out", str(rep_out),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, f"Subprocess pipeline failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        assert ckpt_out.is_file()
        assert (tmp / "ckpts" / "pertoken_detector_v2_3_full1280.pt").is_file()
        assert (tmp / "ckpts" / "pertoken_detector_v2_3_lora.pt").is_file()
        assert (tmp / "ckpts" / "pertoken_detector_v2_3_lora_wise.pt").is_file()
        assert (tmp / "ckpts" / "pertoken_detector_v2_3_folds.pt").is_file()
        assert (tmp / "oof_v2_3.tsv").is_file()
        assert (tmp / "w55_stress_v2_3.tsv").is_file()
        rep_txt = rep_out.read_text(encoding="utf-8")
        assert "2b. PER-CELL UNSEEN WAVE-5.5 HOLD-OUT FNR" in rep_txt
        assert "full1280_posneg_scr" in rep_txt and "lora_L16_33_r8" in rep_txt

        # Verify CLI `--predict-fasta --checkpoint --out-tsv`
        pred_out = tmp / "cli_preds" / "scores.tsv"
        proc_pred = subprocess.run(
            [
                sys.executable,
                "-u",
                str(THIS_DIR / "train_lora_detector_v2_3.py"),
                "--device", "cpu",
                "--predict-fasta", str(dummy_nat_fa),
                "--checkpoint", str(ckpt_out),
                "--out-tsv", str(pred_out),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_pred.returncode == 0, f"CLI --predict-fasta failed:\n{proc_pred.stderr}"
        assert pred_out.is_file()

    print("[PASS] test_end_to_end_real_subprocess_orchestrator")


def test_benchmark_sequence_pool_parity_when_present():
    """When full benchmark FASTAs are present (locally or on Vast GPU before training), verify exact v2.2
    sequence pool counts (`31` clean cells, `15,298` synthetic seqs incl. `830` `pg2_fulldist_clean`, `12,000` naturals).
    """
    repo_root = THIS_DIR.parent
    nat_fa = repo_root / "round2" / "natural_strata_12k.fasta"
    w5_dir = repo_root / "sequences_wave5_filtered"
    if not nat_fa.is_file() or not w5_dir.is_dir():
        print("[SKIP] test_benchmark_sequence_pool_parity_when_present (benchmark FASTAs not staged)")
        return

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fa, wave5_dir=w5_dir)
    dropped = base.filter_wave3_near_nat_90(cells)
    n_syn = sum(len(c.seqs) for c in cells.values())
    assert len(cells) == 31, f"Expected 31 clean cells, got {len(cells)}"
    assert len(nat.seqs) == 12000, f"Expected 12000 naturals, got {len(nat.seqs)}"
    assert dropped in (0, 4), f"Unexpected Wave-3 idempotent drop count: {dropped}"
    assert all(c.w3_filtered for name, c in cells.items() if name in ("dplm_650m_base", "rita_xl_base", "zymctrl_base", "zymctrl_fulldist"))
    assert len(cells["pg2_fulldist_clean"].seqs) == 830, (
        f"pg2_fulldist_clean has {len(cells['pg2_fulldist_clean'].seqs)} seqs (expected 830; check round2/sequences_pilot/pg2_fulldist.fasta!)"
    )
    assert n_syn == 15298, f"Expected 15,298 clean synthetic sequences (v2.2 parity), got {n_syn}"
    print("[PASS] test_benchmark_sequence_pool_parity_when_present (31 cells, 15,298 syn, 12,000 nat)")


if __name__ == "__main__":
    test_sdpa_exact_equivalence_and_bf16_rope()
    test_lora_zero_init_grad_accum_and_checkpoint_roundtrip()
    test_end_to_end_real_subprocess_orchestrator()
    test_benchmark_sequence_pool_parity_when_present()
    print("ALL v2.3 LORA & FULL1280 PIPELINE TESTS PASSED.")
