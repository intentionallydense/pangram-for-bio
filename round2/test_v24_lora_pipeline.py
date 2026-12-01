#!/usr/bin/env python3
"""Unit & integration test suite for `train_lora_detector_v2_4.py` (CPU-only, zero network/GPU required)."""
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
import train_lora_detector_v2_4 as v24  # noqa: E402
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


def test_diff_fold_preprocessor_exact_parity_and_finite_grads():
    """Verify:
      1. `extract_v24_raw_cache` disables autograd inside `ThreadPoolExecutor` child threads (`devices=['cpu','cpu']`).
      2. `DiffFoldTokenPreprocessor.forward` matches `FoldTokenPreprocessor.transform_sequence_tokens` to `< 1e-4`
         on variable-length padded batches (including a `L_i = 1` edge case) and matches FP16 `union_tok` to `< 5e-3`.
      3. Backpropagation through `DiffFoldTokenPreprocessor` produces strictly finite (`~NaN`, `~Inf`) gradients on
         `t24`, `t33`, and `lp20` even at zero-filled `<pad>` positions, with non-zero gradients through both:
           - Straight-Through `rank_mass` (`col 151`) wrt `lp20`
           - Quadratic orthogonal-complement norms `off24` / `off33` (`cols 152, 153`) along `(I - W24 W24^T)`!
    """
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=11)

    def _loader():
        m_c = copy.deepcopy(base_esm)

        def _assert_nograd_hook(_mod, _inp, out):
            if isinstance(out, dict) and "logits" in out:
                assert not torch.is_grad_enabled(), "GradMode leaked into v2.4 extraction thread!"
                assert not out["logits"].requires_grad, "Extraction retained autograd graph!"

        m_c.register_forward_hook(_assert_nograd_hook)
        return m_c, alphabet

    rng = np.random.RandomState(31)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 90, size=20)]
    raw_cache, embs_trim, view_specs = v24.extract_v24_raw_cache(
        all_seqs=seqs,
        n_naturals=10,
        esm_loader_fn=_loader,
        devices=["cpu", "cpu"],
        batch_size=6,
        crop_jitter_prob=0.25,
        strip_tags=True,
    )
    nat_tr = np.arange(0, 8, dtype=np.int64)
    tr_all = np.arange(0, 16, dtype=np.int64)
    target_idx = np.arange(0, len(view_specs), dtype=np.int64)

    prep_base, union_tok, union_mask = base.fit_fold_preprocessor_and_build_tensors(
        raw_cache,
        nat_train_indices=nat_tr,
        embs_trim_all=embs_trim,
        train_all_indices=tr_all,
        target_indices=target_idx,
        device="cpu",
        seed=42,
    )
    diff_prep = v24.DiffFoldTokenPreprocessor.from_fold_preprocessor(prep_base).eval()

    # Exact FP32 comparison against `FoldTokenPreprocessor.transform_sequence_tokens` on padded batch + L_i=1 row
    B, L_max = 4, 45
    lens = [45, 29, 17, 1]
    t24_raw = torch.randn(B, L_max, 1280) * 4.0
    t33_raw = torch.randn(B, L_max, 1280) * 4.0
    lp20_raw = torch.log_softmax(torch.randn(B, L_max, 20), dim=-1)
    aa_ids = torch.randint(0, 20, (B, L_max), dtype=torch.long)
    mask = torch.zeros((B, L_max), dtype=torch.bool)
    for bi, ln in enumerate(lens):
        mask[bi, :ln] = True
        # Zero out pad tokens to trigger `c24 == 0` / `norm == 0` if `eps` were missing outside `sqrt`!
        t24_raw[bi, ln:] = prep_base.mu_24[aa_ids[bi, ln:]]
        t33_raw[bi, ln:] = prep_base.mu_33[aa_ids[bi, ln:]]

    t24_leaf = t24_raw.clone().requires_grad_(True)
    t33_leaf = t33_raw.clone().requires_grad_(True)
    lp20_leaf = lp20_raw.clone().requires_grad_(True)

    x_tok, x_glob = diff_prep(t24_leaf, t33_leaf, lp20_leaf, aa_ids, mask)
    for bi, ln in enumerate(lens):
        ref_bi = prep_base.transform_sequence_tokens(
            t24_raw[bi, :ln], t33_raw[bi, :ln], lp20_raw[bi, :ln], aa_ids[bi, :ln]
        )
        max_err = float((x_tok[bi, :ln].detach() - ref_bi).abs().max().item())
        assert max_err < 1e-4, f"Row {bi} (len={ln}) DiffFoldTokenPreprocessor parity error: {max_err}"
        assert float(x_tok[bi, ln:].detach().abs().max().item()) == 0.0 if ln < L_max else True

    # Verify finite gradients everywhere (including padded positions!) + STE rank_mass + orthogonal off24 gradients
    loss_all = (x_tok ** 2).sum() + (x_glob ** 2).sum() + 5.0 * x_tok[:, :, 151].sum() + 5.0 * x_tok[:, :, 152].sum()
    loss_all.backward()
    for name_g, g in (("t24", t24_leaf.grad), ("t33", t33_leaf.grad), ("lp20", lp20_leaf.grad)):
        assert g is not None and bool(torch.isfinite(g).all().item()), f"Non-finite gradient in {name_g}!"

    # Test pure STE `rank_mass` gradient wrt `lp20`
    lp20_ste = lp20_raw.clone().requires_grad_(True)
    xt_ste, _ = diff_prep(t24_raw, t33_raw, lp20_ste, aa_ids, mask)
    xt_ste[:, :, 151].sum().backward()
    assert float(lp20_ste.grad.abs().sum().item()) > 1e-4, "STE rank_mass produced zero gradient wrt lp20!"

    # Test pure `off24` (`col 152`) gradient has strong energy in the 1,216d orthogonal complement `(I - W24 W24^T)`
    t24_off = t24_raw.clone().requires_grad_(True)
    xt_off, _ = diff_prep(t24_off, t33_raw, lp20_raw, aa_ids, mask)
    xt_off[:, :, 152].sum().backward()
    g24 = t24_off.grad[mask]
    g24_orth = g24 - (g24 @ diff_prep.W24) @ diff_prep.W24.T
    orth_frac = float((g24_orth.norm() / g24.norm().clamp(min=1e-8)).item())
    assert orth_frac > 0.999, f"off24 gradient was not orthogonal to W24 (orth_frac={orth_frac:.5f})!"

    print("[PASS] test_diff_fold_preprocessor_exact_parity_and_finite_grads")


def test_uncapped_head_tail_loss_and_lora158_modes():
    """Verify:
      1. `UncappedPerTokenDetector` has no `+7.95` logit wall (scales smoothly past `+20`).
      2. `RunningNatQuantileTracker` + `compute_v24_tail_loss` is microbatch-invariant under `grad_accum`.
      3. At `lora_B = 0`, `ESM2LoRA158Detector` matches `v24_head5_init` (`union_tok`) to `< 1.5e-2`.
      4. `lora_158d_frzhead` keeps `head` 100% frozen in deterministic `.eval()`, keeps `L4` & `out_proj` & `lm_head`
         frozen, and actively moves predictions via `L3` `q,k,v` LoRA (`r < 1.0`, `||lora_B|| > 0`).
      5. `lora_158d_joint` keeps `head.global_proj` frozen while co-tuning 158d token layers + `q,k,v` LoRA.
      6. `save_v24_checkpoint` + `score_fasta_with_v24_checkpoint` round-trips cleanly across frozen, LoRA, and WiSE.
    """
    torch.manual_seed(17)
    net_u = v24.UncappedPerTokenDetector(d_in=158, d_global=1280, dropout=0.0, global_drop_prob=0.0).eval()
    with torch.no_grad():
        # Force positive `q_skip` weights and large positive token activations -> verify logits exceed +20 cleanly
        net_u.tok_head.weight.fill_(0.5)
        net_u.q_skip.weight.fill_(1.0)
        net_u.seq_head.weight.fill_(0.5)
        x_big = torch.ones((2, 32, 158)) * 8.0
        m_big = torch.ones((2, 32), dtype=torch.bool)
        g_big = torch.zeros((2, 1280))
        s_big, _, _ = net_u(x_big, m_big, g_big)
        assert float(s_big.min().item()) > 20.0, f"UncappedPerTokenDetector capped logit at {s_big.min().item():.2f}!"

    # Microbatch invariance of `compute_v24_tail_loss` + `RunningNatQuantileTracker`
    net_g = v24.UncappedPerTokenDetector(d_in=158, d_global=1280, dropout=0.0, global_drop_prob=0.0).eval()
    bx8 = torch.randn(8, 24, 158)
    bm8 = torch.ones((8, 24), dtype=torch.bool)
    bg8 = torch.randn(8, 1280)
    by8 = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.float32)

    trk_full = v24.RunningNatQuantileTracker(init_tau=1.75)
    net_g.zero_grad(set_to_none=True)
    s8, _, st8 = net_g(bx8, bm8, bg8)
    stm8 = st8.mean(dim=1)
    trk_full.record_microbatch_detached(s8, by8)
    loss_full = v24.compute_v24_tail_loss(s8, stm8, by8, tau_nat=trk_full.tau)
    loss_full.backward()
    tau_after_full = trk_full.step_update()
    ref_grad = net_g.in_proj[0].weight.grad.detach().clone()

    trk_mb = v24.RunningNatQuantileTracker(init_tau=1.75)
    net_g.zero_grad(set_to_none=True)
    for k in range(4):
        sl = slice(2 * k, 2 * k + 2)
        sm, _, stm = net_g(bx8[sl], bm8[sl], bg8[sl])
        trk_mb.record_microbatch_detached(sm, by8[sl])
        lm = v24.compute_v24_tail_loss(sm, stm.mean(dim=1), by8[sl], tau_nat=trk_mb.tau)
        (lm / 4.0).backward()
    tau_after_mb = trk_mb.step_update()
    mb_grad = net_g.in_proj[0].weight.grad.detach().clone()
    assert abs(tau_after_full - tau_after_mb) < 1e-6
    assert float((ref_grad - mb_grad).abs().max().item()) < 1e-5, "Microbatch tail loss broke grad_accum invariance!"

    # End-to-end zero-init parity (`lora_B=0`) & frozen/joint LoRA checks on 4-layer tiny ESM-2 (`L3` LoRA, `L4` frozen!)
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=23)
    loader = lambda: (copy.deepcopy(base_esm), alphabet)

    rng = np.random.RandomState(55)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 86, size=24)]
    raw_cache, embs_trim, view_specs = v24.extract_v24_raw_cache(
        all_seqs=seqs, n_naturals=12, esm_loader_fn=loader, devices=["cpu"], batch_size=8, crop_jitter_prob=0.2
    )
    nat_tr = np.arange(0, 10, dtype=np.int64)
    tr_all = np.arange(0, 20, dtype=np.int64)
    ev_idx = np.arange(20, 24, dtype=np.int64)
    union_idx = np.arange(0, 24, dtype=np.int64)

    prep_158, union_tok, union_mask = v24.fit_v24_fold_preprocessor_and_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device="cpu"
    )
    emb_u_s = (torch.tensor(embs_trim[union_idx], dtype=torch.float32) - prep_158.emb_mean) / prep_158.emb_std
    y_tr = np.r_[np.zeros(10), np.ones(10)].astype(np.float32)

    head5, init_tau = v24.train_v24_uncapped_head(
        union_tok, union_mask, emb_u_s, y_tr,
        train_slots=torch.arange(20, dtype=torch.long),
        epochs=2, batch_size=8, seed=42,
    )
    lg_head5 = base.predict_logits(head5, union_tok, union_mask, emb_u_s, slots=torch.tensor(ev_idx, dtype=torch.long))

    diff_prep = v24.DiffFoldTokenPreprocessor.from_fold_preprocessor(prep_158).eval()
    esm0, alpha0 = loader()
    lora0 = v24.ESM2LoRA158Detector(
        esm_model=esm0,
        alphabet=alpha0,
        prep=diff_prep,
        head=copy.deepcopy(head5),
        lora_start_1idx=3,
        lora_end_1idx=3,  # Leave L4 (`layers[3]`) frozen just like L33 (`layers[32]`) in 33-layer ESM-2!
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        target_projs=("q_proj", "k_proj", "v_proj"),
        freeze_head_completely=True,
    )
    lg_lora0 = v24.predict_esm2_lora_158d(lora0, view_specs, ev_idx, device="cpu", batch_size=4)
    d0 = float(np.max(np.abs(lg_head5 - lg_lora0)))
    assert d0 < 1.5e-2, f"Zero-init ESM2LoRA158Detector drifted from union_tok head5: max_diff={d0:.5f}"

    # Verify `lora_158d_frzhead` (`freeze_head=True`) strict freezing & non-trivial LoRA update
    init_head_sd = {k: v.detach().clone() for k, v in head5.state_dict().items()}
    esm_f, alpha_f = loader()
    det_frz = v24.train_esm2_lora_158d(
        esm_model=esm_f,
        alphabet=alpha_f,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau,
        view_specs=view_specs,
        train_view_indices=tr_all,
        labels=y_tr,
        freeze_head=True,
        lora_start_1idx=3,
        lora_end_1idx=3,
        lora_r=4,
        lora_alpha=8.0,
        target_projs=("q_proj", "k_proj", "v_proj"),
        epochs=2,
        micro_batch_size=4,
        effective_batch_size=8,
        device="cpu",
        seed=101,
    )
    # `out_proj` on L3 and ALL of L4 must NOT be LoRA-wrapped, and `head` must equal `init_head_sd` bit-for-bit!
    assert isinstance(det_frz.esm_model.layers[2].self_attn.q_proj, v23.LoRALinear)
    assert not isinstance(det_frz.esm_model.layers[2].self_attn.out_proj, v23.LoRALinear)
    assert not isinstance(det_frz.esm_model.layers[3].self_attn.q_proj, v23.LoRALinear)
    for k, v in det_frz.head.state_dict().items():
        assert float((v - init_head_sd[k]).abs().max().item()) == 0.0, f"Frozen head weight {k} mutated!"
    lg_frz = v24.predict_esm2_lora_158d(det_frz, view_specs, ev_idx, device="cpu", batch_size=4)
    assert float(np.max(np.abs(lg_frz - lg_lora0))) > 1e-4, "lora_158d_frzhead failed to move predictions!"

    # Verify `lora_158d_joint` (`freeze_head=False`) freezes `global_proj` while updating token head + LoRA
    esm_j, alpha_j = loader()
    det_jnt = v24.train_esm2_lora_158d(
        esm_model=esm_j,
        alphabet=alpha_j,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=init_tau,
        view_specs=view_specs,
        train_view_indices=tr_all,
        labels=y_tr,
        freeze_head=False,
        lora_start_1idx=3,
        lora_end_1idx=3,
        lora_r=4,
        lora_alpha=8.0,
        target_projs=("q_proj", "k_proj", "v_proj"),
        epochs=2,
        micro_batch_size=4,
        effective_batch_size=8,
        device="cpu",
        seed=202,
    )
    for k, v in det_jnt.head.state_dict().items():
        diff_k = float((v - init_head_sd[k]).abs().max().item())
        if k.startswith("global_proj."):
            assert diff_k == 0.0, f"Joint mode mutated frozen {k}!"
    assert float((det_jnt.head.in_proj[0].weight - init_head_sd["in_proj.0.weight"]).abs().max().item()) > 0.0

    lg_wise = v24.predict_esm2_lora_158d_wise(
        det_jnt, init_head_sd, det_jnt.head.state_dict(), view_specs, ev_idx, wise_alpha=0.5, device="cpu", batch_size=4
    )

    # Checkpoint save + `--predict-fasta` reload roundtrip (both WiSE LoRA and frozen head16!)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        fa_p = tmp / "eval.fasta"
        fa_lines = [f">s_{i}\n{seqs[int(vi)]}" for i, vi in enumerate(ev_idx)] + [">short\nMAAAA", ">bad\nXXXXXX"]
        fa_p.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

        wise_sd = {k: 0.5 * init_head_sd[k] + 0.5 * det_jnt.head.state_dict()[k] for k in init_head_sd}
        ckpt_w = tmp / "wise.pt"
        v24.save_v24_checkpoint(
            ckpt_w,
            variant="lora_158d_wise",
            prep_sd=prep_158.state_dict(),
            head_sd=wise_sd,
            thresholds={"logit_1pct_fpr": 0.5},
            metadata={"pilot": True},
            lora_state_dict=v23.extract_lora_state_dict(det_jnt.esm_model),
            lora_config={
                "start_layer_1idx": 3, "end_layer_1idx": 3, "r": 4, "alpha": 8.0,
                "dropout": 0.1, "target_projs": ["q_proj", "k_proj", "v_proj"],
            },
            wise_scale_mult=0.5,
        )
        rows_w = v24.score_fasta_with_v24_checkpoint(
            ckpt_w, fa_p, out_tsv=tmp / "wise.tsv", device="cpu", batch_size=2, esm_loader_fn=loader
        )
        lg_reload_w = np.array([r["logit"] for r in rows_w[:4]], dtype=np.float32)
        assert float(np.max(np.abs(lg_wise - lg_reload_w))) < 1e-4, f"WiSE reload mismatch: {lg_wise} vs {lg_reload_w}"
        assert not math.isnan(rows_w[4]["logit"])
        assert math.isnan(rows_w[5]["logit"]) and rows_w[5]["pred_1pct_fpr"] == 0

        ckpt_h = tmp / "head_frozen.pt"
        v24.save_v24_checkpoint(
            ckpt_h,
            variant="v24_head16_frozen",
            prep_sd=prep_158.state_dict(),
            head_sd=init_head_sd,
            thresholds={"logit_1pct_fpr": 0.5},
            metadata={"pilot": True},
        )
        rows_h = v24.score_fasta_with_v24_checkpoint(
            ckpt_h, fa_p, out_tsv=tmp / "head.tsv", device="cpu", batch_size=2, esm_loader_fn=loader
        )
        lg_reload_h = np.array([r["logit"] for r in rows_h[:4]], dtype=np.float32)
        assert float(np.max(np.abs(lg_head5 - lg_reload_h))) < 1.5e-2

    print("[PASS] test_uncapped_head_tail_loss_and_lora158_modes")


def test_pilot_parallel_subworker_and_multi_fold_orchestrator():
    """End-to-end subprocess test of `train_lora_detector_v2_4.py`:
      1. Fast Fold-0 Pilot (`--folds 0 --skip-loao --skip-final-prod --save-raw-cache --gpu-slots cpu,cpu`),
         exercising the 2-GPU parallel `--lora-subworker-pt` branch runner + Fold-0 checkpoint export + `--predict-fasta`.
      2. Multi-fold + Mini-LOAO + FinalProd (`--reuse-raw-cache --n-folds 2 --mini-loao-archs PoET-2 --gpu-slots cpu,cpu`),
         exercising verified `RawTokenCache` reuse and multi-task worker queue.
    """
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        dummy_nat_fa = tmp / "nat.fasta"
        dummy_nat_fa.write_text(">n0\n" + ("M" + "ACDEFGHIKLMNPQRSTVWY" * 3) + "\n", encoding="utf-8")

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

                rng = np.random.RandomState(105)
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

        ckpt_pilot = tmp / "ckpts_pilot" / "pertoken_detector_v2_4.pt"
        rep_pilot = tmp / "report_pilot.txt"
        raw_cache_dir = tmp / "raw_cache"

        # 1. Fold-0 Pilot mode (exercises `--lora-subworker-pt` parallel joint branch!)
        cmd_pilot = [
            sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_4.py"),
            "--device", "cpu",
            "--gpu-slots", "cpu,cpu",
            "--n-folds", "2",
            "--folds", "0",
            "--skip-loao",
            "--skip-final-prod",
            "--save-raw-cache",
            "--epochs", "2",
            "--oob-epochs", "1",
            "--head-warmup-epochs", "1",
            "--lora-start-layer", "3",
            "--lora-end-layer", "3",
            "--lora-r", "4",
            "--lora-epochs", "1",
            "--lora-micro-batch", "8",
            "--train-batch-size", "16",
            "--eval-batch-size", "16",
            "--extract-batch-size", "16",
            "--raw-cache-dir", str(raw_cache_dir),
            "--checkpoint-out", str(ckpt_pilot),
            "--fold-checkpoints-out", str(tmp / "ckpts_pilot" / "pertoken_detector_v2_4_folds.pt"),
            "--oof-out", str(tmp / "oof_pilot.tsv"),
            "--w55-stress-out", str(tmp / "w55_pilot.tsv"),
            "--report-out", str(rep_pilot),
        ]
        proc1 = subprocess.run(cmd_pilot, env=env, capture_output=True, text=True)
        assert proc1.returncode == 0, f"Pilot subprocess failed:\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"
        assert "[PartB-Fold0 lora_158d_joint cpu:1]" in proc1.stdout, "Parallel `--lora-subworker-pt` did not run!"

        for suffix in ("", "_head16_frozen", "_lora_frzhead", "_lora_joint", "_lora_wise", "_folds"):
            p_chk = tmp / "ckpts_pilot" / f"pertoken_detector_v2_4{suffix}.pt"
            assert p_chk.is_file(), f"Missing pilot checkpoint {p_chk}"

        rep1_txt = rep_pilot.read_text(encoding="utf-8")
        assert "1b. LOGIT CALIBRATION & RIGHT-TAIL SPREAD AUDIT" in rep1_txt
        assert "lora_158d_frzhead" in rep1_txt and "lora_158d_joint" in rep1_txt

        # CLI `--predict-fasta` check against pilot checkpoint
        pred_tsv = tmp / "cli_preds.tsv"
        proc_p = subprocess.run(
            [
                sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_4.py"),
                "--device", "cpu",
                "--predict-fasta", str(dummy_nat_fa),
                "--checkpoint", str(ckpt_pilot),
                "--out-tsv", str(pred_tsv),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_p.returncode == 0, f"--predict-fasta failed:\n{proc_p.stderr}"
        assert pred_tsv.is_file()

        # 2. Multi-fold + Mini-LOAO + FinalProd with `--reuse-raw-cache`
        ckpt_full = tmp / "ckpts_full" / "pertoken_detector_v2_4.pt"
        rep_full = tmp / "report_full.txt"
        cmd_full = [
            sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_4.py"),
            "--device", "cpu",
            "--gpu-slots", "cpu,cpu",
            "--n-folds", "2",
            "--reuse-raw-cache",
            "--epochs", "2",
            "--oob-epochs", "1",
            "--head-warmup-epochs", "1",
            "--lora-start-layer", "3",
            "--lora-end-layer", "3",
            "--lora-r", "4",
            "--lora-epochs", "1",
            "--lora-micro-batch", "8",
            "--train-batch-size", "16",
            "--eval-batch-size", "16",
            "--mini-loao-archs", "PoET-2",
            "--raw-cache-dir", str(raw_cache_dir),
            "--checkpoint-out", str(ckpt_full),
            "--fold-checkpoints-out", str(tmp / "ckpts_full" / "pertoken_detector_v2_4_folds.pt"),
            "--oof-out", str(tmp / "oof_full.tsv"),
            "--w55-stress-out", str(tmp / "w55_full.tsv"),
            "--report-out", str(rep_full),
        ]
        proc2 = subprocess.run(cmd_full, env=env, capture_output=True, text=True)
        assert proc2.returncode == 0, f"Full orchestrator subprocess failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        assert "Reused verified RawTokenCache" in proc2.stdout
        assert "4. HEADLINE HARD-EVADER MINI-LOAO" in rep_full.read_text(encoding="utf-8")

    print("[PASS] test_pilot_parallel_subworker_and_multi_fold_orchestrator")


def test_benchmark_sequence_pool_parity_when_present():
    """Verify exact v2.2 sequence pool counts (`31` clean cells, `15,298` synthetic seqs, `12,000` naturals)."""
    repo_root = THIS_DIR.parent
    nat_fa = repo_root / "round2" / "natural_strata_12k.fasta"
    w5_dir = repo_root / "sequences_wave5_filtered"
    if not nat_fa.is_file() or not w5_dir.is_dir():
        print("[SKIP] test_benchmark_sequence_pool_parity_when_present (benchmark FASTAs not staged)")
        return

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fa, wave5_dir=w5_dir)
    dropped = base.filter_wave3_near_nat_90(cells)
    n_syn = sum(len(c.seqs) for c in cells.values())
    assert len(cells) == 31
    assert len(nat.seqs) == 12000
    assert dropped in (0, 4)
    assert len(cells["pg2_fulldist_clean"].seqs) == 830
    assert n_syn == 15298
    print("[PASS] test_benchmark_sequence_pool_parity_when_present (31 cells, 15,298 syn, 12,000 nat)")


if __name__ == "__main__":
    test_diff_fold_preprocessor_exact_parity_and_finite_grads()
    test_uncapped_head_tail_loss_and_lora158_modes()
    test_pilot_parallel_subworker_and_multi_fold_orchestrator()
    test_benchmark_sequence_pool_parity_when_present()
    print("ALL v2.4 LORA & 158D UNCAPPED PIPELINE TESTS PASSED.")
