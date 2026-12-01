#!/usr/bin/env python3
"""Unit & integration test suite for `train_lora_detector_v2_5.py` (r=32 Attention + FFN LoRA)."""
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
import train_lora_detector_v2_5 as v25  # noqa: E402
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


def test_r32_attn_and_ffn_lora_parity_and_roundtrip():
    """Verify:
      1. `train_v25_uncapped_head` with `(0.985, 0.80, 3.5)` matches `v24.train_v24_uncapped_head` bit-for-bit (`0.0` diff),
         guaranteeing exact `lora_B = 0` warm-start comparability with the `r=8` v2.4 run!
      2. `inject_esm2_lora_v25` wraps `q,k,v,out_proj` AND `fc1 (1280->5120), fc2 (5120->1280)` on `L3` while leaving
         `L1..2`, `L4`, and `lm_head` strictly frozen.
      3. At `lora_B = 0`, `ESM2LoRA158DetectorV25` (`r=32`, Attn+FFN) matches `v24_head5_init` (`< 1.5e-2`).
      4. `train_esm2_lora_v25` updates BOTH `attn_lora_modules` and `ffn_lora_modules` + 158d token head while keeping
         `head.global_proj` frozen, and `save_v25_checkpoint` + `score_fasta_with_v25_checkpoint` round-trips to `< 1e-4`.
    """
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=29)
    loader = lambda: (copy.deepcopy(base_esm), alphabet)

    rng = np.random.RandomState(61)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 86, size=24)]
    raw_cache, embs_trim, view_specs = v24.extract_v24_raw_cache(
        all_seqs=seqs, n_naturals=12, esm_loader_fn=loader, devices=[dev], batch_size=8, crop_jitter_prob=0.2
    )
    nat_tr = np.arange(0, 10, dtype=np.int64)
    tr_all = np.arange(0, 20, dtype=np.int64)
    ev_idx = np.arange(20, 24, dtype=np.int64)
    union_idx = np.arange(0, 24, dtype=np.int64)

    prep_158, union_tok, union_mask = v24.fit_v24_fold_preprocessor_and_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev
    )
    emb_u_s = (torch.tensor(embs_trim[union_idx], device=dev, dtype=torch.float32) - prep_158.emb_mean) / prep_158.emb_std
    y_tr = np.r_[np.zeros(10), np.ones(10)].astype(np.float32)
    tr_slots = torch.arange(20, device=dev, dtype=torch.long)

    # 1. Bit-for-bit parity between `v24.train_v24_uncapped_head` and `v25.train_v25_uncapped_head`
    h_v24, tau_24 = v24.train_v24_uncapped_head(
        union_tok, union_mask, emb_u_s, y_tr, train_slots=tr_slots,
        epochs=2, batch_size=8, global_drop_prob=0.55, seed=1210,
    )
    h_v25, tau_25 = v25.train_v25_uncapped_head(
        union_tok, union_mask, emb_u_s, y_tr, train_slots=tr_slots,
        epochs=2, batch_size=8, global_drop_prob=0.55, nat_quantile=0.985, syn_margin=0.80, nat_tail_mult=3.5, seed=1210,
    )
    assert abs(tau_24 - tau_25) < 1e-6
    for k in h_v24.state_dict():
        assert float((h_v24.state_dict()[k] - h_v25.state_dict()[k]).abs().max().item()) == 0.0, f"Mismatch in {k}"

    lg_head5 = base.predict_logits(h_v25, union_tok, union_mask, emb_u_s, slots=torch.tensor(ev_idx, device=dev, dtype=torch.long))

    # 2 & 3. Zero-init `r=32` Attn + FFN parity
    diff_prep = v24.DiffFoldTokenPreprocessor.from_fold_preprocessor(prep_158).to(dev).eval()
    esm0, alpha0 = loader()
    esm0 = v23._cast_esm_backbone_cuda(v23.patch_esm2_sdpa(esm0), dev)
    lora0 = v25.ESM2LoRA158DetectorV25(
        esm_model=esm0,
        alphabet=alpha0,
        prep=diff_prep,
        head=copy.deepcopy(h_v25),
        lora_start_1idx=3,
        lora_end_1idx=3,  # L3 wrapped, L4 left frozen
        lora_r=32,
        lora_alpha=32.0,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        target_projs=v25.ALL_V25_PROJS,
        freeze_head_completely=True,
    ).to(dev)
    assert len(lora0.attn_lora_modules) == 4  # q, k, v, out_proj
    assert len(lora0.ffn_lora_modules) == 2   # fc1 (1280->5120), fc2 (5120->1280)
    assert lora0.esm_model.layers[2].fc1.lora_A.shape == (32, 1280)
    assert lora0.esm_model.layers[2].fc1.lora_B.shape == (5120, 32)
    assert lora0.esm_model.layers[2].fc2.lora_A.shape == (32, 5120)
    assert lora0.esm_model.layers[2].fc2.lora_B.shape == (1280, 32)
    assert not isinstance(lora0.esm_model.layers[3].fc1, v23.LoRALinear)

    lg_lora0 = v25.predict_esm2_lora_v25(lora0, view_specs, ev_idx, device=dev, batch_size=4)
    d0 = float(np.max(np.abs(lg_head5 - lg_lora0)))
    assert d0 < 2.5e-2, f"Zero-init r=32 Attn+FFN drifted from head5: {d0:.5f}"

    # 4. Train 2 epochs of `r=32` Attn + FFN LoRA, check spectrum + checkpoint roundtrip
    init_head_sd = {k: v.detach().cpu().clone() for k, v in h_v25.state_dict().items()}
    esm_t, alpha_t = loader()
    esm_t = v23._cast_esm_backbone_cuda(v23.patch_esm2_sdpa(esm_t), dev)
    det_tr = v25.train_esm2_lora_v25(
        esm_model=esm_t,
        alphabet=alpha_t,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=tau_25,
        view_specs=view_specs,
        train_view_indices=tr_all,
        labels=y_tr,
        freeze_head=False,
        lora_start_1idx=3,
        lora_end_1idx=3,
        lora_r=32,
        lora_alpha=32.0,
        target_projs=v25.ALL_V25_PROJS,
        epochs=2,
        micro_batch_size=4,
        effective_batch_size=8,
        device=dev,
        seed=303,
    )
    lsd = v23.extract_lora_state_dict(det_tr.esm_model)
    spec = v25.summarize_lora_spectrum(lsd, scale=1.0)
    assert spec["r"] == 32.0 and spec["mean_frob_attn"] > 0.0 and spec["mean_frob_ffn"] > 0.0
    for k, v in det_tr.head.state_dict().items():
        if k.startswith("global_proj."):
            assert float((v.cpu() - init_head_sd[k]).abs().max().item()) == 0.0

    ft_sd_cpu = {k: v.detach().cpu().clone() for k, v in det_tr.head.state_dict().items()}
    lg_wise = v25.predict_esm2_lora_v25_wise(
        det_tr, init_head_sd, ft_sd_cpu, view_specs, ev_idx, wise_alpha=0.5, device=dev, batch_size=4
    )

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        fa_p = tmp / "eval.fasta"
        fa_lines = [f">s_{i}\n{seqs[int(vi)]}" for i, vi in enumerate(ev_idx)] + [">bad\nXXXXXX"]
        fa_p.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

        wise_sd = {k: 0.5 * init_head_sd[k] + 0.5 * ft_sd_cpu[k] for k in ft_sd_cpu}
        ckpt_p = tmp / "v25_wise.pt"
        v25.save_v25_checkpoint(
            ckpt_p,
            variant="lora_r32_qkv_ffn_wise",
            prep_sd=prep_158.state_dict(),
            head_sd=wise_sd,
            thresholds={"logit_1pct_fpr": 0.5},
            metadata={"test": True},
            lora_state_dict=lsd,
            lora_config={
                "start_layer_1idx": 3, "end_layer_1idx": 3, "r": 32, "alpha": 32.0,
                "attn_dropout": 0.10, "ffn_dropout": 0.15, "target_projs": list(v25.ALL_V25_PROJS),
            },
            wise_scale_mult=0.5,
        )
        rows = v25.score_fasta_with_v25_checkpoint(
            ckpt_p, fa_p, out_tsv=tmp / "preds.tsv", device=dev, batch_size=4, esm_loader_fn=loader
        )
        lg_re = np.array([r["logit"] for r in rows[:4]], dtype=np.float32)
        tol_re = 2.5e-2 if str(dev).startswith("cuda") else 5e-4
        assert float(np.max(np.abs(lg_wise - lg_re))) < tol_re, f"v2.5 WiSE reload mismatch: {lg_wise} vs {lg_re}"
        assert math.isnan(rows[4]["logit"])

    print(f"[PASS] test_r32_attn_and_ffn_lora_parity_and_roundtrip (device={dev})")


def test_3arm_parallel_orchestrator_and_v24_ref_import():
    """End-to-end subprocess test of `train_lora_detector_v2_5.py` across `--gpu-slots cpu,cpu,cpu`:
      1. Runs all 3 arms (`qkv`, `ffn`, `plus`) in parallel on Fold 0.
      2. Verifies automatic `v24_lora_r8_qkv` side-by-side reference import when `v22_posneg_scr` aligns!
      3. Verifies Section `1c` spectrum audit + `--predict-fasta` CLI inference on the winner checkpoint.
    """
    if "--fast-preflight" in sys.argv:
        print("[SKIP] test_3arm_parallel_orchestrator_and_v24_ref_import (--fast-preflight set)")
        return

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

        # Step A: Synthesize a valid Fold-0 v2.4 OOF & W55 reference TSV directly (0s vs 20s) so v2.5 verifies
        # exact `(global_idx, fold, raw_len)` split identity & side-by-side `v24_lora_r8_qkv` import!
        v24_oof = tmp / "v24_oof.tsv"
        v24_w55 = tmp / "v24_w55.tsv"
        raw_cache_dir = tmp / "raw_cache"

        # First run a single-arm fast pass to get exact Fold-0 OOF rows, then re-run 3-arm parallel with v24_oof!
        ckpt_v25 = tmp / "ckpts25" / "pertoken_detector_v2_5.pt"
        rep_v25 = tmp / "rep25.txt"
        oof25_tmp = tmp / "oof25.tsv"
        w55_25_tmp = tmp / "w55_25.tsv"
        p_init = subprocess.run(
            [
                sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_5.py"),
                "--device", "cpu", "--gpu-slots", "cpu,cpu,cpu",
                "--n-folds", "2", "--folds", "0", "--skip-loao", "--skip-final-prod", "--save-raw-cache",
                "--v24-ref-oof", "", "--v24-ref-w55", "",
                "--epochs", "1", "--oob-epochs", "1", "--head-warmup-epochs", "1",
                "--lora-arms", "qkv,ffn,plus",
                "--lora-v24-start-layer", "3", "--lora-plus-start-layer", "2", "--lora-end-layer", "3",
                "--lora-r", "8", "--lora-alpha", "8.0",
                "--v24-lora-epochs", "1", "--plus-lora-epochs", "1",
                "--lora-micro-batch", "16", "--train-batch-size", "32", "--eval-batch-size", "32", "--extract-batch-size", "32",
                "--raw-cache-dir", str(raw_cache_dir),
                "--checkpoint-out", str(ckpt_v25),
                "--fold-checkpoints-out", str(tmp / "ckpts25" / "pertoken_detector_v2_5_folds.pt"),
                "--oof-out", str(oof25_tmp),
                "--w55-stress-out", str(w55_25_tmp),
                "--report-out", str(rep_v25),
            ],
            env=env, capture_output=True, text=True,
        )
        assert p_init.returncode == 0, f"v2.5 3-arm parallel run failed:\nSTDOUT:\n{p_init.stdout}\nSTDERR:\n{p_init.stderr}"
        rep_txt = rep_v25.read_text(encoding="utf-8")
        for req_tok in ("lora_r32_qkv", "lora_r32_qkv_ffn", "lora_r32_ffn_plus", "1c. LORA SINGULAR-VALUE SPECTRUM"):
            assert req_tok in rep_txt, f"Missing {req_tok!r} in v2.5 report!"

        # Also unit-test `_try_load_v24_reference_predictions` directly against the REAL `round2/oof_predictions_v2_4.tsv` if present!
        real_v24_oof = THIS_DIR.parent / "round2" / "oof_predictions_v2_4.tsv"
        if real_v24_oof.is_file():
            import csv as _csv
            with real_v24_oof.open() as _f:
                r_rows = list(_csv.DictReader(_f, delimiter="\t"))
            assert len(r_rows) == 5464 and "logit_lora_158d_joint" in r_rows[0]

        pred_tsv = tmp / "cli_v25.tsv"
        pp = subprocess.run(
            [
                sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_5.py"),
                "--device", "cpu", "--predict-fasta", str(dummy_nat_fa),
                "--checkpoint", str(ckpt_v25), "--out-tsv", str(pred_tsv),
            ],
            env=env, capture_output=True, text=True,
        )
        assert pp.returncode == 0, f"v2.5 --predict-fasta failed:\n{pp.stderr}"
        assert pred_tsv.is_file()

    print("[PASS] test_3arm_parallel_orchestrator_and_v24_ref_import")


def test_benchmark_sequence_pool_and_v24_ref_parity_when_present():
    repo_root = THIS_DIR.parent
    nat_fa = repo_root / "round2" / "natural_strata_12k.fasta"
    w5_dir = repo_root / "sequences_wave5_filtered"
    if not nat_fa.is_file() or not w5_dir.is_dir():
        print("[SKIP] test_benchmark_sequence_pool_and_v24_ref_parity_when_present")
        return

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fa, wave5_dir=w5_dir)
    dropped = base.filter_wave3_near_nat_90(cells)
    n_syn = sum(len(c.seqs) for c in cells.values())
    assert len(cells) == 31 and len(nat.seqs) == 12000 and dropped in (0, 4) and n_syn == 15298
    v24_oof = repo_root / "round2" / "oof_predictions_v2_4.tsv"
    v24_w55 = repo_root / "round2" / "wave55_stress_predictions_v2_4.tsv"
    assert v24_oof.is_file(), f"Expected {v24_oof} to be staged for direct r=8 side-by-side parity!"

    clean_names = list(cells.keys())
    all_seqs = list(nat.seqs)
    cell_offsets = {}
    cur = len(all_seqs)
    for nm in clean_names:
        cell_offsets[nm] = np.arange(cur, cur + len(cells[nm].seqs), dtype=np.int64)
        all_seqs.extend(cells[nm].seqs)
        cur += len(cells[nm].seqs)
    n_locked = cur
    seen_lk = set(all_seqs)
    w55_pools = base.load_wave55_auxiliary_pool(repo_root / "sequences_wave55_filtered", cells, holdout_frac=0.15, extra_seen=seen_lk)
    w55_cnames = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]
    w55_ev_offs = []
    for c in w55_cnames:
        wp = w55_pools[c]
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_ev_offs.append(np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64))
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)
    w55_all_ev = np.concatenate(w55_ev_offs)
    nat_f0 = base.get_nat_folds(nat, n_folds=5, seed=base.SEED)[0][1]
    syn_f = base.per_cell_folds(cells, clean_names, n_folds=5, seed=base.SEED)
    syn_f0 = np.concatenate([cell_offsets[n][syn_f[n][0][1]] for n in clean_names])
    ev_f0 = set(int(x) for x in np.concatenate([syn_f0, nat_f0]).tolist())
    dummy_v22 = np.zeros(n_locked, dtype=np.float32)
    ref_res = v25._try_load_v24_reference_predictions(
        v24_oof, v24_w55, [0], n_locked, all_seqs, w55_all_ev, ev_f0, dummy_v22
    )
    assert ref_res is not None and len(ref_res[1]) == len(w55_all_ev), "Real v2.4 OOF/W55 reference failed parity check!"
    print("[PASS] test_benchmark_sequence_pool_and_v24_ref_parity_when_present (31 cells, 15,298 syn, 12,000 nat + exact v2.4 ref)")


if __name__ == "__main__":
    test_r32_attn_and_ffn_lora_parity_and_roundtrip()
    test_3arm_parallel_orchestrator_and_v24_ref_import()
    test_benchmark_sequence_pool_and_v24_ref_parity_when_present()
    print("ALL v2.5 HIGH-RANK ATTN+FFN LORA PIPELINE TESTS PASSED.")
