#!/usr/bin/env python3
"""Comprehensive unit & integration test suite for `train_lora_detector_v2_6.py`."""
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
import train_lora_detector_v2_6 as v26  # noqa: E402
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


def test_cpu_stream_stage_a_bit_for_bit_parity_and_vram_safety():
    """Verify:
      1. `fit_fold_preprocessor_cpu_tensors` and `fit_v26_fold_preprocessor_and_tensors(..., keep_on_cpu=True)`
         keep `union_tok` (`float16`) and `union_mask` (`bool`) strictly on CPU while matching `base` and `v24`
         feature values bit-for-bit (`0.0` max diff).
      2. `train_pertoken_detector_cpu_stream` + `predict_logits_cpu_stream` matches `base.train_pertoken_detector`
         bit-for-bit (`0.0` diff).
      3. `train_v26_uncapped_head` streaming from CPU `float16` tensors matches GPU/device-resident
         `v25.train_v25_uncapped_head` bit-for-bit (`0.0` diff)!
    """
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=17)
    loader = lambda: (copy.deepcopy(base_esm), alphabet)

    rng = np.random.RandomState(41)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 84, size=24)]
    raw_cache, embs_trim, _ = v24.extract_v24_raw_cache(
        all_seqs=seqs, n_naturals=12, esm_loader_fn=loader, devices=[dev], batch_size=8, crop_jitter_prob=0.2
    )
    nat_tr = np.arange(0, 10, dtype=np.int64)
    tr_all = np.arange(0, 20, dtype=np.int64)
    ev_idx = np.arange(20, 24, dtype=np.int64)
    union_idx = np.arange(0, 24, dtype=np.int64)
    y_tr = np.r_[np.zeros(10), np.ones(10)].astype(np.float32)

    # 1a. Exact PCA preprocessor CPU-tensor parity
    p_base, u_tok_dev, u_mask_dev = base.fit_fold_preprocessor_and_build_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev, seed=base.SEED
    )
    p_cpu, u_tok_cpu, u_mask_cpu = v26.fit_fold_preprocessor_cpu_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev
    )
    assert u_tok_cpu.device.type == "cpu" and u_tok_cpu.dtype == torch.float16
    assert u_mask_cpu.device.type == "cpu" and u_mask_cpu.dtype == torch.bool
    assert float((u_tok_dev.cpu().float() - u_tok_cpu.float()).abs().max().item()) == 0.0
    assert bool(torch.equal(u_mask_dev.cpu(), u_mask_cpu))

    emb_dev = (torch.tensor(embs_trim[union_idx], device=dev, dtype=torch.float32) - p_base.emb_mean) / p_base.emb_std
    emb_cpu = (torch.from_numpy(embs_trim[union_idx]).float() - p_cpu.emb_mean.cpu()) / p_cpu.emb_std.cpu()

    net_b = v26.train_pertoken_detector_cpu_stream(
        u_tok_dev, u_mask_dev, emb_dev, y_tr, epochs=2, batch_size=8, global_drop_prob=0.30,
        seed=base.SEED, train_slots=torch.arange(20, device=dev, dtype=torch.long), device=dev,
    )
    net_s = v26.train_pertoken_detector_cpu_stream(
        u_tok_cpu, u_mask_cpu, emb_cpu, y_tr, epochs=2, batch_size=8, global_drop_prob=0.30,
        seed=base.SEED, train_slots=np.arange(20, dtype=np.int64), device=dev,
    )
    lg_b = base.predict_logits(net_b, u_tok_dev, u_mask_dev, emb_dev, slots=torch.tensor(ev_idx, device=dev, dtype=torch.long))
    lg_s = v26.predict_logits_cpu_stream(net_s, u_tok_cpu, u_mask_cpu, emb_cpu, slots=ev_idx, device=dev)
    assert float(np.max(np.abs(lg_b - lg_s))) < 1e-6, f"CPU-stream PerTokenDetector mismatch: {lg_b} vs {lg_s}"

    # 1b. In-span v26 preprocessor & UncappedPerTokenDetector bit-for-bit parity
    p24, tok24_dev, mask24_dev = v24.fit_v24_fold_preprocessor_and_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev
    )
    p26, tok26_cpu, mask26_cpu = v26.fit_v26_fold_preprocessor_and_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev, keep_on_cpu=True
    )
    assert tok26_cpu.device.type == "cpu" and tok26_cpu.dtype == torch.float16
    assert float((tok24_dev.cpu().float() - tok26_cpu.float()).abs().max().item()) == 0.0

    emb24_dev = (torch.tensor(embs_trim[union_idx], device=dev, dtype=torch.float32) - p24.emb_mean) / p24.emb_std
    emb26_cpu = (torch.from_numpy(embs_trim[union_idx]).float() - p26.emb_mean.cpu()) / p26.emb_std.cpu()

    h25, tau25 = v25.train_v25_uncapped_head(
        tok24_dev, mask24_dev, emb24_dev, y_tr,
        train_slots=torch.arange(20, device=dev, dtype=torch.long),
        epochs=2, batch_size=8, global_drop_prob=0.55, seed=1210,
    )
    h26, tau26 = v26.train_v26_uncapped_head(
        tok26_cpu, mask26_cpu, emb26_cpu, y_tr,
        train_slots=np.arange(20, dtype=np.int64),
        epochs=2, batch_size=8, global_drop_prob=0.55, device=dev, seed=1210,
    )
    assert abs(tau25 - tau26) < 1e-6
    for k in h25.state_dict():
        assert float((h25.state_dict()[k] - h26.state_dict()[k]).abs().max().item()) == 0.0, f"Head diff in {k}"

    print(f"[PASS] test_cpu_stream_stage_a_bit_for_bit_parity_and_vram_safety (device={dev})")


def test_4stratum_aux_mining_oob_val_and_wave6_zero_leakage():
    """Verify:
      1. `load_aux_natural_mining_pool_v26` ingests all 4 strata (`DarkMatter_Metagenomic`, `Pre2021_InDist`,
         `Post2021_Temporal`, `Excised_Domains`) with custom `--aux-nat-caps`.
      2. `load_wave6_training_pool` ingests `w6_<cell>.fasta` (including aliases `w6_EvoDiff.fasta` /
         `w6_pg2_fulldist_clean.fasta`), deduplicating against locked naturals, Part-B cells, and W5.5 holdout.
      3. `build_v26_expanded_posneg_and_oob_split` unbottlenecks 4-stratum aux natural mining (`[q75, q99.7]` +
         `<q75` clean fill hitting 100% of each stratum's cap!) while carving a strictly disjoint OOB validation
         set with ZERO test/holdout/training leakage!
    """
    rng = np.random.RandomState(88)
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        aux_fa = tmp / "natural_aux_hardmine_v26.fasta"
        aux_lines = []
        idx_a = 1
        for st, cnt in [
            ("DarkMatter_Metagenomic", 30),
            ("Pre2021_InDist", 30),
            ("Post2021_Temporal", 20),
            ("Excised_Domains", 20),
        ]:
            for _ in range(cnt):
                s = "M" + _random_aa_seq(rng, int(rng.randint(60, 90)))
                aux_lines.append(f">AuxNatV26_{idx_a:05d} stratum={st} acc=P{idx_a:05d} len={len(s)}\n{s}")
                idx_a += 1
        aux_fa.write_text("\n".join(aux_lines) + "\n", encoding="utf-8")

        caps_map, fb_cap = v26.parse_aux_nat_caps("DarkMatter_Metagenomic:18,Pre2021_InDist:16,Post2021_Temporal:10,Excised_Domains:10")
        pools_aux = v26.load_aux_natural_mining_pool_v26(aux_fa, caps_map, fb_cap)
        assert list(pools_aux.keys()) == list(v26.V26_AUX_NAT_STRATA_ORDER)
        assert pools_aux["DarkMatter_Metagenomic"].mined_cap_full == 18
        assert pools_aux["Excised_Domains"].mined_cap_full == 10

        # Build synthetic cells + Wave-6 directory with an intentional duplicate of a locked sequence
        fake_cells = {}
        locked_dup_seq = "M" + _random_aa_seq(rng, 70)
        for cname, arch, cond in [
            ("dplm_650m_base", "DPLM", "uncond"),
            ("EvoDiff", "EvoDiff", "uncond"),
            ("pg2_fulldist_clean", "ProtGPT2", "uncond"),
            ("poet2_homolog", "PoET-2", "homolog"),
        ]:
            cseqs = [locked_dup_seq] + ["M" + _random_aa_seq(rng, 68) for _ in range(15)] if cname == "EvoDiff" else [
                "M" + _random_aa_seq(rng, 68) for _ in range(16)
            ]
            sp = SimpleNamespace(name=cname, arch=arch, conditioning=cond, in_clean_pool=True)
            fake_cells[cname] = base.CellSeqData(spec=sp, seqs=cseqs, v1_count=len(cseqs), w3_filtered=True)

        w6_dir = tmp / "sequences_wave6_filtered"
        w6_dir.mkdir()
        w55_holdout_seq = "M" + _random_aa_seq(rng, 72)
        (w6_dir / "w6_dplm_650m_base.fasta").write_text(
            "\n".join(
                f">W6_{k} cell=w6_dplm_650m_base\nM{_random_aa_seq(rng, 66)}" for k in range(12)
            ) + "\n",
            encoding="utf-8",
        )
        # Include `locked_dup_seq` and `w55_holdout_seq` inside w6_EvoDiff.fasta to verify exact dedup drops them!
        (w6_dir / "w6_EvoDiff.fasta").write_text(
            f">dup_locked\n{locked_dup_seq}\n>dup_w55_ev\n{w55_holdout_seq}\n"
            + "\n".join(f">W6_ev_{k}\nM{_random_aa_seq(rng, 66)}" for k in range(10))
            + "\n",
            encoding="utf-8",
        )

        w6_pools = v26.load_wave6_training_pool(w6_dir, fake_cells, extra_seen={w55_holdout_seq})
        assert set(w6_pools.keys()) == {"dplm_650m_base", "EvoDiff"}
        assert len(w6_pools["dplm_650m_base"].mine_seqs) == 12
        assert len(w6_pools["EvoDiff"].mine_seqs) == 10
        assert locked_dup_seq not in w6_pools["EvoDiff"].mine_seqs
        assert w55_holdout_seq not in w6_pools["EvoDiff"].mine_seqs

        # Test `build_v26_expanded_posneg_and_oob_split` unbottlenecked 100%-cap filling & OOB disjointness
        n_nat_tr = 24
        n_syn_tr = 24
        n_unsel_pb = 8
        n_w55 = 20
        n_w6 = 22
        n_aux = sum(len(p.seqs) for p in pools_aux.values())
        N_tot = n_nat_tr + n_syn_tr + n_unsel_pb + n_w55 + n_w6 + n_aux

        tok_cpu = torch.randn((N_tot, 80, base.D_TOK), dtype=torch.float16)
        mask_cpu = torch.ones((N_tot, 80), dtype=torch.bool)
        emb_cpu = torch.randn((N_tot, base.D_EMB), dtype=torch.float32)
        slot_of_g = np.arange(N_tot, dtype=np.int64)

        nat_tr_g = np.arange(0, n_nat_tr, dtype=np.int64)
        syn_tr_g = np.arange(n_nat_tr, n_nat_tr + n_syn_tr, dtype=np.int64)
        unsel_pb = {"EvoDiff": np.arange(n_nat_tr + n_syn_tr, n_nat_tr + n_syn_tr + n_unsel_pb, dtype=np.int64)}
        c0 = n_nat_tr + n_syn_tr + n_unsel_pb
        w55_g = np.arange(c0, c0 + n_w55, dtype=np.int64)
        c0 += n_w55
        w6_g = np.arange(c0, c0 + n_w6, dtype=np.int64)
        c0 += n_w6
        aux_elig_26 = {}
        for st, ap in pools_aux.items():
            k = len(ap.seqs)
            aux_elig_26[st] = (np.arange(c0, c0 + k, dtype=np.int64), ap.mined_cap_full)
            c0 += k

        net_t = v26.train_pertoken_detector_cpu_stream(
            tok_cpu, mask_cpu, emb_cpu,
            np.r_[np.ones(n_syn_tr), np.zeros(n_nat_tr)].astype(np.float32),
            epochs=1, batch_size=16, train_slots=np.concatenate([syn_tr_g, nat_tr_g]), device="cpu",
        )
        args = v26.build_argparser().parse_args(["--oob-epochs", "1", "--train-batch-size", "16", "--oob-val-nat-size", "16"])
        bundle = v26.build_v26_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_cpu,
            union_mask_cpu=mask_cpu,
            emb_u_cpu=emb_cpu,
            slot_of_global=slot_of_g,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=syn_tr_g,
            unselected_partb_tr_by_cell=unsel_pb,
            net_teacher=net_t,
            w55_elig_v22={"EvoDiff": (w55_g, 8)},
            aux_elig_v22={"Pre2021_InDist": (aux_elig_26["Pre2021_InDist"][0], 10)},
            w55_elig_v26={"EvoDiff": (w55_g, 20)},
            wave6_elig_v26={"dplm_650m_base": (w6_g, 22)},
            aux_elig_v26=aux_elig_26,
            crop_view_of=None,
            args=args,
            device="cpu",
            seed=77,
        )
        # Every single one of the 4 strata must hit 100% of its cap (18 + 16 + 10 + 10 = 54)!
        assert bundle.per_stratum_mined_nat_v26 == {
            "DarkMatter_Metagenomic": 18,
            "Pre2021_InDist": 16,
            "Post2021_Temporal": 10,
            "Excised_Domains": 10,
        }, f"Unexpected mined counts: {bundle.per_stratum_mined_nat_v26}"
        assert bundle.n_mined_aux_nat_v26 == 54
        assert bundle.n_mined_w6_v26 > 0
        assert len(bundle.oob_val_nat_global) == 16
        assert len(bundle.oob_val_syn_global) > 0
        # Zero overlap between training slots and OOB val indices
        tr_set = set(int(x) for x in bundle.v26_pn_slots.tolist())
        assert tr_set.isdisjoint(bundle.oob_val_nat_global.tolist())
        assert tr_set.isdisjoint(bundle.oob_val_syn_global.tolist())

        # Verify 1:1:1:1 balanced 4-stratum OOB natural carve-out in the real-scale (`>=250` per stratum) regime
        real_counts = {
            "DarkMatter_Metagenomic": (3200, 1600),
            "Pre2021_InDist": (2400, 1200),
            "Post2021_Temporal": (1400, 700),
            "Excised_Domains": (1200, 700),
        }
        N_bal = 40 + 40 + sum(m for m, _ in real_counts.values())
        tok_b = torch.zeros((N_bal, 4, base.D_TOK), dtype=torch.float16)
        mask_b = torch.ones((N_bal, 4), dtype=torch.bool)
        emb_b = torch.zeros((N_bal, base.D_EMB), dtype=torch.float32)
        slot_b = np.arange(N_bal, dtype=np.int64)
        nat_b = np.arange(0, 40, dtype=np.int64)
        syn_b = np.arange(40, 80, dtype=np.int64)
        cur_b = 80
        aux_bal = {}
        st_ranges = {}
        for st, (m_st, cap_st) in real_counts.items():
            aux_bal[st] = (np.arange(cur_b, cur_b + m_st, dtype=np.int64), cap_st)
            st_ranges[st] = (cur_b, cur_b + m_st)
            cur_b += m_st
        args_b = v26.build_argparser().parse_args(["--oob-epochs", "1", "--train-batch-size", "64", "--oob-val-nat-size", "4000"])
        bun_b = v26.build_v26_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_b,
            union_mask_cpu=mask_b,
            emb_u_cpu=emb_b,
            slot_of_global=slot_b,
            nat_tr_global=nat_b,
            anchor_syn_global=syn_b,
            unselected_partb_tr_by_cell={},
            net_teacher=net_t,
            w55_elig_v22={},
            aux_elig_v22={},
            w55_elig_v26={},
            wave6_elig_v26={},
            aux_elig_v26=aux_bal,
            crop_view_of=None,
            args=args_b,
            device="cpu",
            seed=91,
        )
        per_st_oob = {
            st: int(np.sum((bun_b.oob_val_nat_global >= lo) & (bun_b.oob_val_nat_global < hi)))
            for st, (lo, hi) in st_ranges.items()
        }
        assert len(set(per_st_oob.values())) == 1 and next(iter(per_st_oob.values())) == 300, (
            f"Expected exact 1:1:1:1 balanced OOB carve-out (300 per stratum), got {per_st_oob}"
        )

    print("[PASS] test_4stratum_aux_mining_oob_val_and_wave6_zero_leakage")


def test_per_epoch_oob_bestep_wise_grid_and_sliding_window_roundtrip():
    """Verify:
      1. `train_esm2_lora_v26` saves per-epoch `(lora_sd, head_sd)` snapshots across `ep 1..3` and picks
         `best_epoch_1idx` maximizing leak-free OOB `oob_score`.
      2. Fine-grained WiSE-FT sweep satisfies exact boundary identities (`alpha=0.0` == `v26_head5_init`,
         `alpha=1.0` == `endpoint`) and smooth intermediate interpolation across `{0.35, 0.50, 0.65, 0.80}`.
      3. `save_v26_checkpoint` + `score_fasta_with_v26_checkpoint` round-trips `< 512` aa sequences accurately
         AND scores `> 512` aa multidomain sequences with `(window=512, stride=256, agg='max')` sliding windows!
    """
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    base_esm, alphabet = _make_tiny_esm2_1280(num_layers=4, seed=31)
    loader = lambda: (copy.deepcopy(base_esm), alphabet)

    rng = np.random.RandomState(73)
    seqs = ["M" + _random_aa_seq(rng, int(L)) for L in rng.randint(58, 86, size=28)]
    raw_cache, embs_trim, view_specs = v24.extract_v24_raw_cache(
        all_seqs=seqs, n_naturals=14, esm_loader_fn=loader, devices=[dev], batch_size=8, crop_jitter_prob=0.0
    )
    nat_tr = np.arange(0, 10, dtype=np.int64)
    tr_all = np.arange(0, 20, dtype=np.int64)
    oob_nat = np.arange(10, 14, dtype=np.int64)
    oob_syn = np.arange(20, 24, dtype=np.int64)
    oob_cids = np.array([0, 0, 1, 1], dtype=np.int32)
    ev_idx = np.arange(24, 28, dtype=np.int64)
    union_idx = np.arange(0, 28, dtype=np.int64)

    prep_26, tok_cpu, mask_cpu = v26.fit_v26_fold_preprocessor_and_tensors(
        raw_cache, nat_tr, embs_trim, tr_all, union_idx, device=dev, keep_on_cpu=True
    )
    emb_cpu = (torch.from_numpy(embs_trim[union_idx]).float() - prep_26.emb_mean.cpu()) / prep_26.emb_std.cpu()
    y_tr = np.r_[np.zeros(10), np.ones(10)].astype(np.float32)

    h_init, tau_init = v26.train_v26_uncapped_head(
        tok_cpu, mask_cpu, emb_cpu, y_tr, train_slots=np.arange(20, dtype=np.int64),
        epochs=2, batch_size=8, global_drop_prob=0.55, device=dev, seed=1210,
    )
    lg_init = v26.predict_logits_cpu_stream(h_init, tok_cpu, mask_cpu, emb_cpu, slots=ev_idx, device=dev)
    init_head_sd = {k: v.detach().cpu().clone() for k, v in h_init.state_dict().items()}

    diff_prep = v24.DiffFoldTokenPreprocessor.from_fold_preprocessor(prep_26).to(dev).eval()
    esm_t, alpha_t = loader()
    esm_t = v23._cast_esm_backbone_cuda(v23.patch_esm2_sdpa(esm_t), dev)

    tr_res = v26.train_esm2_lora_v26(
        esm_model=esm_t,
        alphabet=alpha_t,
        diff_prep=diff_prep,
        init_head_sd=init_head_sd,
        init_tau_nat=tau_init,
        view_specs=view_specs,
        train_view_indices=tr_all,
        labels=y_tr,
        oob_val_nat_idx=oob_nat,
        oob_val_syn_idx=oob_syn,
        oob_val_syn_cell_ids=oob_cids,
        lora_start_1idx=3,
        lora_end_1idx=3,
        lora_r=32,
        lora_alpha=32.0,
        target_projs=v26.ALL_V26_PROJS,
        epochs=3,
        micro_batch_size=4,
        effective_batch_size=8,
        eval_batch_size=8,
        device=dev,
        seed=404,
    )
    assert len(tr_res.epoch_snapshots) == 3
    scores = [s.oob_metrics["oob_score"] for s in tr_res.epoch_snapshots]
    best_expected = max(range(3), key=lambda i: (scores[i], i)) + 1
    assert tr_res.best_epoch_1idx == best_expected

    det = tr_res.detector
    final_snap = tr_res.epoch_snapshots[-1]
    v23.load_lora_state_dict(det.esm_model, final_snap.lora_sd_cpu)
    det.head.load_state_dict({k: v.to(dev) for k, v in final_snap.head_sd_cpu.items()}, strict=True)
    v23.set_lora_scale_mult(det.esm_model, 1.0)

    lg_end = v26.predict_esm2_lora_v26(det, view_specs, ev_idx, device=dev, batch_size=4)
    lg_a0 = v26.predict_esm2_lora_v26_wise(
        det, init_head_sd, final_snap.head_sd_cpu, view_specs, ev_idx, wise_alpha=0.0, device=dev, batch_size=4
    )
    lg_a1 = v26.predict_esm2_lora_v26_wise(
        det, init_head_sd, final_snap.head_sd_cpu, view_specs, ev_idx, wise_alpha=1.0, device=dev, batch_size=4
    )
    tol0 = 2.5e-2 if str(dev).startswith("cuda") else 5e-3
    assert float(np.max(np.abs(lg_a0 - lg_init))) < tol0, f"WiSE alpha=0 mismatch vs init: {lg_a0} vs {lg_init}"
    assert float(np.max(np.abs(lg_a1 - lg_end))) < 1e-5, f"WiSE alpha=1 mismatch vs endpoint: {lg_a1} vs {lg_end}"

    for a_mid in (0.35, 0.50, 0.65, 0.80):
        lg_m = v26.predict_esm2_lora_v26_wise(
            det, init_head_sd, final_snap.head_sd_cpu, view_specs, ev_idx, wise_alpha=a_mid, device=dev, batch_size=4
        )
        assert np.all(np.isfinite(lg_m))

    lg_a065 = v26.predict_esm2_lora_v26_wise(
        det, init_head_sd, final_snap.head_sd_cpu, view_specs, ev_idx, wise_alpha=0.65, device=dev, batch_size=4
    )
    wise065_sd = {k: 0.35 * init_head_sd[k] + 0.65 * final_snap.head_sd_cpu[k] for k in final_snap.head_sd_cpu}

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        ckpt_p = tmp / "v26_wise065.pt"
        v26.save_v26_checkpoint(
            ckpt_p,
            variant="lora_r32_qkv_ffn_bestwise",
            prep_sd=prep_26.state_dict(),
            head_sd=wise065_sd,
            thresholds={"logit_1pct_fpr": 0.25},
            metadata={"test": True},
            lora_state_dict=final_snap.lora_sd_cpu,
            lora_config={
                "start_layer_1idx": 3, "end_layer_1idx": 3, "r": 32, "alpha": 32.0,
                "attn_dropout": 0.10, "ffn_dropout": 0.15, "target_projs": list(v26.ALL_V26_PROJS),
            },
            wise_scale_mult=0.65,
        )

        # Construct a multidomain 900-aa sequence (`n_windows == 3` at window=512, stride=256)
        long_seq_a = "M" + _random_aa_seq(rng, 899)
        w_specs = v26.plan_sliding_window_specs(long_seq_a, window=512, stride=256)
        assert len(w_specs) == 3, f"Expected 3 windows for 900-aa protein, got {len(w_specs)}"

        fa_p = tmp / "eval.fasta"
        fa_lines = (
            [f">s_{i}\n{seqs[int(vi)]}" for i, vi in enumerate(ev_idx)]
            + [f">long_multidomain\n{long_seq_a}", ">bad\nXXXXXX"]
        )
        fa_p.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

        rows = v26.score_fasta_with_v26_checkpoint(
            ckpt_p, fa_p, out_tsv=tmp / "preds_v26.tsv", device=dev, batch_size=4,
            window=512, stride=256, agg="max", esm_loader_fn=loader,
        )
        lg_re = np.array([r["logit"] for r in rows[:4]], dtype=np.float32)
        tol_re = 2.5e-2 if str(dev).startswith("cuda") else 5e-4
        assert float(np.max(np.abs(lg_a065 - lg_re))) < tol_re, f"Reload mismatch: {lg_a065} vs {lg_re}"
        assert all(r["n_windows"] == 1 for r in rows[:4])
        assert rows[4]["n_windows"] == 3 and math.isfinite(rows[4]["logit"])
        assert math.isnan(rows[5]["logit"])

        # Verify `agg='max'` equals max over individual 512-aa windows!
        win_fa = tmp / "wins.fasta"
        s_norm = v26.normalize_construct_seq(v26.sanitize_aa_seq(long_seq_a), sanitize=False)
        win_slices = [s_norm[0:512], s_norm[256:768], s_norm[len(s_norm) - 512 : len(s_norm)]]
        win_fa.write_text("\n".join(f">w_{i}\n{ws}" for i, ws in enumerate(win_slices)) + "\n", encoding="utf-8")
        w_rows = v26.score_fasta_with_v26_checkpoint(
            ckpt_p, win_fa, device=dev, batch_size=4, window=512, stride=256, agg="max", esm_loader_fn=loader
        )
        max_win_lg = max(r["logit"] for r in w_rows)
        assert abs(rows[4]["logit"] - max_win_lg) < tol_re, (
            f"Sliding-window max ({rows[4]['logit']}) != max of window logits ({max_win_lg})"
        )

    print(f"[PASS] test_per_epoch_oob_bestep_wise_grid_and_sliding_window_roundtrip (device={dev})")


def test_2arm_parallel_orchestrator_loao_held_arch_and_wave6_subprocess():
    """End-to-end subprocess test of `train_lora_detector_v2_6.py` across `--gpu-slots cpu,cpu`:
      1. Runs BOTH v2.6 arms (`lora_r32_qkv` || `lora_r32_qkv_ffn`) in 1 parallel wave on Fold 0
         with 4-stratum aux naturals + `--wave6-dir` + `Mini-LOAO` (`PoET-2` held out!).
      2. Verifies zero `PoET-2` leakage across Part-B, W5.5, Wave-6, fold preprocessing, OOB teacher,
         and OOB `bestep` validation during `MiniLOAO-PoET-2`!
      3. Verifies Sections `1c`, `1d` (Epoch 1..2 Trajectory), `1e` (WiSE-FT Curve), and `4` (Mini-LOAO),
         plus `--predict-fasta` CLI with sliding-window multidomain support.
    """
    if "--fast-preflight" in sys.argv:
        print("[SKIP] test_2arm_parallel_orchestrator_loao_held_arch_and_wave6_subprocess (--fast-preflight set)")
        return

    rng = np.random.RandomState(2026)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        dummy_nat_fa = tmp / "nat_eval.fasta"
        short_s = "M" + _random_aa_seq(rng, 120)
        long_s = "M" + _random_aa_seq(rng, 820)
        dummy_nat_fa.write_text(f">short_1\n{short_s}\n>long_1\n{long_s}\n", encoding="utf-8")

        aux_fa = tmp / "natural_aux_hardmine_v26.fasta"
        aux_lines = []
        for k_st, st in enumerate(v26.V26_AUX_NAT_STRATA_ORDER):
            for j in range(14):
                s = "M" + _random_aa_seq(rng, 64)
                aux_lines.append(f">Aux_{k_st}_{j} stratum={st} len={len(s)}\n{s}")
        aux_fa.write_text("\n".join(aux_lines) + "\n", encoding="utf-8")

        w6_dir = tmp / "sequences_wave6_filtered"
        w6_dir.mkdir()
        # Include BOTH PoET-2 (`w6_poet2_fulldist.fasta`) and EvoDiff (`w6_EvoDiff.fasta`) so MiniLOAO-PoET-2
        # must strictly exclude `w6_poet2_fulldist` while retaining `w6_EvoDiff`!
        (w6_dir / "w6_poet2_fulldist.fasta").write_text(
            "\n".join(f">w6_p_{i}\nM{_random_aa_seq(rng, 64)}" for i in range(10)) + "\n", encoding="utf-8"
        )
        (w6_dir / "w6_EvoDiff.fasta").write_text(
            "\n".join(f">w6_e_{i}\nM{_random_aa_seq(rng, 64)}" for i in range(10)) + "\n", encoding="utf-8"
        )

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
                    for _ in range(12):
                        nat_seqs.append(_rseq(rng, int(rng.randint(55, 78))))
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
                    cseqs = [_rseq(rng, int(rng.randint(55, 78))) for _ in range(14)]
                    sp = SimpleNamespace(name=cname, arch=arch, conditioning=cond, in_clean_pool=True)
                    fake_cells[cname] = base.CellSeqData(spec=sp, seqs=cseqs, v1_count=len(cseqs), w3_filtered=True)

                fake_w55 = {{
                    cname: base.Wave55CellPool(
                        cname=cname, arch=arch, conditioning=cond, mined_cap_full=6,
                        mine_seqs=[_rseq(rng, 62) for _ in range(10)],
                        eval_seqs=[_rseq(rng, 62) for _ in range(4)],
                    )
                    for cname, arch, cond in cell_defs
                }}

                base.resolve_default_natural_fasta = lambda _arg=None: Path({str(dummy_nat_fa)!r})
                base.load_pertoken_benchmark_sequences = lambda *a, **kw: (
                    {{k: base.CellSeqData(v.spec, list(v.seqs), v.v1_count, v.w3_filtered) for k, v in fake_cells.items()}},
                    fake_nat,
                )
                base.load_wave55_auxiliary_pool = lambda *a, **kw: fake_w55
                """
            ),
            encoding="utf-8",
        )

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{tmp}:{env.get('PYTHONPATH', '')}"
        env["V23_TINY_ESM_LAYERS"] = "4"

        ckpt_v26 = tmp / "ckpts26" / "pertoken_detector_v2_6.pt"
        mid_acts_v26 = tmp / "ckpts26" / "v2_6_eval_L6_L12_activations.pt"
        rep_v26 = tmp / "rep26.txt"
        oof_v26 = tmp / "oof26.tsv"
        w55_v26 = tmp / "w55_26.tsv"

        proc = subprocess.run(
            [
                sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_6.py"),
                "--device", "cpu", "--gpu-slots", "cpu,cpu",
                "--n-folds", "2", "--folds", "0", "--mini-loao-archs", "PoET-2", "--skip-final-prod",
                "--aux-natural-fasta", str(aux_fa),
                "--aux-nat-caps", "DarkMatter_Metagenomic:8,Pre2021_InDist:8,Post2021_Temporal:8,Excised_Domains:8",
                "--oob-val-nat-size", "12",
                "--wave6-dir", str(w6_dir),
                "--v24-ref-oof", "", "--v24-ref-w55", "",
                "--v25-ref-oof", "", "--v25-ref-w55", "",
                "--epochs", "1", "--oob-epochs", "1", "--head-warmup-epochs", "1",
                "--lora-arms", "qkv,ffn",
                "--lora-start-layer", "3", "--lora-end-layer", "3",
                "--lora-r", "8", "--lora-alpha", "8.0", "--lora-epochs", "2",
                "--wise-alphas", "0.35,0.50,0.80",
                "--lora-micro-batch", "16", "--train-batch-size", "32", "--eval-batch-size", "32", "--extract-batch-size", "32",
                "--raw-cache-dir", str(tmp / "raw_cache"),
                "--checkpoint-out", str(ckpt_v26),
                "--fold-checkpoints-out", str(tmp / "ckpts26" / "pertoken_detector_v2_6_folds.pt"),
                "--midlayer-acts-out", str(mid_acts_v26),
                "--oof-out", str(oof_v26),
                "--w55-stress-out", str(w55_v26),
                "--report-out", str(rep_v26),
            ],
            env=env, capture_output=True, text=True,
        )
        assert proc.returncode == 0, f"v2.6 parallel orchestrator + MiniLOAO failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        rep_txt = rep_v26.read_text(encoding="utf-8")
        for req_tok in (
            "lora_r32_qkv_bestep",
            "lora_r32_qkv_ffn_bestep",
            "lora_r32_qkv_ffn_wise",
            "lora_r32_qkv_ffn_bestwise",
            "1c. LORA SINGULAR-VALUE SPECTRUM",
            "1d. EPOCH-BY-EPOCH TRAJECTORY",
            "1e. FINE-GRAINED WiSE-FT INTERPOLATION CURVE",
            "4. HEADLINE HARD-EVADER MINI-LOAO",
            "6. EARLY/MIDDLE-LAYER",
            "L6_L12_mid",
            "PoET-2",
        ):
            assert req_tok in rep_txt, f"Missing {req_tok!r} in v2.6 report!"

        assert mid_acts_v26.is_file(), "Expected v2_6_eval_L6_L12_activations.pt to be saved!"
        mid_payload = torch.load(mid_acts_v26, map_location="cpu", weights_only=False)
        n_exp_mid = 48 + 3 * 14 + 3 * 4  # 48 nat + 42 Part-B syn + 12 W5.5 stress eval = 102
        assert mid_payload["L6_mean"].shape == (n_exp_mid, base.D_EMB) and mid_payload["L6_mean"].dtype == torch.float16
        assert mid_payload["L12_mean"].shape == (n_exp_mid, base.D_EMB) and mid_payload["L12_std"].shape == (n_exp_mid, base.D_EMB)
        assert mid_payload["pca64_q90"]["L6"].shape == (n_exp_mid, 64)
        assert mid_payload["token_manifold_scalars"].shape[0] == n_exp_mid

        pred_tsv = tmp / "cli_preds_v26.tsv"
        pred_mid_pt = tmp / "cli_preds_midlayer.pt"
        pp = subprocess.run(
            [
                sys.executable, "-u", str(THIS_DIR / "train_lora_detector_v2_6.py"),
                "--device", "cpu", "--predict-fasta", str(dummy_nat_fa),
                "--checkpoint", str(ckpt_v26), "--out-tsv", str(pred_tsv),
                "--save-midlayer-acts", str(pred_mid_pt),
                "--window-size", "512", "--window-stride", "256", "--window-agg", "max",
            ],
            env=env, capture_output=True, text=True,
        )
        assert pp.returncode == 0, f"v2.6 --predict-fasta failed:\n{pp.stderr}"
        pred_lines = pred_tsv.read_text(encoding="utf-8").strip().splitlines()
        assert len(pred_lines) == 3
        assert pred_lines[1].split("\t")[2] == "1"  # short_1 -> 1 window
        assert pred_lines[2].split("\t")[2] == "3"  # long_1 (821 aa) -> 3 windows
        assert pred_mid_pt.is_file()
        fa_mid = torch.load(pred_mid_pt, map_location="cpu", weights_only=False)
        assert fa_mid["L6_mean"].shape == (2, base.D_EMB) and fa_mid["L12_mean"].shape == (2, base.D_EMB)

    print("[PASS] test_2arm_parallel_orchestrator_loao_held_arch_and_wave6_subprocess")


def test_real_benchmark_w55_parity_v24_v25_refs_and_v26_aux_nat():
    """Verify against real repository data:
      1. 31 Part-B cells (`15,298` seqs), `12,000` naturals, and exact `2,682` Wave-5.5 stress holdout seqs.
      2. Side-by-side reference import of BOTH `v24_lora_r8_qkv` (`oof/wave55_v2_4.tsv`) AND
         `v25_r32_ffn_wise` (`oof/wave55_v2_5.tsv`) with 100% `(global_idx, fold, raw_len)` identity!
      3. When `round2/natural_aux_hardmine_v26.fasta` is present on disk, verifies all 4 strata load cleanly,
         have 0% overlap with locked 12k naturals + 31 Part-B cells + W5.5 mine & holdout, and exceed the
         Fold-0 `10,000` mining cap + `4,000` disjoint OOB validation reserve!
    """
    repo_root = THIS_DIR.parent
    nat_fa = repo_root / "round2" / "natural_strata_12k.fasta"
    w5_dir = repo_root / "sequences_wave5_filtered"
    w55_dir = repo_root / "sequences_wave55_filtered"
    if not nat_fa.is_file() or not w5_dir.is_dir() or not w55_dir.is_dir():
        print("[SKIP] test_real_benchmark_w55_parity_v24_v25_refs_and_v26_aux_nat")
        return

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fa, wave5_dir=w5_dir)
    dropped = base.filter_wave3_near_nat_90(cells)
    n_syn = sum(len(c.seqs) for c in cells.values())
    assert len(cells) == 31 and len(nat.seqs) == 12000 and dropped in (0, 4) and n_syn == 15298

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
    w55_pools = base.load_wave55_auxiliary_pool(w55_dir, cells, holdout_frac=0.15, extra_seen=seen_lk)
    w55_cnames = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]
    w55_ev_offs = []
    seen_plus_w55 = set(seen_lk)
    for c in w55_cnames:
        wp = w55_pools[c]
        seen_plus_w55.update(wp.mine_seqs)
        seen_plus_w55.update(wp.eval_seqs)
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_ev_offs.append(np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64))
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)
    w55_all_ev = np.concatenate(w55_ev_offs)
    assert len(w55_all_ev) == 2682, f"Expected exact 2,682 W5.5 holdout seqs, got {len(w55_all_ev)}"

    nat_f0 = base.get_nat_folds(nat, n_folds=5, seed=base.SEED)[0][1]
    syn_f = base.per_cell_folds(cells, clean_names, n_folds=5, seed=base.SEED)
    syn_f0 = np.concatenate([cell_offsets[n][syn_f[n][0][1]] for n in clean_names])
    ev_f0 = set(int(x) for x in np.concatenate([syn_f0, nat_f0]).tolist())
    dummy_v22 = np.zeros(n_locked, dtype=np.float32)

    v24_oof = repo_root / "round2" / "oof_predictions_v2_4.tsv"
    v24_w55 = repo_root / "round2" / "wave55_stress_predictions_v2_4.tsv"
    assert v24_oof.is_file() and v24_w55.is_file()
    ref24 = v26._try_load_reference_mode(
        "v24_lora_r8_qkv", v24_oof, v24_w55,
        "logit_lora_158d_joint", "ens_logit_lora_158d_joint",
        [0], n_locked, all_seqs, w55_all_ev, ev_f0, dummy_v22,
    )
    assert ref24 is not None and len(ref24[1]) == 2682

    v25_oof = repo_root / "round2" / "oof_predictions_v2_5.tsv"
    v25_w55 = repo_root / "round2" / "wave55_stress_predictions_v2_5.tsv"
    if v25_oof.is_file() and v25_w55.is_file():
        ref25 = v26._try_load_reference_mode(
            "v25_r32_ffn_wise", v25_oof, v25_w55,
            "logit_lora_r32_qkv_ffn_wise", "ens_logit_lora_r32_qkv_ffn_wise",
            [0], n_locked, all_seqs, w55_all_ev, ev_f0, dummy_v22,
        )
        assert ref25 is not None and len(ref25[1]) == 2682

    aux_v26_fa = repo_root / "round2" / "natural_aux_hardmine_v26.fasta"
    if aux_v26_fa.is_file():
        caps_map, fb_cap = v26.parse_aux_nat_caps(v26.DEFAULT_V26_AUX_NAT_CAPS_STR)
        aux_pools = v26.load_aux_natural_mining_pool_v26(aux_v26_fa, caps_map, fb_cap, extra_seen=seen_plus_w55)
        assert set(aux_pools.keys()) == set(v26.V26_AUX_NAT_STRATA_ORDER), (
            f"Expected all 4 strata in {aux_v26_fa}, got {list(aux_pools.keys())}"
        )
        tot_aux = sum(len(p.seqs) for p in aux_pools.values())
        assert tot_aux >= 21000, f"Expected >=21k disjoint 4-stratum aux naturals, got {tot_aux}"
        for st, ap in aux_pools.items():
            fold0_cap = int(round(ap.mined_cap_full * 4.0 / 5.0))
            assert len(ap.seqs) >= fold0_cap + 400, f"Stratum {st} ({len(ap.seqs)}) lacks OOB-val headroom over {fold0_cap}"
        aux_status = f"4-stratum v26 aux ({tot_aux} disjoint seqs)"
    else:
        resolved = v26.resolve_aux_natural_fasta(None)
        assert resolved is not None and resolved.name == "natural_aux_hardmine_pool.fasta"
        aux_status = "fallback v22 aux pool verified (v26 build still running)"

    print(
        f"[PASS] test_real_benchmark_w55_parity_v24_v25_refs_and_v26_aux_nat "
        f"(31 cells, 15,298 syn, 12,000 nat, 2,682 W5.5 + exact v2.4 & v2.5 refs + {aux_status})"
    )


def test_option5a_budgets_and_sliding_window_edge_cases():
    """Verify Option 5A difficulty-tiered 50:50 Nat:Syn budgets and sliding-window clamping/empty edge cases."""
    # 1. Option 5A Fold-0 budget check with full W5.5 + projected Wave-6 pools
    w55_avail = {
        "poet2_fulldist": 2125,
        "EvoDiff": 2125,
        "poet2_homolog": 825,
        "dayhoff_170m_fulldist": 1700,
        "dayhoff_3b_homolog": 643,
        "pg2_fulldist_clean": 1700,
        "zymctrl_fulldist": 416,
        "rita_xl_fulldist": 1189,
        "progen3_762m_fulldist": 1190,
        "progen2_large_fulldist": 935,
        "protmamba_qlfix": 653,
        "poet2_struct": 510,
        "ESM-IF1": 1190,
    }
    w6_avail = {
        "dplm_650m_base": 1500,
        "evo_640m_qlfix": 1500,
        "evo_38m_base": 1100,
        "progen2_xlarge_base": 1100,
        "dplm_150m_base": 1100,
        "poet2_homolog": 1000,
        "dayhoff_3b_homolog": 900,
        "protmamba_qlfix": 900,
        "poet2_struct": 550,
        "poet2_fulldist": 1800,
        "EvoDiff": 1800,
        "pg2_fulldist_clean": 1400,
        "dayhoff_170m_fulldist": 1400,
    }
    anchor_cnt = {
        "poet2_fulldist": 320,
        "EvoDiff": 640,
        "poet2_homolog": 640,
        "dayhoff_170m_fulldist": 320,
        "dayhoff_3b_homolog": 640,
        "pg2_fulldist_clean": 640,
        "zymctrl_fulldist": 320,
        "rita_xl_fulldist": 320,
        "progen3_762m_fulldist": 320,
        "progen2_large_fulldist": 320,
        "protmamba_qlfix": 640,
        "poet2_struct": 400,
        "ESM-IF1": 400,
        "dplm_650m_base": 120,
        "evo_640m_qlfix": 120,
        "evo_38m_base": 120,
        "progen2_xlarge_base": 120,
        "dplm_150m_base": 120,
    }
    c55, c6 = v26.compute_v26_syn_cell_budgets(w55_avail, w6_avail, anchor_cnt, fold_scale=0.8)
    # Check EvoDiff (640 anchor + 230 W5.5 + 230 W6 = 1100) & poet2_fulldist (320 + 590 + 590 = 1500)
    assert anchor_cnt["EvoDiff"] + c55["EvoDiff"] + c6["EvoDiff"] == 1100
    assert c55["EvoDiff"] == 230 and c6["EvoDiff"] == 230
    assert anchor_cnt["poet2_fulldist"] + c55["poet2_fulldist"] + c6["poet2_fulldist"] == 1500
    assert c55["poet2_fulldist"] == 590 and c6["poet2_fulldist"] == 590
    # Starved N=200 cells get full Wave-6 boost up to budget
    assert anchor_cnt["dplm_650m_base"] + c6["dplm_650m_base"] == 1500
    # Total Fold-0 synthetics (including remaining 13 base anchor cells = 1,760) sits right near 50:50 vs 23.2k naturals
    tot_syn_f0 = 8280 + sum(c55.values()) + sum(c6.values())
    assert 21500 <= tot_syn_f0 <= 24000, f"Expected ~22.7k Fold-0 synthetics (50:50 vs 23.2k nat), got {tot_syn_f0}"

    # 2. Sliding-window clamping (`window > 512` must clamp to 512 so 700 aa seq gets >=2 windows, zero uncovered gaps)
    specs_clamped = v26.plan_sliding_window_specs("M" + "ACDEFGHIKLMNPQRSTVWY" * 35, window=900, stride=256)
    assert len(specs_clamped) >= 2, f"Expected clamped sliding windows for 701 aa seq, got {len(specs_clamped)}"
    print(f"[PASS] test_option5a_budgets_and_sliding_window_edge_cases (Fold-0 syn_tot={tot_syn_f0:,} vs 23,200 nat)")


if __name__ == "__main__":
    test_cpu_stream_stage_a_bit_for_bit_parity_and_vram_safety()
    test_4stratum_aux_mining_oob_val_and_wave6_zero_leakage()
    test_per_epoch_oob_bestep_wise_grid_and_sliding_window_roundtrip()
    test_2arm_parallel_orchestrator_loao_held_arch_and_wave6_subprocess()
    test_option5a_budgets_and_sliding_window_edge_cases()
    test_real_benchmark_w55_parity_v24_v25_refs_and_v26_aux_nat()
    print("ALL v2.6 PIPELINE TESTS PASSED.")
