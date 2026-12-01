#!/usr/bin/env python3
"""Comprehensive unit & integration test suite for the v2.7 pipeline:
  - `detector_head_v2_7.py` (OOB-anchored `StratumNatQuantileTracker` + per-epoch Stage-A OOB selection/SWA)
  - `l12_cache_v2_7.py` (`L12TokenCache` + `152d`/`186d` fold-local preprocessor parity)
  - `train_lora_detector_v2_7.py` (rebalanced hard-cell budgets, deduplicated `<25%-ID` OOB val, smooth `cb_pAUC@2%`,
    `--skip-lora --ablate-l12` + Mini-LOAO, full Stage-B LoRA + all-epoch WiSE-FT + `--predict-fasta` sliding window).
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import detector_head_v2_7 as hd27  # noqa: E402
import l12_cache_v2_7 as l12c  # noqa: E402
import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402


def _make_tiny_esm2_1280(num_layers: int = 6, seed: int = 123):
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


def _rand_seq(rng: np.random.RandomState, length: int) -> str:
    return "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=length))


def test_oob_anchored_stratum_tracker_no_collapse() -> None:
    """Verify Stage-B `freeze_train_updates=True` + `update_from_oob_nat` breaks the `tau_nat` collapse loop."""
    trk = hd27.StratumNatQuantileTracker(
        maxlen_per_stratum=128,
        quantile=0.985,
        init_tau=2.8,
        tau_floor=2.8,
        nat_tau_floor=2.8,
        freeze_train_updates=True,
    )
    rng = np.random.RandomState(7)
    oob_st = np.repeat(np.arange(4, dtype=np.int64), 40)
    oob_s0 = np.concatenate([
        rng.normal(0.5, 1.0, 40) + 1.2,   # stratum 0 (heavier tail)
        rng.normal(0.5, 1.0, 40) + 1.8,   # stratum 1 (heaviest tail)
        rng.normal(0.0, 0.8, 40),         # stratum 2
        rng.normal(0.2, 0.9, 40),         # stratum 3
    ]).astype(np.float32)
    syn_t0 = trk.update_from_oob_nat(oob_s0, oob_st, lock_nat_anchor=True)
    nat_anchor0 = trk.effective_nat_tau()
    st_anchors0 = dict(trk.stratum_tau_anchors)
    assert syn_t0 >= 2.8
    assert len(st_anchors0) == 4 and st_anchors0[1] > st_anchors0[2]

    # Simulate severe training-natural memorization (-4.5 logits for 10 steps)
    for _ in range(10):
        s_mem = torch.full((64,), -4.5, dtype=torch.float32)
        y_mem = torch.zeros(64, dtype=torch.float32)
        st_mem = torch.randint(0, 4, (64,), dtype=torch.long)
        trk.record_microbatch_detached(s_mem, y_mem, st_mem)
        trk.step_update()

    # Raw diagnostic `train_tau_obs` drops, but effective syn & nat taus MUST NOT collapse!
    assert trk.train_tau_obs < 0.0, f"Expected diagnostic train_tau_obs to reflect collapse, got {trk.train_tau_obs}"
    assert abs(trk.effective_syn_tau() - syn_t0) < 1e-6, "Stage-B tau_syn collapsed on memorized train naturals!"
    assert abs(trk.effective_nat_tau() - nat_anchor0) < 1e-6, "Stage-B tau_nat collapsed on memorized train naturals!"
    # Shared global ceiling in `nat_tau_tensor` (never grants heavy-tailed stratum 1 a lenient ceiling),
    # while diagnostic `stratum_tau_anchors` stay intact!
    assert trk.stratum_tau_anchors == st_anchors0
    t_shared = trk.nat_tau_tensor(torch.tensor([0, 1, 2, 3], dtype=torch.long), torch.device("cpu"))
    assert isinstance(t_shared, float) and abs(t_shared - nat_anchor0) < 1e-6
    assert t_shared < st_anchors0[1], "Heavy-tailed stratum must face the shared global ceiling, not a higher lenient ceiling!"

    # When OOB unseen tail shifts UP (+1.5), tau_syn rises while tau_nat anchor stays locked!
    syn_t1 = trk.update_from_oob_nat(oob_s0 + 1.5, oob_st, lock_nat_anchor=True)
    assert syn_t1 > syn_t0 + 1.0, f"Expected tau_syn floor to track rising OOB tail: {syn_t0} -> {syn_t1}"
    assert abs(trk.effective_nat_tau() - nat_anchor0) < 1e-6, "Expected locked nat_anchor to remain stable!"
    print(f"[PASS] OOB-anchored StratumNatQuantileTracker: zero collapse under -4.5 mem (tr_obs={trk.train_tau_obs:+.2f}, tau_syn={syn_t0:+.2f}->{syn_t1:+.2f}, tau_nat={nat_anchor0:+.2f})")


def test_stage_a_per_epoch_oob_selection_and_swa() -> None:
    torch.manual_seed(19)
    tok = torch.randn(96, 24, 152, dtype=torch.float16)
    tok_f = tok.float()
    tok_f[0::2, 4:12, :10] += 1.3
    tok = tok_f.half()
    mask = torch.ones(96, 24, dtype=torch.bool)
    y_tr = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(64)], dtype=np.float32)
    oob_syn = np.arange(64, 96, 2, dtype=np.int64)
    oob_nat = np.arange(65, 96, 2, dtype=np.int64)

    def _oob_fn(sn, ss):
        return v27.compute_oob_val_metrics_v27(sn, ss)

    net_best, _ = hd27.train_v27_clean_head(
        tok, mask, y_tr, train_slots=np.arange(64), epochs=6, batch_size=16,
        oob_nat_slots=oob_nat, oob_syn_slots=oob_syn, oob_score_fn=_oob_fn,
        select_mode="best_oob", min_oob_epoch=2, device="cpu", seed=19,
    )
    assert len(net_best.oob_history_) == 5
    assert 2 <= net_best.best_oob_epoch_ <= 6

    net_swa, _ = hd27.train_v27_clean_head(
        tok, mask, y_tr, train_slots=np.arange(64), epochs=6, batch_size=16,
        oob_nat_slots=oob_nat, oob_syn_slots=oob_syn, oob_score_fn=_oob_fn,
        select_mode="swa_top3", min_oob_epoch=2, device="cpu", seed=19,
    )
    assert len(net_swa.oob_history_) == 5
    print(f"[PASS] Stage-A per-epoch OOB selection (best_oob ep={net_best.best_oob_epoch_}) & swa_top3 verified")


def test_l12_compressed_cache_and_186d_parity() -> None:
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    tiny_esm, alphabet = _make_tiny_esm2_1280(num_layers=6, seed=31)
    loader = lambda: (copy.deepcopy(tiny_esm), alphabet)

    rng = np.random.RandomState(43)
    all_seqs = [_rand_seq(rng, int(rng.randint(60, 85))) for _ in range(18)]
    raw_cache, l12_cache, embs_trim, view_specs = l12c.extract_v27_raw_cache(
        all_seqs=all_seqs,
        n_naturals=10,
        esm_loader_fn=loader,
        devices=[dev],
        batch_size=8,
        k_basis=96,
        k_basis_l12=72,
        crop_jitter_prob=0.0,
        strip_tags=False,
        include_l12=True,
    )
    assert l12_cache is not None

    with tempfile.TemporaryDirectory(prefix="test_v27_l12_") as td:
        l12c.save_l12_cache_dir(Path(td), "sig_abc", l12_cache)
        reloaded = l12c.load_l12_cache_dir(Path(td), "sig_abc")
        assert reloaded is not None
        assert float((reloaded.coef12_cpu.float() - l12_cache.coef12_cpu.float()).abs().max().item()) == 0.0

    nat_tr = np.arange(8, dtype=np.int64)
    tr_all = np.arange(14, dtype=np.int64)
    tgt = np.arange(18, dtype=np.int64)
    prep_152, prep_186, feats_186, mask_u = l12c.fit_v27_fold_preprocessor_and_tensors(
        raw_cache, l12_cache, nat_tr, embs_trim, tr_all, tgt,
        adapter_r=8, n_pcs_l12=16, device=dev, keep_on_cpu=True,
    )
    assert feats_186.shape == (18, base.L_MAX_TRIM, 152 + 16 + 2)
    assert prep_152.d_tok == 152 and prep_186.d_tok == 170 and prep_186.use_l12

    # Verify numerical parity between cached `feats_186` and direct forward pass through `prep_186`
    # using the same backbone precision/device & batching as `extract_v27_raw_cache`!
    from train_lora_detector_v2_3 import _cast_esm_backbone_cuda, patch_esm2_sdpa

    ref_esm = _cast_esm_backbone_cuda(patch_esm2_sdpa(copy.deepcopy(tiny_esm)), dev)
    bc = alphabet.get_batch_converter()
    all_order = np.argsort([len(view_specs[i][0]) for i in range(len(view_specs))])[::-1]
    pos0 = int(np.where(all_order == 0)[0][0])
    b_st = (pos0 // 8) * 8
    b_idx = all_order[b_st : b_st + 8]
    k0 = int(np.where(b_idx == 0)[0][0])
    b_specs = [view_specs[int(i)] for i in b_idx]
    _, _, b_toks = bc([(f"s_{i}", sp[0]) for i, sp in enumerate(b_specs)])
    b_toks = b_toks.to(dev)
    with torch.no_grad():
        out = ref_esm(b_toks, repr_layers=[2, 4, 6], return_contacts=False)
        r12 = out["representations"][2].float().cpu()
        r24 = out["representations"][4].float().cpu()
        r33 = out["representations"][6].float().cpu()
        aa_tok_ids = torch.tensor([alphabet.get_idx(aa) for aa in CANONICAL_AA_STR], dtype=torch.long, device=dev)
        lp20 = torch.log_softmax(out["logits"][:, :, aa_tok_ids].float(), dim=-1).cpu()
        L_i = len(view_specs[0][1])
        off = view_specs[0][2]
        aa0 = torch.tensor([[base.AA_TO_ID[ch] for ch in view_specs[0][1]]], dtype=torch.long)
        m0 = torch.ones((1, L_i), dtype=torch.bool)
        x_direct, _ = prep_186(
            r24[k0 : k0 + 1, off : off + L_i], r33[k0 : k0 + 1, off : off + L_i],
            lp20[k0 : k0 + 1, off : off + L_i], aa0, m0, t12=r12[k0 : k0 + 1, off : off + L_i],
        )
    mean_152 = float((x_direct[0, :, :152] - feats_186[0, :L_i, :152].float()).abs().mean().item())
    mean_p12 = float((x_direct[0, :, 152:168] - feats_186[0, :L_i, 152:168].float()).abs().mean().item())
    mean_cos = float((x_direct[0, :, 168:170] - feats_186[0, :L_i, 168:170].float()).abs().mean().item())
    assert mean_152 < 1e-2, f"152d mean parity mismatch: {mean_152}"
    assert mean_p12 < 1e-2, f"L12 proj12 mean parity mismatch: {mean_p12}"
    assert mean_cos < 2e-2, f"L12 cos mean parity mismatch: {mean_cos}"

    # Also verify `include_legacy_scalars=True` (192d = 152 + L12(16+2) + 6 legacy scalars) cache vs live parity!
    prep_158_l, prep_192_l, feats_192, _ = l12c.fit_v27_fold_preprocessor_and_tensors(
        raw_cache, l12_cache=l12_cache, nat_train_indices=nat_tr, embs_trim_all=embs_trim,
        train_all_indices=tr_all, target_indices=tgt,
        adapter_r=8, n_pcs_l12=16, device=dev, keep_on_cpu=True, include_legacy_scalars=True,
    )
    assert prep_158_l.d_tok == 158 and prep_192_l.d_tok == 176 and feats_192.shape[-1] == 176
    with torch.no_grad():
        x_dir_leg, _ = prep_192_l(
            r24[k0 : k0 + 1, off : off + L_i], r33[k0 : k0 + 1, off : off + L_i],
            lp20[k0 : k0 + 1, off : off + L_i], aa0, m0, t12=r12[k0 : k0 + 1, off : off + L_i],
        )
    mean_leg6 = float((x_dir_leg[0, :, -6:] - feats_192[0, :L_i, -6:].float()).abs().mean().item())
    assert mean_leg6 < 1e-2, f"Legacy 6 scalar cache parity mismatch: {mean_leg6}"
    print(f"[PASS] L12 compressed cache + 186d/192d fold-local parity (mean_152={mean_152:.2e}, mean_proj12={mean_p12:.2e}, mean_cos={mean_cos:.2e}, mean_leg6={mean_leg6:.2e})")


def test_rebalanced_budgets_and_smooth_oob_metrics() -> None:
    # Verify EvoDiff & PoET-2 get generous budgets on Fold 0 (fixing v2.6's 230+230 starvation!)
    w55_av = {"EvoDiff": 2125, "poet2_fulldist": 2125, "pg2_fulldist_clean": 1700, "dayhoff_170m_fulldist": 1700}
    w6_av = {"EvoDiff": 2000, "poet2_fulldist": 2000, "pg2_fulldist_clean": 1500, "dayhoff_170m_fulldist": 1500, "dplm_650m_base": 1600}
    anc = {"EvoDiff": 640, "poet2_fulldist": 320, "pg2_fulldist_clean": 640, "dayhoff_170m_fulldist": 320, "dplm_650m_base": 120}
    c55, c6 = v27.compute_v27_syn_cell_budgets(w55_av, w6_av, anc, fold_scale=0.8)
    assert c55["EvoDiff"] + c6["EvoDiff"] == 1360, f"Expected 1360 EvoDiff evaders (vs 460 in v2.6), got {c55['EvoDiff']}+{c6['EvoDiff']}"
    assert c55["poet2_fulldist"] + c6["poet2_fulldist"] == 1680
    assert c6["dplm_650m_base"] == 1080  # <= EvoDiff!

    # Verify decoupled per-cell `w_pos` reweighting: `poet2_homolog` (1800 seqs) matches `EvoDiff` (4600 seqs)
    # total gradient share, while `ProteinMPNN` (720 seqs) > `dplm_150m_base` (1134 seqs)!
    pos_cnames = (
        ["EvoDiff"] * 4600
        + ["poet2_homolog"] * 1800
        + ["ProteinMPNN"] * 720
        + ["dplm_150m_base"] * 1134
    )
    w_pos = v27.compute_v27_pos_cell_weights(pos_cnames)
    assert abs(float(np.mean(w_pos)) - 1.0) < 1e-5
    g_evo = float(np.sum(w_pos[:4600]))
    g_poet = float(np.sum(w_pos[4600 : 4600 + 1800]))
    g_mpnn = float(np.sum(w_pos[6400 : 6400 + 720]))
    g_dplm = float(np.sum(w_pos[7120:]))
    assert abs(g_evo - g_poet) / g_evo < 0.02, f"Expected equal Tier-1 grad share, got {g_evo} vs {g_poet}"
    assert g_mpnn > g_dplm * 1.8, f"Expected ProteinMPNN ({g_mpnn}) > 1.8x dplm_150m_base ({g_dplm})"

    # Verify crop-view weight conservation preserves exact 50:50 pos:neg balance even when only positives have crops
    c_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    c_y = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    c_w = np.ones(4, dtype=np.float32)
    c_st = np.array([-1, -1, 0, 1], dtype=np.int64)
    crop_of = np.array([4, 5, -1, -1], dtype=np.int64)
    _, vy, vw, _ = v27.augment_with_crop_views_weights_and_strata(
        c_idx, c_y, c_w, c_st, crop_of, conserve_parent_weight=True, crop_weight_share=0.35
    )
    assert abs(float(np.sum(vw[vy > 0.5])) - float(np.sum(vw[vy < 0.5]))) < 1e-5

    # Verify smooth `cb_pAUC@2%` OOB metric prefers well-calibrated rankings and penalizes runaway & stratum skew
    rng = np.random.RandomState(11)
    s_nat_good = rng.normal(-2.0, 1.0, 400).astype(np.float32)
    nat_st = np.repeat(np.arange(4, dtype=np.int64), 100)
    s_syn_good = rng.normal(2.5, 1.0, 200).astype(np.float32)
    syn_cids = np.repeat(np.arange(4, dtype=np.int32), 50)
    syn_hard = syn_cids >= 2

    m_good = v27.compute_oob_val_metrics_v27(s_nat_good, s_syn_good, syn_cids, nat_st, syn_hard)
    m_runaway = v27.compute_oob_val_metrics_v27(s_nat_good * 10.0 + 18.0, s_syn_good * 10.0 + 18.0, syn_cids, nat_st, syn_hard)
    s_nat_skew = s_nat_good.copy()
    s_nat_skew[nat_st == 1] += 4.0
    m_skew = v27.compute_oob_val_metrics_v27(s_nat_skew, s_syn_good, syn_cids, nat_st, syn_hard)
    assert m_good["oob_score"] > m_runaway["oob_score"] + 0.5
    assert m_good["oob_score"] > m_skew["oob_score"]
    assert m_good["oob_cb_pauc2"] > 0.90
    print(f"[PASS] Rebalanced v2.7 budgets (EvoDiff=640+680+680=2000) & smooth cb_pAUC2 OOB scoring (good={m_good['oob_score']:.3f}, skew={m_skew['oob_score']:.3f}, runaway={m_runaway['oob_score']:.3f})")


def test_dynamic_arm_specs_and_partial_fold_ref_import() -> None:
    """Verify dynamic rank naming (`r{rank}`), `qkv_l12` preset, and partial-fold reference TSV import."""
    ap = v27.build_argparser()
    args_arms = ap.parse_args(["--lora-arms", "qkv,ffn,qkv_l12", "--lora-r", "8", "--lora-start-layer", "16", "--lora-end-layer", "32"])
    specs = v27.build_v27_arm_specs(args_arms)
    assert [s.mode_name for s in specs] == ["v27_lora_r8_qkv", "v27_lora_r8_qkv_ffn", "v27_lora_r8_qkv_l12"]
    assert specs[0].start_layer_1idx == 16 and specs[2].start_layer_1idx == 12
    assert specs[2].target_projs == ("q_proj", "k_proj", "v_proj")
    assert all(abs(s.lora_alpha - 8.0) < 1e-6 for s in specs), f"Expected auto lora_alpha=8.0 (scaling=1.0), got {[s.lora_alpha for s in specs]}"

    # Partial-fold ref import: Fold-0-only ref TSV imported when v2.7 evaluates folds [0, 1]
    rng = np.random.RandomState(55)
    all_seqs = [_rand_seq(rng, 64) for _ in range(12)]
    expected_by_fold = {0: {0, 1, 2, 3}, 1: {4, 5, 6, 7}}
    w55_g = np.array([8, 9, 10, 11], dtype=np.int64)
    v22_oof = np.linspace(-2.0, 2.0, 8, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="test_v27_ref_") as td_s:
        td = Path(td_s)
        oof_p = td / "ref_oof.tsv"
        w55_p = td / "ref_w55.tsv"
        oof_lines = ["global_idx\tfold\traw_len\tlogit_v22_posneg_scr\tlogit_ref"]
        for gi in sorted(expected_by_fold[0]):
            oof_lines.append(f"{gi}\t0\t{len(all_seqs[gi])}\t{v22_oof[gi]:.5f}\t{float(gi) * 0.5:.5f}")
        oof_p.write_text("\n".join(oof_lines) + "\n", encoding="utf-8")

        w55_lines = ["global_idx\traw_len\tens_logit_ref"]
        for gi in w55_g:
            w55_lines.append(f"{int(gi)}\t{len(all_seqs[int(gi)])}\t{float(gi) * 0.25:.5f}")
        w55_p.write_text("\n".join(w55_lines) + "\n", encoding="utf-8")

        res = v27._try_load_reference_mode_v27(
            "v26_ref", oof_p, w55_p, "logit_ref", "ens_logit_ref",
            selected_folds=[0, 1], n_locked_benchmark=8, all_seqs=all_seqs,
            w55_all_eval_global=w55_g, expected_globals_by_fold=expected_by_fold, oof_v22_check=v22_oof,
        )
        assert res is not None, "Expected partial-fold ref import to succeed on Fold 0 overlap!"
        oof_ref, w55_ref, cov_folds = res
        assert cov_folds == [0], f"Expected covered_folds=[0], got {cov_folds}"
        assert np.all(np.isfinite(oof_ref[:4])) and np.all(np.isnan(oof_ref[4:8]))
        assert len(w55_ref) == 4 and np.all(np.isfinite(w55_ref))
    print("[PASS] Dynamic rank arm specs (`qkv,ffn,qkv_l12`) & partial-fold reference TSV import verified")


def test_matched_family_fold_safety_weights_crossfit_and_oob() -> None:
    """Verify fold-safe matched-family catalog, exact 50:50 within-family weights (incl. crops & sharing),
    eval-parent blocking from `aux_v26`, pair-coupled cross-fit (`n_paired_split == 0`), and cross-class
    `<25%-ID` OOB isolation (`oob_nat` vs `train_syn` & `oob_syn` vs `train_nat`).
    """
    rng = np.random.RandomState(2027)
    with tempfile.TemporaryDirectory(prefix="test_v27_mf_") as td_s:
        td = Path(td_s)

        # Build synthetic sequences:
        #   syn0, syn1 share natA (clean pair, 2:1 sharing)
        #   syn2 pairs with natB (clean pair, exact overlap with aux_v26!)
        #   syn_eval pairs with nat_eval (Fold-f eval parent — also present in aux_v26! Must be blocked!)
        #   syn_col collides with nat12k (should be dropped by --matched-family-drop-colliding-syn)
        #   syn_zym_clean is clean no_nat ZymCTRL (must be KEPT!)
        #   syn_w55h is W5.5 holdout whose parent nat_w55h is in aux_v26 (must be blocked!)
        nat_tr_seqs = [_rand_seq(rng, 70) for _ in range(12)]
        natA = _rand_seq(rng, 70)
        natB = _rand_seq(rng, 70)
        nat_eval = _rand_seq(rng, 70)
        nat_w55h = _rand_seq(rng, 70)
        aux_bg_seqs = [_rand_seq(rng, 70) for _ in range(16)]

        syn0 = _rand_seq(rng, 70)
        syn1 = _rand_seq(rng, 70)
        syn2 = _rand_seq(rng, 70)
        syn_eval = _rand_seq(rng, 70)
        syn_col = _rand_seq(rng, 70)
        syn_zym_clean = _rand_seq(rng, 70)
        syn_w55h = _rand_seq(rng, 70)
        syn_uncond = [_rand_seq(rng, 70) for _ in range(6)]

        mf_fa = td / "natural_matched_family_v27.fasta"
        mf_fa.write_text(
            f">MatchedNatV27_00001 stratum=Pre2021_InDist acc=A\n{natA}\n"
            f">MatchedNatV27_00002 stratum=Pre2021_InDist acc=B\n{natB}\n"
            f">MatchedNatV27_00003 stratum=Pre2021_InDist acc=EV\n{nat_eval}\n",
            encoding="utf-8",
        )
        pairs_tsv = td / "matched_family_pairs_v27.tsv"
        hdr = (
            "wave\tcell\tconditioning\tsyn_fasta\tsyn_idx\tsyn_header\tsyn_seq_sha256\tsyn_len\t"
            "template_kind\ttemplate_id\tis_w55_holdout\tis_train_excluded\thits_syn_nat12k_ge25\t"
            "max_id_syn_nat12k\tnat_id\tnat_source\tnat_stratum\tnat_seq_sha256\tnat_len\tsyn_nat_fident\t"
            "hits_nat12k_ge25\tmax_id_nat12k\thit_nat12k_id\thits_viral_ge25\thits_w55_holdout_ge25\t"
            "in_aux26_ge25\tmax_id_aux26\tclean_all_folds_pair\tn_train_syns_sharing_nat\trecommended_syn_weight\n"
        )
        def _prow(cell, seq, nseq, is_w55h=0, is_excl=0, h_s12=0, h_n12=0, clean=1):
            ssha = v27.seq_sha256(seq)
            nsha = v27.seq_sha256(nseq) if nseq else ""
            return (
                f"w4\t{cell}\thomolog\tf.fa\t0\th\t{ssha}\t{len(seq)}\tctx\tt0\t"
                f"{is_w55h}\t{is_excl}\t{h_s12}\t0.0000\tN\tsrc\tPre2021_InDist\t{nsha}\t{len(nseq)}\t0.5000\t"
                f"{h_n12}\t0.0000\t\t0\t0\t0\t0.0000\t{clean}\t1\t1.0000\n"
            )

        pairs_tsv.write_text(
            hdr
            + _prow("poet2_homolog", syn0, natA, clean=1)
            + _prow("dayhoff_3b_homolog", syn1, natA, clean=1)
            + _prow("ESM-IF1", syn2, natB, clean=1)
            + _prow("poet2_homolog", syn_eval, nat_eval, clean=1)
            + _prow("poet2_homolog", syn_col, natA, h_s12=1, clean=0)
            + _prow("zymctrl_fulldist", syn_zym_clean, "", clean=0)
            + _prow("poet2_homolog", syn_w55h, nat_w55h, is_w55h=1, clean=0),
            encoding="utf-8",
        )

        cat = v27.load_matched_family_catalog(pairs_tsv, mf_fa)
        assert cat is not None
        assert v27.seq_sha256(syn0) in cat.syn_sha_to_nat_sha
        assert v27.seq_sha256(syn1) in cat.syn_sha_to_nat_sha
        assert v27.seq_sha256(syn_col) not in cat.syn_sha_to_nat_sha
        assert v27.seq_sha256(syn_col) in cat.colliding_syn_shas
        assert v27.seq_sha256(syn_zym_clean) not in cat.colliding_syn_shas
        assert v27.seq_sha256(nat_w55h) in cat.w55_holdout_nat_shas

        # Assemble `all_seqs` (with natB, nat_eval, nat_w55h in aux_v26; natA appended after)
        all_seqs = (
            list(nat_tr_seqs)
            + [syn0, syn1, syn2, syn_col, syn_zym_clean] + list(syn_uncond)
            + list(aux_bg_seqs) + [natB, nat_eval, nat_w55h]
            + [natA]
        )
        n_nat = len(nat_tr_seqs)
        syn_start = n_nat
        syn_tr_idx = np.arange(syn_start, syn_start + 5 + len(syn_uncond), dtype=np.int64)
        aux_start = syn_start + 5 + len(syn_uncond)
        aux_all_idx = np.arange(aux_start, aux_start + len(aux_bg_seqs) + 3, dtype=np.int64)
        g_natB = aux_start + len(aux_bg_seqs)
        g_nat_eval = aux_start + len(aux_bg_seqs) + 1
        g_nat_w55h = aux_start + len(aux_bg_seqs) + 2
        g_natA = aux_start + len(aux_bg_seqs) + 3

        cat.nat_sha_to_global[v27.seq_sha256(natA)] = g_natA
        cat.nat_sha_to_global[v27.seq_sha256(natB)] = g_natB
        cat.nat_sha_to_global[v27.seq_sha256(nat_eval)] = g_nat_eval

        # Add synthetic crop views for syn0 and natA to verify crop weight conservation on matched pairs!
        N_base = len(all_seqs)
        all_seqs_ext = all_seqs + [syn0[:60], natA[:60]]
        crop_view_of = np.full(len(all_seqs_ext), -1, dtype=np.int64)
        crop_view_of[syn_start + 0] = N_base
        crop_view_of[g_natA] = N_base + 1

        N_tot = len(all_seqs_ext)
        slot_of_global = np.arange(N_tot, dtype=np.int64)
        tok_cpu = torch.randn(N_tot, 16, base.D_TOK, dtype=torch.float16)
        mask_cpu = torch.ones(N_tot, 16, dtype=torch.bool)
        emb_cpu = torch.randn(N_tot, base.D_EMB, dtype=torch.float32)
        net_teacher = base.PerTokenDetector(d_in=base.D_TOK, d_global=base.D_EMB, d_model=32, n_heads=2, dropout=0.1)

        ap = v27.build_argparser()
        args = ap.parse_args([
            "--no-oob-val-mmseqs-filter",
            "--stage-b-crossfit",
            "--matched-family-drop-colliding-syn",
            "--oob-epochs", "1",
            "--train-batch-size", "16",
            "--crop-jitter-prob", "0.35",
            "--device", "cpu",
        ])
        anchor_by_cell = {
            "poet2_homolog": np.array([syn_start + 0, syn_start + 3], dtype=np.int64),
            "dayhoff_3b_homolog": np.array([syn_start + 1], dtype=np.int64),
            "ESM-IF1": np.array([syn_start + 2], dtype=np.int64),
            "zymctrl_fulldist": np.array([syn_start + 4], dtype=np.int64),
            "EvoDiff": np.arange(syn_start + 5, syn_start + 5 + len(syn_uncond), dtype=np.int64),
        }
        eval_parents = {v27.seq_sha256(nat_eval), v27.seq_sha256(nat_w55h)}
        bundle = v27.build_v27_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_cpu,
            union_mask_cpu=mask_cpu,
            emb_u_cpu=emb_cpu,
            slot_of_global=slot_of_global,
            all_seqs=all_seqs_ext,
            nat_tr_global=np.arange(n_nat, dtype=np.int64),
            nat_tr_strata=np.zeros(n_nat, dtype=np.int64),
            anchor_syn_global=syn_tr_idx,
            unselected_partb_tr_by_cell={},
            net_teacher=net_teacher,
            w55_elig_v22={},
            aux_elig_v22=None,
            w55_elig_v27={},
            wave6_elig_v27={},
            aux_elig_v27={"Pre2021_InDist": (aux_all_idx, len(aux_all_idx))},
            crop_view_of=crop_view_of,
            args=args,
            device="cpu",
            seed=42,
            anchor_syn_by_cell=anchor_by_cell,
            matched_family_catalog=cat,
            fold_eval_parent_nat_shas=eval_parents,
        )

        # 1) Zero eval/W5.5-holdout parents in train or OOB!
        tr_slots_set = set(int(x) for x in bundle.v27_pn_slots.tolist())
        oob_nat_set = set(int(x) for x in bundle.oob_val_nat_global.tolist())
        assert g_nat_eval not in tr_slots_set and g_nat_eval not in oob_nat_set, "Fold eval WT parent leaked!"
        assert g_nat_w55h not in tr_slots_set and g_nat_w55h not in oob_nat_set, "W5.5 holdout WT parent leaked!"
        assert g_natB in tr_slots_set and g_natB not in oob_nat_set, "Overlap matched natural should be in train and NOT OOB!"
        assert g_natA in tr_slots_set, "Appended matched natural natA missing from training!"
        assert bundle.n_aux_blocked_eval_parents_v27 == 2
        assert bundle.n_matched_family_nat_v27 == 2 and bundle.n_matched_family_pairs_v27 == 3
        assert bundle.n_dropped_colliding_syn_v27 == 1
        assert (syn_start + 3) not in tr_slots_set, "Colliding syn was not dropped!"
        assert (syn_start + 4) in tr_slots_set, "Clean no_nat ZymCTRL should be KEPT!"

        # 2) Exact 50:50 within-family AND global weight balance (including conserved crop views!)
        w_by_slot: Dict[int, float] = {}
        for sl, wv in zip(bundle.v27_pn_slots.tolist(), bundle.v27_pn_weights.tolist()):
            w_by_slot[int(sl)] = w_by_slot.get(int(sl), 0.0) + float(wv)
        w_synA = w_by_slot[syn_start + 0] + w_by_slot[N_base] + w_by_slot[syn_start + 1]
        w_natA = w_by_slot[g_natA] + w_by_slot[N_base + 1]
        w_synB = w_by_slot[syn_start + 2]
        w_natB = w_by_slot[g_natB]
        assert abs(w_synA - w_natA) < 1e-4, f"Family A weight imbalance: syn={w_synA} vs nat={w_natA}"
        assert abs(w_synB - w_natB) < 1e-4, f"Family B weight imbalance: syn={w_synB} vs nat={w_natB}"
        w_pos_tot = float(np.sum(bundle.v27_pn_weights[bundle.v27_pn_labels > 0.5]))
        w_neg_tot = float(np.sum(bundle.v27_pn_weights[bundle.v27_pn_labels < 0.5]))
        assert abs(w_pos_tot - w_neg_tot) < 1e-3, f"Global pos/neg weight imbalance: {w_pos_tot} vs {w_neg_tot}"

        # 3) Pair-coupled cross-fit: 0 matched pairs split across S0 vs S1!
        assert bundle.v27_pn_half_ids is not None
        assert bundle.crossfit_split_stats["joint"]["n_paired_split"] == 0
        half_by_slot = {int(sl): int(h) for sl, h in zip(bundle.v27_pn_slots.tolist(), bundle.v27_pn_half_ids.tolist())}
        assert half_by_slot[syn_start + 0] == half_by_slot[g_natA] == half_by_slot[syn_start + 1]
        assert half_by_slot[syn_start + 2] == half_by_slot[g_natB]

        # Verify multi-stratum background protection: even when 100% of matched naturals are Pre2021_InDist,
        # DarkMatter_Metagenomic (stratum 0) keeps its target negative share rather than getting scaled down uniformly!
        nat_tr_strata_ms = np.array([0 if i < 6 else 1 for i in range(n_nat)], dtype=np.int64)
        bundle_ms = v27.build_v27_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_cpu,
            union_mask_cpu=mask_cpu,
            emb_u_cpu=emb_cpu,
            slot_of_global=slot_of_global,
            all_seqs=all_seqs_ext,
            nat_tr_global=np.arange(n_nat, dtype=np.int64),
            nat_tr_strata=nat_tr_strata_ms,
            anchor_syn_global=syn_tr_idx,
            unselected_partb_tr_by_cell={},
            net_teacher=net_teacher,
            w55_elig_v22={},
            aux_elig_v22=None,
            w55_elig_v27={},
            wave6_elig_v27={},
            aux_elig_v27={"Pre2021_InDist": (aux_all_idx, len(aux_all_idx))},
            crop_view_of=crop_view_of,
            args=args,
            device="cpu",
            seed=42,
            anchor_syn_by_cell=anchor_by_cell,
            matched_family_catalog=cat,
            fold_eval_parent_nat_shas=eval_parents,
        )
        neg_ms_m = bundle_ms.v27_pn_labels < 0.5
        w_dm_ms = float(np.sum(bundle_ms.v27_pn_weights[neg_ms_m & (bundle_ms.v27_pn_strata == 0)]))
        w_neg_ms = float(np.sum(bundle_ms.v27_pn_weights[neg_ms_m]))
        w_pos_ms = float(np.sum(bundle_ms.v27_pn_weights[~neg_ms_m]))
        assert abs(w_pos_ms - w_neg_ms) < 1e-3, f"Multi-stratum global pos/neg imbalance: {w_pos_ms} vs {w_neg_ms}"
        # With 6 DarkMatter out of 25 bg naturals (~24% baseline), DarkMatter must stay >= 18% (not crushed by uniform scaling!)
        assert (w_dm_ms / w_neg_ms) >= 0.18, f"DarkMatter stratum weight crushed to {100.0 * w_dm_ms / w_neg_ms:.1f}%"

        # Verify template sibling lookup in catalog (ctx template maps to all its sibling nat SHAs)
        assert ("ctx", "t0") in cat.tmpl_to_nat_shas and len(cat.tmpl_to_nat_shas[("ctx", "t0")]) >= 3

        # 4) Cross-class <25%-ID OOB filter: drops oob_nat hitting train_syn AND oob_syn hitting train_nat!
        try:
            mm_bin = v27.find_mmseqs_binary(None)
        except FileNotFoundError:
            mm_bin = None
        if mm_bin is not None:
            s_fam1 = _rand_seq(rng, 100)
            s_fam2 = _rand_seq(rng, 100)
            # Mutate 20% of positions -> ~80%-ID homologs across classes
            def _mut(s, frac=0.20):
                arr = list(s)
                for idx_m in range(0, len(arr), int(round(1.0 / frac))):
                    arr[idx_m] = "A" if arr[idx_m] != "A" else "G"
                return "".join(arr)

            tr_nat_s = [s_fam2] + [_rand_seq(rng, 100) for _ in range(10)]
            tr_syn_s = [s_fam1] + [_rand_seq(rng, 100) for _ in range(10)]
            oob_nat_s = [_mut(s_fam1)] + [_rand_seq(rng, 100) for _ in range(9)]  # idx 0 hits train_syn!
            oob_syn_s = [_mut(s_fam2)] + [_rand_seq(rng, 100) for _ in range(9)]  # idx 0 hits train_nat!
            seq_pool = tr_nat_s + tr_syn_s + oob_nat_s + oob_syn_s
            g_tr_n = np.arange(0, len(tr_nat_s), dtype=np.int64)
            g_tr_s = np.arange(len(tr_nat_s), len(tr_nat_s) + len(tr_syn_s), dtype=np.int64)
            g_ob_n = np.arange(len(tr_nat_s) + len(tr_syn_s), len(tr_nat_s) + len(tr_syn_s) + len(oob_nat_s), dtype=np.int64)
            g_ob_s = np.arange(len(tr_nat_s) + len(tr_syn_s) + len(oob_nat_s), len(seq_pool), dtype=np.int64)
            f_on, _, f_os, _, _, st_oob = v27.filter_oob_val_identity_25(
                g_ob_n, np.zeros(len(g_ob_n), dtype=np.int64),
                g_ob_s, np.zeros(len(g_ob_s), dtype=np.int32), np.zeros(len(g_ob_s), dtype=bool),
                g_tr_n, g_tr_s, seq_pool, threads=2, mmseqs_bin=mm_bin,
            )
            assert int(g_ob_n[0]) not in set(f_on.tolist()), "OOB nat hitting train_syn >=25%-ID was NOT dropped!"
            assert int(g_ob_s[0]) not in set(f_os.tolist()), "OOB syn hitting train_nat >=25%-ID was NOT dropped!"
            assert st_oob["oob_nat_dropped_vs_syn"] >= 1 and st_oob["oob_syn_dropped_vs_nat"] >= 1

    print("[PASS] Matched-family fold safety, exact 50:50 within-family weights (incl. crops), pair-coupled cross-fit & cross-class <25%-ID OOB filter verified")


def test_end_to_end_stage_a_ablate_l12_and_full_stage_b_predict() -> None:
    """Full synthetic integration test covering BOTH:
      (A) `--skip-lora --ablate-l12` + Mini-LOAO + Section 3b + W5.5 clean columns
      (B) Full Stage-B LoRA (`--use-l12 --lora-arms qkv,ffn --lora-epochs 2`) + all-epoch WiSE + `--predict-fasta`!
    """
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    tiny_esm, alphabet = _make_tiny_esm2_1280(num_layers=6, seed=71)
    loader = lambda: (copy.deepcopy(tiny_esm), alphabet)

    rng = np.random.RandomState(2026)
    with tempfile.TemporaryDirectory(prefix="test_v27_e2e_") as td_s:
        td = Path(td_s)

        # Build miniature 4-stratum natural FASTA (40 seqs) + 4-stratum aux naturals (40 seqs)
        nat_fa = td / "nat_12k.fasta"
        aux_fa = td / "aux_v26.fasta"
        strata_names = list(v27.V27_AUX_NAT_STRATA_ORDER)
        with nat_fa.open("w") as f:
            for si, st in enumerate(strata_names):
                for k in range(10):
                    f.write(f">nat_{si}_{k} stratum={st}\n{_rand_seq(rng, 68)}\n")
        with aux_fa.open("w") as f:
            for si, st in enumerate(strata_names):
                for k in range(10):
                    f.write(f">aux_{si}_{k} stratum={st}\n{_rand_seq(rng, 68)}\n")

        # Build miniature Wave-5 & Wave-5.5 & Wave-6 dirs using 4 real cell specs across 2 arches
        w5_dir = td / "w5"
        w55_dir = td / "w55"
        w6_dir = td / "w6"
        for d in (w5_dir, w55_dir, w6_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Monkeypatch `base.load_pertoken_benchmark_sequences` & `base.filter_wave3_near_nat_90` cleanly for synthetic test
        from grand_pooled_benchmark import CellSpec
        fake_specs = [
            CellSpec("EvoDiff", "w1", str(td), "EvoDiff", "Diffusion", "uncond", True),
            CellSpec("poet2_fulldist", "w5", str(td), "PoET-2", "AR", "uncond", True),
            CellSpec("poet2_homolog", "w4", str(td), "PoET-2", "AR", "homolog", True),
            CellSpec("ESM-IF1", "w1", str(td), "ESM-IF1", "InvFold", "structure", True),
        ]
        fake_cells = {
            sp.name: base.CellSeqData(spec=sp, seqs=[_rand_seq(rng, 68) for _ in range(20)])
            for sp in fake_specs
        }
        nat_seqs, nat_strata = [], []
        for hdr, seq in base.parse_fasta(nat_fa):
            nat_seqs.append(seq)
            nat_strata.append(hdr.split("stratum=")[1].split()[0])
        st_idx = {st: np.array([i for i, s in enumerate(nat_strata) if s == st], dtype=np.int64) for st in strata_names}
        fake_nat = base.NatSeqData(seqs=nat_seqs, strata=nat_strata, stratum_indices=st_idx)

        # Write matching W5.5 and W6 FASTAs
        for fname, cname, _cap in base.WAVE55_AUX_SPECS:
            if cname in fake_cells:
                with (w55_dir / fname).open("w") as f:
                    for k in range(16):
                        f.write(f">{cname}_w55_{k} ctx=g{k % 4}\n{_rand_seq(rng, 68)}\n")
        for cname in ("EvoDiff", "poet2_fulldist"):
            with (w6_dir / f"w6_{cname}.fasta").open("w") as f:
                for k in range(14):
                    f.write(f">{cname}_w6_{k}\n{_rand_seq(rng, 68)}\n")

        orig_load = base.load_pertoken_benchmark_sequences
        orig_filt = base.filter_wave3_near_nat_90
        base.load_pertoken_benchmark_sequences = lambda *a, **kw: (copy.deepcopy(fake_cells), copy.deepcopy(fake_nat))
        base.filter_wave3_near_nat_90 = lambda *a, **kw: 0
        try:
            # (A) Stage-A-only + L12 ablation + Mini-LOAO
            ap = v27.build_argparser()
            args_a = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--skip-lora", "--ablate-l12",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "3", "--oob-epochs", "2", "--stage-a-seeds", "2",
                "--n-pcs-l12", "8", "--l12-k-basis", "48",
                "--crop-jitter-prob", "0.0",
                "--mini-loao-archs", "PoET-2,EvoDiff",
                "--skip-final-prod",
                "--device", dev,
                "--raw-cache-dir", str(td / "rc_a"),
                "--checkpoint-out", str(td / "ckpt_a.pt"),
                "--fold-checkpoints-out", str(td / "folds_a.pt"),
                "--oof-out", str(td / "oof_a.tsv"),
                "--w55-stress-out", str(td / "w55_a.tsv"),
                "--report-out", str(td / "rep_a.txt"),
            ])
            res_a = v27.run_v27_pipeline(args_a, esm_loader_fn=loader)
            assert "v27_head16_152d_ens" in res_a["res_b"]
            assert "v27_head16_186d_ens" in res_a["res_b"]
            assert "PoET-2" in res_a["mini_loao"] and "EvoDiff" in res_a["mini_loao"]
            assert "w55_clean_pauc2" in res_a["mini_loao"]["PoET-2"]["v27_head16_186d_ens"]
            assert np.isfinite(res_a["mini_loao"]["PoET-2"]["v27_head16_186d_ens"]["w55_clean_pauc2"])
            assert "v22_posneg_scr" not in res_a["mini_loao"]["PoET-2"]
            assert (td / "ckpt_a.pt").is_file() and (td / "oof_a.tsv").is_file() and (td / "w55_a.tsv").is_file()
            w55_hdr = (td / "w55_a.tsv").read_text().splitlines()[0]
            assert "is_clean_lt25_cov80" in w55_hdr and "ens_logit_v27_head16_186d_ens" in w55_hdr
            rep_a_txt = (td / "rep_a.txt").read_text()
            assert "PRIMARY = CB pAUC@2%" in rep_a_txt and "PRIMARY = Cln pAUC@2%" in rep_a_txt
            assert "4a. HEADLINE HARD-EVADER MINI-LOAO PART-B" in rep_a_txt
            assert "4b. HARD-EVADER MINI-LOAO CLEAN W5.5 <25%-ID" in rep_a_txt
            assert "2-Arch Mean" in rep_a_txt

            # (B) Full Stage-B LoRA (`--use-l12`) + all-epoch WiSE + `--predict-fasta` sliding-window inference!
            args_b = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--use-l12", "--lora-arms", "qkv,ffn",
                "--lora-start-layer", "3", "--lora-end-layer", "6", "--lora-r", "4", "--lora-alpha", "4.0",
                "--lora-epochs", "2", "--lora-micro-batch", "8", "--train-batch-size", "16",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "3", "--oob-epochs", "2", "--head-warmup-epochs", "2", "--stage-a-seeds", "2",
                "--n-pcs-l12", "8", "--l12-k-basis", "48", "--proj-adapter-r", "4",
                "--crop-jitter-prob", "0.0",
                "--skip-loao", "--skip-final-prod", "--save-raw-cache",
                "--device", dev,
                "--raw-cache-dir", str(td / "rc_b"),
                "--checkpoint-out", str(td / "ckpt_b.pt"),
                "--fold-checkpoints-out", str(td / "folds_b.pt"),
                "--oof-out", str(td / "oof_b.tsv"),
                "--w55-stress-out", str(td / "w55_b.tsv"),
                "--report-out", str(td / "rep_b.txt"),
            ])
            res_b = v27.run_v27_pipeline(args_b, esm_loader_fn=loader)
            assert "v27_lora_r4_qkv_bestwise" in res_b["res_b"]
            assert "v27_lora_r4_qkv_ffn_bestwise" in res_b["res_b"]
            assert "v27_ens_head_lora" in res_b["res_b"]
            assert len(res_b["epoch_curve"]) == 4  # 2 arms x 2 epochs
            rep_b_txt = (td / "rep_b.txt").read_text(encoding="utf-8")
            assert "1c. LORA SINGULAR-VALUE SPECTRUM" in rep_b_txt
            assert "caps=v2.7_decoupled_grad(uncapped)" in rep_b_txt

            # Verify sliding-window `--predict-fasta` on BOTH a 186d LoRA/WiSE ckpt AND the hybrid `ens_head_lora` ckpt!
            q_fa = td / "query.fasta"
            q_fa.write_text(f">short_seq\n{_rand_seq(rng, 90)}\n>long_multidomain\n{_rand_seq(rng, 700)}\n")
            for ck_p in (td / "ckpt_b_v27_lora_r4_qkv_ffn_bestwise.pt", td / "ckpt_b_ens_head_lora.pt"):
                assert ck_p.is_file(), f"Missing saved checkpoint {ck_p}"
                rows = v27.score_fasta_with_v27_checkpoint(
                    ck_p, q_fa, out_tsv=td / f"{ck_p.stem}_pred.tsv",
                    device=dev, batch_size=4, esm_loader_fn=loader,
                )
                assert len(rows) == 2 and rows[0]["n_windows"] == 1 and rows[1]["n_windows"] >= 2
                assert all(np.isfinite(r["logit"]) for r in rows)

            # (C) Reuse raw cache + `--include-legacy-scalars` + `--stage-b-init-from-head16` + predict-fasta!
            args_c = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--use-l12", "--include-legacy-scalars", "--stage-b-init-from-head16",
                "--lora-arms", "ffn",
                "--lora-start-layer", "3", "--lora-end-layer", "6", "--lora-r", "4", "--lora-alpha", "4.0",
                "--lora-epochs", "1", "--lora-micro-batch", "8", "--train-batch-size", "16",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "3", "--oob-epochs", "2", "--stage-a-seeds", "2",
                "--n-pcs-l12", "8", "--l12-k-basis", "48", "--proj-adapter-r", "4",
                "--crop-jitter-prob", "0.0",
                "--skip-loao", "--skip-final-prod", "--reuse-raw-cache",
                "--device", dev,
                "--raw-cache-dir", str(td / "rc_b"),
                "--checkpoint-out", str(td / "ckpt_c.pt"),
                "--fold-checkpoints-out", str(td / "folds_c.pt"),
                "--oof-out", str(td / "oof_c.tsv"),
                "--w55-stress-out", str(td / "w55_c.tsv"),
                "--report-out", str(td / "rep_c.txt"),
            ])
            res_c = v27.run_v27_pipeline(args_c, esm_loader_fn=loader)
            rep_c_txt = (td / "rep_c.txt").read_text(encoding="utf-8")
            assert "192d(L12+L24+L33+6sc)" in rep_c_txt and "init=head3_best" in rep_c_txt and "scalars=all6" in rep_c_txt
            ck_c = torch.load(td / "ckpt_c_ens_head_lora.pt", map_location="cpu", weights_only=False)
            assert ck_c["include_legacy_scalars"] is True and ck_c["legacy_scalar_mode"] == "all6" and ck_c["d_tok"] == 168
            rows_c = v27.score_fasta_with_v27_checkpoint(
                td / "ckpt_c_ens_head_lora.pt", q_fa, out_tsv=td / "ckpt_c_pred.tsv",
                device=dev, batch_size=4, esm_loader_fn=loader,
            )
            assert len(rows_c) == 2 and all(np.isfinite(r["logit"]) for r in rows_c)

            # (D) Reuse raw cache + `--legacy-scalar-mode logit2` (188d) + `--use-all-aux-nat`
            #     + `--stage-b-crossfit` + `--stage-b-tau-mode frozen` + predict-fasta on cross-fit LoRA ckpt!
            args_d = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--use-l12", "--legacy-scalar-mode", "logit2", "--use-all-aux-nat",
                "--stage-b-crossfit", "--stage-b-tau-mode", "frozen",
                "--lora-arms", "ffn",
                "--lora-start-layer", "3", "--lora-end-layer", "6", "--lora-r", "4", "--lora-alpha", "4.0",
                "--lora-epochs", "2", "--lora-micro-batch", "8", "--train-batch-size", "16",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "3", "--oob-epochs", "2", "--stage-a-seeds", "2",
                "--n-pcs-l12", "8", "--l12-k-basis", "48", "--proj-adapter-r", "4",
                "--crop-jitter-prob", "0.0",
                "--skip-loao", "--skip-final-prod", "--reuse-raw-cache",
                "--device", dev,
                "--raw-cache-dir", str(td / "rc_b"),
                "--checkpoint-out", str(td / "ckpt_d.pt"),
                "--fold-checkpoints-out", str(td / "folds_d.pt"),
                "--oof-out", str(td / "oof_d.tsv"),
                "--w55-stress-out", str(td / "w55_d.tsv"),
                "--report-out", str(td / "rep_d.txt"),
            ])
            res_d = v27.run_v27_pipeline(args_d, esm_loader_fn=loader)
            rep_d_txt = (td / "rep_d.txt").read_text(encoding="utf-8")
            assert "188d(L12+L24+L33+2sc)" in rep_d_txt and "init=crossfit_2x2ens" in rep_d_txt and "scalars=logit2" in rep_d_txt
            # Verify frozen tau locked tau_syn == tau_nat across all epochs (zero upward ratchet!)
            ec_d = res_d["epoch_curve"]
            assert len(ec_d) == 2
            assert abs(ec_d[0]["eff_syn_tau"] - ec_d[0]["eff_nat_tau"]) < 1e-5
            assert abs(ec_d[1]["eff_syn_tau"] - ec_d[0]["eff_syn_tau"]) < 1e-5
            for ck_d_p in (td / "ckpt_d_v27_lora_r4_qkv_ffn_bestwise.pt", td / "ckpt_d_ens_head_lora.pt"):
                ck_d = torch.load(ck_d_p, map_location="cpu", weights_only=False)
                assert ck_d["legacy_scalar_mode"] == "logit2" and ck_d["d_tok"] == 164
                rows_d = v27.score_fasta_with_v27_checkpoint(
                    ck_d_p, q_fa, out_tsv=td / f"{ck_d_p.stem}_pred.tsv",
                    device=dev, batch_size=4, esm_loader_fn=loader,
                )
                assert len(rows_d) == 2 and all(np.isfinite(r["logit"]) for r in rows_d)

            # (E) Stage-A-only + logit2 + fold-safe matched-family negatives + aux_v26 strict exclusions!
            mf_nat_fa_e = td / "mf_nat_e.fasta"
            mf_pairs_e = td / "mf_pairs_e.tsv"
            aux_excl_e = td / "aux_excl_e.tsv"
            aux_excl_e.write_text("aux26_id\treason\tfident\thit_ref_id\naux_0_0\thits_nat12k_ge25\t0.2700\tNat0\n", encoding="utf-8")
            mf_hdr_e = (
                "wave\tcell\tconditioning\tsyn_fasta\tsyn_idx\tsyn_header\tsyn_seq_sha256\tsyn_len\t"
                "template_kind\ttemplate_id\tis_w55_holdout\tis_train_excluded\thits_syn_nat12k_ge25\t"
                "max_id_syn_nat12k\tnat_id\tnat_source\tnat_stratum\tnat_seq_sha256\tnat_len\tsyn_nat_fident\t"
                "hits_nat12k_ge25\tmax_id_nat12k\thit_nat12k_id\thits_viral_ge25\thits_w55_holdout_ge25\t"
                "in_aux26_ge25\tmax_id_aux26\tclean_all_folds_pair\tn_train_syns_sharing_nat\trecommended_syn_weight\n"
            )
            mf_fa_lines, mf_row_lines = [], [mf_hdr_e]
            for idx_m, s_m in enumerate(fake_cells["poet2_homolog"].seqs):
                n_seq_m = _rand_seq(rng, 68)
                mf_fa_lines.append(f">MatchedNatV27_{idx_m + 1:05d} stratum=Pre2021_InDist acc=M{idx_m}\n{n_seq_m}\n")
                mf_row_lines.append(
                    f"w4\tpoet2_homolog\thomolog\tf.fa\t{idx_m}\th\t{v27.seq_sha256(s_m)}\t{len(s_m)}\t"
                    f"ctx\tt{idx_m}\t0\t0\t0\t0.0000\tM{idx_m}\tsrc\tPre2021_InDist\t{v27.seq_sha256(n_seq_m)}\t"
                    f"{len(n_seq_m)}\t0.5500\t0\t0.0000\t\t0\t0\t0\t0.0000\t1\t1\t1.0000\n"
                )
            mf_nat_fa_e.write_text("".join(mf_fa_lines), encoding="utf-8")
            mf_pairs_e.write_text("".join(mf_row_lines), encoding="utf-8")

            args_e = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--aux-v26-strict-excl-tsv", str(aux_excl_e),
                "--matched-family-pairs-tsv", str(mf_pairs_e),
                "--matched-family-nat-fasta", str(mf_nat_fa_e),
                "--matched-family-drop-colliding-syn",
                "--paired-training-mode", "hybrid",
                "--paired-loss-weight", "0.50",
                "--paired-margin", "2.5",
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--skip-lora", "--use-l12", "--legacy-scalar-mode", "logit2", "--run-version", "v3",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "3", "--oob-epochs", "2", "--stage-a-seeds", "2",
                "--n-pcs-l12", "8", "--l12-k-basis", "48",
                "--crop-jitter-prob", "0.0",
                "--skip-loao", "--skip-final-prod",
                "--device", dev,
                "--raw-cache-dir", str(td / "rc_e"),
                "--checkpoint-out", str(td / "ckpt_e.pt"),
                "--fold-checkpoints-out", str(td / "folds_e.pt"),
                "--oof-out", str(td / "oof_e.tsv"),
                "--w55-stress-out", str(td / "w55_e.tsv"),
                "--report-out", str(td / "rep_e.txt"),
            ])
            res_e = v27.run_v27_pipeline(args_e, esm_loader_fn=loader)
            rep_e_txt = (td / "rep_e.txt").read_text(encoding="utf-8")
            assert "PER-TOKEN DETECTOR V3 REPORT" in rep_e_txt
            assert "mf_nat=" in rep_e_txt and "STAGE-A ONLY" in rep_e_txt and "scalars=logit2" in rep_e_txt
            assert "paired=hybrid(" in rep_e_txt
            assert "v27_head16_ens" in res_e["res_b"]
            assert "v27_head16_152d_ens" not in res_e["res_b"], "--skip-lora --use-l12 should not silently force ablate_l12!"
            rows_e = v27.score_fasta_with_v27_checkpoint(
                td / "ckpt_e_head16_ens.pt", q_fa, out_tsv=td / "ckpt_e_pred.tsv",
                device=dev, batch_size=4, esm_loader_fn=loader,
            )
            assert len(rows_e) == 2 and all(np.isfinite(r["logit"]) for r in rows_e)
        finally:
            base.load_pertoken_benchmark_sequences = orig_load
            base.filter_wave3_near_nat_90 = orig_filt

    print("[PASS] End-to-end v2.7 integration: Stage-A-only L12 ablation + Mini-LOAO + full 186d Stage-B LoRA/WiSE + sliding-window inference")


def test_paired_training_cobatching_weights_and_loss() -> None:
    """Verify shift-invariant pairwise margin loss, exact epoch weight conservation under
    shared naturals + all 4 asymmetric crop cases (Stage A & Stage B samplers), `hybrid` vs
    `matched_syn_only` modes, and Stage-A paired head convergence on family-confounded data.
    """
    # 1. Pairwise margin loss shift-invariance & monotonicity
    sp = torch.tensor([0.5, 2.0, -1.0], dtype=torch.float32, requires_grad=True)
    sn = torch.tensor([-0.2, 1.5, 1.0], dtype=torch.float32, requires_grad=True)
    wp = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32)
    l0 = hd27.compute_v27_paired_margin_loss(sp, sn, pair_weights=wp, paired_margin=2.5, paired_beta=1.5)
    l_shift = hd27.compute_v27_paired_margin_loss(sp + 7.3, sn + 7.3, pair_weights=wp, paired_margin=2.5, paired_beta=1.5)
    assert abs(float(l0.item()) - float(l_shift.item())) < 1e-5, "Pairwise margin loss must be shift-invariant!"
    l0.backward()
    assert sp.grad is not None and sn.grad is not None
    assert bool((sp.grad < 0).all().item()) and bool((sn.grad > 0).all().item())
    assert float((sp.grad + sn.grad).abs().max().item()) < 1e-6, "Pairwise gradients must sum to 0 per pair!"

    # 2. Exact weight conservation across all 4 asymmetric crop cases + shared naturals + both samplers
    rng = np.random.RandomState(2026)
    with tempfile.TemporaryDirectory(prefix="test_v27_paired_") as td_s:
        td = Path(td_s)
        n_nat = 12
        n_aux = 16
        nat_seqs = [_rand_seq(rng, 70) for _ in range(n_nat)]
        aux_seqs = [_rand_seq(rng, 70) for _ in range(n_aux)]
        # 5 synthetics:
        #   syn0, syn1 -> share natA (natA HAS crop, syn0 HAS crop, syn1 NO crop -> Case A + Case C!)
        #   syn2       -> natB (natB NO crop, syn2 HAS crop -> Case B!)
        #   syn3       -> natC (neither has crop -> Case D!)
        #   syn4       -> unpaired de-novo synthetic
        syn_seqs = [_rand_seq(rng, 70) for _ in range(5)]
        natA, natB, natC = _rand_seq(rng, 72), _rand_seq(rng, 68), _rand_seq(rng, 74)

        all_seqs = nat_seqs + aux_seqs + syn_seqs + [natA, natB, natC]
        syn_start = n_nat + n_aux
        g_natA, g_natB, g_natC = syn_start + 5, syn_start + 6, syn_start + 7
        N_base = len(all_seqs)
        # Append 3 crop views: syn0 crop (N_base+0), syn2 crop (N_base+1), natA crop (N_base+2)
        all_seqs_ext = all_seqs + [syn_seqs[0][5:-5], syn_seqs[2][5:-5], natA[5:-5]]
        crop_view_of = np.full(len(all_seqs_ext), -1, dtype=np.int64)
        crop_view_of[syn_start + 0] = N_base + 0
        crop_view_of[syn_start + 2] = N_base + 1
        crop_view_of[g_natA] = N_base + 2

        mf_fa = td / "mf_p.fasta"
        mf_fa.write_text(
            f">M1 stratum=Pre2021_InDist acc=A\n{natA}\n"
            f">M2 stratum=Pre2021_InDist acc=B\n{natB}\n"
            f">M3 stratum=DarkMatter_Metagenomic acc=C\n{natC}\n",
            encoding="utf-8",
        )
        hdr = (
            "wave\tcell\tconditioning\tsyn_fasta\tsyn_idx\tsyn_header\tsyn_seq_sha256\tsyn_len\t"
            "template_kind\ttemplate_id\tis_w55_holdout\tis_train_excluded\thits_syn_nat12k_ge25\t"
            "max_id_syn_nat12k\tnat_id\tnat_source\tnat_stratum\tnat_seq_sha256\tnat_len\tsyn_nat_fident\t"
            "hits_nat12k_ge25\tmax_id_nat12k\thit_nat12k_id\thits_viral_ge25\thits_w55_holdout_ge25\t"
            "in_aux26_ge25\tmax_id_aux26\tclean_all_folds_pair\tn_train_syns_sharing_nat\trecommended_syn_weight\n"
        )
        rows = [
            f"w4\tpoet2_homolog\thomolog\tf\t0\th\t{v27.seq_sha256(syn_seqs[0])}\t70\tctx\ta\t0\t0\t0\t0\tA\ts\tPre2021_InDist\t{v27.seq_sha256(natA)}\t72\t0.5\t0\t0\t\t0\t0\t0\t0\t1\t2\t0.5\n",
            f"w4\tEvoDiff\tuncond\tf\t1\th\t{v27.seq_sha256(syn_seqs[1])}\t70\tuncond_mmseqs\ta\t0\t0\t0\t0\tA\ts\tPre2021_InDist\t{v27.seq_sha256(natA)}\t72\t0.4\t0\t0\t\t0\t0\t0\t0\t1\t2\t0.5\n",
            f"w4\tESM-IF1\tstructure\tf\t2\th\t{v27.seq_sha256(syn_seqs[2])}\t70\tpdb\tb\t0\t0\t0\t0\tB\ts\tPre2021_InDist\t{v27.seq_sha256(natB)}\t68\t0.45\t0\t0\t\t0\t0\t0\t0\t1\t1\t1.0\n",
            f"w4\tpoet2_fulldist\tuncond\tf\t3\th\t{v27.seq_sha256(syn_seqs[3])}\t70\tuncond_mmseqs\tc\t0\t0\t0\t0\tC\ts\tDarkMatter_Metagenomic\t{v27.seq_sha256(natC)}\t74\t0.38\t0\t0\t\t0\t0\t0\t0\t1\t1\t1.0\n",
        ]
        pairs_tsv = td / "pairs_p.tsv"
        pairs_tsv.write_text(hdr + "".join(rows), encoding="utf-8")
        cat = v27.load_matched_family_catalog(pairs_tsv, mf_fa)
        assert cat is not None
        cat.nat_sha_to_global[v27.seq_sha256(natA)] = g_natA
        cat.nat_sha_to_global[v27.seq_sha256(natB)] = g_natB
        cat.nat_sha_to_global[v27.seq_sha256(natC)] = g_natC

        N_tot = len(all_seqs_ext)
        tok_cpu = torch.randn(N_tot, 16, base.D_TOK, dtype=torch.float16)
        mask_cpu = torch.ones(N_tot, 16, dtype=torch.bool)
        emb_cpu = torch.randn(N_tot, base.D_EMB, dtype=torch.float32)
        slot_of_global = np.arange(N_tot, dtype=np.int64)
        net_teacher = base.PerTokenDetector(d_in=base.D_TOK, d_global=base.D_EMB, d_model=32, n_heads=2, dropout=0.1).eval()

        syn_tr_idx = np.arange(syn_start, syn_start + 5, dtype=np.int64)
        anchor_by_cell = {
            "poet2_homolog": np.array([syn_start + 0], dtype=np.int64),
            "EvoDiff": np.array([syn_start + 1], dtype=np.int64),
            "ESM-IF1": np.array([syn_start + 2], dtype=np.int64),
            "poet2_fulldist": np.array([syn_start + 3, syn_start + 4], dtype=np.int64),
        }
        aux_dm = np.arange(n_nat, n_nat + 8, dtype=np.int64)
        aux_in = np.arange(n_nat + 8, n_nat + n_aux, dtype=np.int64)

        ap = v27.build_argparser()
        args_hyb = ap.parse_args([
            "--no-oob-val-mmseqs-filter",
            "--oob-val-nat-size", "4",
            "--oob-epochs", "1",
            "--paired-training-mode", "hybrid",
            "--paired-loss-weight", "0.50",
            "--crop-jitter-prob", "0.35",
            "--device", "cpu",
        ])
        b_hyb = v27.build_v27_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
            slot_of_global=slot_of_global, all_seqs=all_seqs_ext,
            nat_tr_global=np.arange(n_nat, dtype=np.int64),
            nat_tr_strata=np.array([0 if i < 6 else 1 for i in range(n_nat)], dtype=np.int64),
            anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
            net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
            w55_elig_v27={}, wave6_elig_v27={},
            aux_elig_v27={"DarkMatter_Metagenomic": (aux_dm, len(aux_dm)), "Pre2021_InDist": (aux_in, len(aux_in))},
            crop_view_of=crop_view_of, args=args_hyb, device="cpu", seed=77,
            anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        )
        assert b_hyb.v27_pn_pairs is not None and b_hyb.v27_pn_pair_neg_weights is not None
        assert b_hyb.n_dropped_unpaired_syn_v27 == 0
        # 4 canonical pairs + 2 crop pairs (syn0_crop->natA_crop, syn2_crop->natB) = 6 view pairs!
        assert len(b_hyb.v27_pn_pairs) == 6, f"Expected 6 view pairs across 4 crop cases, got {len(b_hyb.v27_pn_pairs)}"

        # Check EXACT epoch weight conservation for Stage-A paired sampler AND Stage-B length-bucketed sampler!
        N_v = len(b_hyb.v27_pn_slots)
        for sampler_name, batches in [
            ("StageA", hd27.build_paired_epoch_batches(N_v, b_hyb.v27_pn_pairs, b_hyb.v27_pn_pair_neg_weights, b_hyb.v27_pn_weights, batch_size=8, rng=np.random.RandomState(3))),
            ("StageB", hd27.build_paired_length_bucketed_microbatches(N_v, b_hyb.v27_pn_pairs, b_hyb.v27_pn_pair_neg_weights, b_hyb.v27_pn_weights, seq_lens=np.array([len(all_seqs_ext[int(s)]) for s in b_hyb.v27_pn_slots]), micro_batch_size=8, rng=np.random.RandomState(5))),
        ]:
            acc_w = np.zeros(N_v, dtype=np.float64)
            seen_pairs = 0
            for sel_b, bw_b, m_b, wp_b in batches:
                assert len(sel_b) == len(bw_b) and len(wp_b) == m_b
                if m_b > 0:
                    # First m_b must be positives, next m_b must be negatives!
                    assert bool(np.all(b_hyb.v27_pn_labels[sel_b[:m_b]] > 0.5))
                    assert bool(np.all(b_hyb.v27_pn_labels[sel_b[m_b : 2 * m_b]] < 0.5))
                    seen_pairs += m_b
                np.add.at(acc_w, sel_b, bw_b.astype(np.float64))
            assert seen_pairs == len(b_hyb.v27_pn_pairs), f"{sampler_name}: missed pairs ({seen_pairs} vs {len(b_hyb.v27_pn_pairs)})"
            max_err = float(np.max(np.abs(acc_w - b_hyb.v27_pn_weights.astype(np.float64))))
            assert max_err < 1e-4, f"{sampler_name} weight conservation violated: max_err={max_err}"

        # 3. Verify `matched_syn_only` drops unpaired synthetic while preserving >=20% background negative weight!
        args_only = ap.parse_args([
            "--no-oob-val-mmseqs-filter",
            "--oob-val-nat-size", "4",
            "--oob-epochs", "1",
            "--paired-training-mode", "matched_syn_only",
            "--paired-loss-weight", "0.50",
            "--crop-jitter-prob", "0.35",
            "--device", "cpu",
        ])
        b_only = v27.build_v27_expanded_posneg_and_oob_split(
            union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
            slot_of_global=slot_of_global, all_seqs=all_seqs_ext,
            nat_tr_global=np.arange(n_nat, dtype=np.int64),
            nat_tr_strata=np.array([0 if i < 6 else 1 for i in range(n_nat)], dtype=np.int64),
            anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
            net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
            w55_elig_v27={}, wave6_elig_v27={},
            aux_elig_v27={"DarkMatter_Metagenomic": (aux_dm, len(aux_dm)), "Pre2021_InDist": (aux_in, len(aux_in))},
            crop_view_of=crop_view_of, args=args_only, device="cpu", seed=77,
            anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        )
        assert b_only.n_dropped_unpaired_syn_v27 == 1
        assert (syn_start + 4) not in set(int(x) for x in b_only.v27_pn_slots.tolist())
        neg_m_o = b_only.v27_pn_labels < 0.5
        w_dm_o = float(np.sum(b_only.v27_pn_weights[neg_m_o & (b_only.v27_pn_strata == 0)]))
        w_neg_o = float(np.sum(b_only.v27_pn_weights[neg_m_o]))
        assert w_dm_o > 0.10 * w_neg_o, f"matched_syn_only crushed background DarkMatter weight: {w_dm_o}/{w_neg_o}"

    # 4. Stage-A paired head convergence on family-confounded synthetic toy dataset
    torch.manual_seed(31)
    n_fam = 32
    fam_sig = torch.randn(n_fam, 1, 152) * 1.5
    syn_sig = torch.zeros(1, 1, 152)
    syn_sig[0, 0, :8] = 1.4
    x_pos = fam_sig.expand(n_fam, 20, 152) + syn_sig + 0.3 * torch.randn(n_fam, 20, 152)
    x_neg = fam_sig.expand(n_fam, 20, 152) + 0.3 * torch.randn(n_fam, 20, 152)
    tok_p = torch.cat([x_pos, x_neg], dim=0).half()
    msk_p = torch.ones(2 * n_fam, 20, dtype=torch.bool)
    y_p = np.r_[np.ones(n_fam, dtype=np.float32), np.zeros(n_fam, dtype=np.float32)]
    pairs_p = np.stack([np.arange(n_fam), np.arange(n_fam, 2 * n_fam)], axis=1).astype(np.int64)
    net_p, _ = hd27.train_v27_clean_head(
        tok_p, msk_p, y_p, train_slots=np.arange(2 * n_fam),
        pair_edges=pairs_p, paired_co_batch=True, paired_loss_weight=0.50, paired_margin=2.5,
        epochs=6, batch_size=16, select_mode="last", device="cpu", seed=31,
    )
    preds_p = hd27.predict_v27_clean_head(net_p, tok_p, msk_p, slots=np.arange(2 * n_fam), device="cpu")
    margin_mean = float(np.mean(preds_p[:n_fam] - preds_p[n_fam:]))
    assert margin_mean > 1.5, f"Paired Stage-A head failed to separate within-family pairs (mean margin={margin_mean:.2f})"
    print(f"[PASS] Paired training (shift-invariance, Stage-A/B exact weight conservation across 4 crop cases, hybrid vs matched_syn_only, margin={margin_mean:+.2f})")


def test_v3_bg_decoupled_uncond_censor_guard_and_cobatch_zero_weight() -> None:
    """Verify the three v3 head-audit fixes:
      1. `load_matched_family_catalog` NEVER flags `conditioning == 'uncond'` in `colliding_syn_shas`;
         and with `--matched-family-drop-colliding-syn` OFF (v3 default), colliding synthetics stay as
         unpaired positives while colliding/eval-parent/W5.5-holdout naturals stay 100% excluded.
      2. `--matched-family-bg-mode decoupled` (default) allocates exact target shares
         (`DarkMatter=0.45, Pre2021=0.21, Post2021=0.17, Excised=0.17`, or CLI override) to unpaired
         background negatives without subtracting `mf_s`, preserving 50:50 within-family & global balance
         (while legacy `subtract_mf` reproduces the Pre2021/DarkMatter drain).
      3. Co-batched `hybrid` Stage-A training with `paired_loss_weight=0.0, paired_margin=1.5` runs cleanly.
    """
    rng = np.random.RandomState(20261129)
    strata_names = list(v27.V27_AUX_NAT_STRATA_ORDER)
    assert strata_names == ["DarkMatter_Metagenomic", "Pre2021_InDist", "Post2021_Temporal", "Excised_Domains"]

    # Validate parse_bg_stratum_shares error handling
    for bad in ("BadStratum:0.5", "DarkMatter_Metagenomic:0", "DarkMatter_Metagenomic:-0.1", "NoColon"):
        try:
            v27.parse_bg_stratum_shares(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory(prefix="test_v3_fixes_") as td_s:
        td = Path(td_s)
        # 4 strata x 10 training naturals + 4 strata x 12 aux naturals
        nat_tr_seqs = [_rand_seq(rng, 70) for _ in range(40)]
        nat_tr_strata = np.array([si for si in range(4) for _ in range(10)], dtype=np.int64)
        aux_by_st = {st: [_rand_seq(rng, 70) for _ in range(12)] for st in strata_names}

        # Heavy matched-family naturals concentrated in Pre2021_InDist (6) and DarkMatter_Metagenomic (2), 0 in Post/Excised
        mf_nat_pre = [_rand_seq(rng, 72) for _ in range(6)]
        mf_nat_dm = [_rand_seq(rng, 72) for _ in range(2)]
        nat_eval_blk = _rand_seq(rng, 72)
        nat_w55h_blk = _rand_seq(rng, 72)

        # Paired synthetics (1:1 to mf_nat_pre + mf_nat_dm) + colliding conditioned + colliding uncond + unpaired de-novo
        syn_paired_pre = [_rand_seq(rng, 70) for _ in range(6)]
        syn_paired_dm = [_rand_seq(rng, 70) for _ in range(2)]
        syn_col_cond = _rand_seq(rng, 70)
        syn_col_uncond = _rand_seq(rng, 70)
        syn_eval_blk = _rand_seq(rng, 70)
        syn_w55h_blk = _rand_seq(rng, 70)
        syn_unpaired = [_rand_seq(rng, 70) for _ in range(10)]

        mf_fa = td / "mf_v3.fasta"
        fa_lines = []
        for i, s in enumerate(mf_nat_pre):
            fa_lines.append(f">MF_PRE_{i} stratum=Pre2021_InDist\n{s}\n")
        for i, s in enumerate(mf_nat_dm):
            fa_lines.append(f">MF_DM_{i} stratum=DarkMatter_Metagenomic\n{s}\n")
        fa_lines.append(f">MF_EVAL stratum=Pre2021_InDist\n{nat_eval_blk}\n")
        fa_lines.append(f">MF_W55H stratum=Pre2021_InDist\n{nat_w55h_blk}\n")
        mf_fa.write_text("".join(fa_lines), encoding="utf-8")

        hdr = (
            "wave\tcell\tconditioning\tsyn_fasta\tsyn_idx\tsyn_header\tsyn_seq_sha256\tsyn_len\t"
            "template_kind\ttemplate_id\tis_w55_holdout\tis_train_excluded\thits_syn_nat12k_ge25\t"
            "max_id_syn_nat12k\tnat_id\tnat_source\tnat_stratum\tnat_seq_sha256\tnat_len\tsyn_nat_fident\t"
            "hits_nat12k_ge25\tmax_id_nat12k\thit_nat12k_id\thits_viral_ge25\thits_w55_holdout_ge25\t"
            "in_aux26_ge25\tmax_id_aux26\tclean_all_folds_pair\tn_train_syns_sharing_nat\trecommended_syn_weight\n"
        )
        def _row(cell, cond, s, n, st="Pre2021_InDist", is_w55h=0, h_s12=0, h_n12=0, clean=1):
            ssha = v27.seq_sha256(s)
            nsha = v27.seq_sha256(n) if n else ""
            return (
                f"w7\t{cell}\t{cond}\tf.fa\t0\th\t{ssha}\t{len(s)}\tctx\tt0\t"
                f"{is_w55h}\t0\t{h_s12}\t0.0\tN\tsrc\t{st}\t{nsha}\t{len(n)}\t0.50\t"
                f"{h_n12}\t0.0\t\t0\t0\t0\t0.0\t{clean}\t1\t1.0\n"
            )

        rows = [hdr]
        for s, n in zip(syn_paired_pre, mf_nat_pre):
            rows.append(_row("poet2_homolog", "homolog", s, n, st="Pre2021_InDist", clean=1))
        for s, n in zip(syn_paired_dm, mf_nat_dm):
            rows.append(_row("EvoDiff", "uncond", s, n, st="DarkMatter_Metagenomic", clean=1))
        # Colliding conditioned synthetic vs colliding unconditional synthetic (e.g. dplm2_650m_uncond hitting nat12k)
        rows.append(_row("poet2_homolog", "homolog", syn_col_cond, nat_eval_blk, h_s12=1, h_n12=1, clean=0))
        rows.append(_row("dplm2_650m_uncond", "uncond", syn_col_uncond, nat_eval_blk, h_s12=1, h_n12=1, clean=0))
        # Eval-parent & W5.5-holdout pairs
        rows.append(_row("poet2_homolog", "homolog", syn_eval_blk, nat_eval_blk, clean=1))
        rows.append(_row("poet2_homolog", "homolog", syn_w55h_blk, nat_w55h_blk, is_w55h=1, clean=0))
        pairs_tsv = td / "pairs_v3.tsv"
        pairs_tsv.write_text("".join(rows), encoding="utf-8")

        # 1. Verify Fix 3A: uncond colliding row is NEVER added to colliding_syn_shas!
        cat = v27.load_matched_family_catalog(pairs_tsv, mf_fa)
        assert cat is not None
        assert v27.seq_sha256(syn_col_cond) in cat.colliding_syn_shas, "Conditioned colliding syn missing from colliding_syn_shas"
        assert v27.seq_sha256(syn_col_uncond) not in cat.colliding_syn_shas, "Unconditional syn was erroneously added to colliding_syn_shas!"
        assert v27.seq_sha256(nat_w55h_blk) in cat.w55_holdout_nat_shas

        # Assemble all_seqs
        all_seqs: List[str] = list(nat_tr_seqs)
        syn_start = len(all_seqs)
        syn_list = syn_paired_pre + syn_paired_dm + [syn_col_cond, syn_col_uncond] + syn_unpaired
        all_seqs.extend(syn_list)
        g_col_cond = syn_start + 8
        g_col_uncond = syn_start + 9

        aux_offsets: Dict[str, np.ndarray] = {}
        for st in strata_names:
            st0 = len(all_seqs)
            all_seqs.extend(aux_by_st[st])
            if st == "Pre2021_InDist":
                g_eval_aux = len(all_seqs)
                all_seqs.append(nat_eval_blk)
                g_w55h_aux = len(all_seqs)
                all_seqs.append(nat_w55h_blk)
            aux_offsets[st] = np.arange(st0, len(all_seqs), dtype=np.int64)

        mf_nat_globals: Dict[str, int] = {}
        for s in mf_nat_pre + mf_nat_dm:
            g_id = len(all_seqs)
            all_seqs.append(s)
            sha = v27.seq_sha256(s)
            cat.nat_sha_to_global[sha] = g_id
            mf_nat_globals[sha] = g_id
        cat.nat_sha_to_global[v27.seq_sha256(nat_eval_blk)] = g_eval_aux
        cat.nat_sha_to_global[v27.seq_sha256(nat_w55h_blk)] = g_w55h_aux

        N_tot = len(all_seqs)
        slot_of_global = np.arange(N_tot, dtype=np.int64)
        tok_cpu = torch.zeros(N_tot, 8, base.D_TOK, dtype=torch.float16)
        mask_cpu = torch.ones(N_tot, 8, dtype=torch.bool)
        emb_cpu = torch.zeros(N_tot, base.D_EMB, dtype=torch.float32)
        net_teacher = base.PerTokenDetector(d_in=base.D_TOK, d_global=base.D_EMB, d_model=16, n_heads=2, dropout=0.1).eval()

        syn_tr_idx = np.arange(syn_start, syn_start + len(syn_list), dtype=np.int64)
        anchor_by_cell = {
            "poet2_homolog": np.array(list(range(syn_start, syn_start + 6)) + [g_col_cond], dtype=np.int64),
            "EvoDiff": np.array(list(range(syn_start + 6, syn_start + 8)) + list(range(syn_start + 10, syn_start + 20)), dtype=np.int64),
            "dplm2_650m_uncond": np.array([g_col_uncond], dtype=np.int64),
        }
        aux_elig = {st: (aux_offsets[st], len(aux_offsets[st])) for st in strata_names}
        eval_parents = {v27.seq_sha256(nat_eval_blk), v27.seq_sha256(nat_w55h_blk)}
        ap = v27.build_argparser()

        def _run_split(extra_cli: List[str]):
            args_s = ap.parse_args([
                "--use-all-aux-nat",
                "--no-oob-val-mmseqs-filter",
                "--oob-val-nat-size", "8",
                "--oob-epochs", "1",
                "--train-batch-size", "32",
                "--crop-jitter-prob", "0.0",
                "--device", "cpu",
                *extra_cli,
            ])
            return v27.build_v27_expanded_posneg_and_oob_split(
                union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
                slot_of_global=slot_of_global, all_seqs=all_seqs,
                nat_tr_global=np.arange(40, dtype=np.int64), nat_tr_strata=nat_tr_strata,
                anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
                net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
                w55_elig_v27={}, wave6_elig_v27={}, aux_elig_v27=aux_elig,
                crop_view_of=None, args=args_s, device="cpu", seed=17,
                anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
                fold_eval_parent_nat_shas=eval_parents,
            )

        # (a) With --matched-family-drop-colliding-syn ON: conditioned dropped, uncond KEPT!
        b_drop_on = _run_split(["--matched-family-drop-colliding-syn"])
        tr_on = set(int(x) for x in b_drop_on.v27_pn_slots.tolist())
        assert b_drop_on.n_dropped_colliding_syn_v27 == 1
        assert g_col_cond not in tr_on, "Conditioned colliding syn should be dropped when flag is ON"
        assert g_col_uncond in tr_on, "Unconditional colliding syn must NEVER be dropped!"

        # (b) Default (no drop flag) + default bg_mode='decoupled':
        b_dec = _run_split([])
        tr_dec = set(int(x) for x in b_dec.v27_pn_slots.tolist())
        oob_dec = set(int(x) for x in b_dec.oob_val_nat_global.tolist())
        assert b_dec.n_dropped_colliding_syn_v27 == 0
        assert g_col_cond in tr_dec and g_col_uncond in tr_dec, "Default v3 mode must keep colliding synthetics as unpaired positives"
        assert g_eval_aux not in tr_dec and g_eval_aux not in oob_dec, "Eval parent natural leaked!"
        assert g_w55h_aux not in tr_dec and g_w55h_aux not in oob_dec, "W5.5 holdout natural leaked!"

        # Verify exact 45/21/17/17 unpaired background shares + exact 50:50 within-family & global balance!
        mf_g_set = set(mf_nat_globals.values())
        neg_m = b_dec.v27_pn_labels < 0.5
        is_bg_neg = neg_m & np.array([int(s) not in mf_g_set for s in b_dec.v27_pn_slots], dtype=bool)
        w_bg_tot = float(np.sum(b_dec.v27_pn_weights[is_bg_neg]))
        bg_shares_dec = {
            sid: float(np.sum(b_dec.v27_pn_weights[is_bg_neg & (b_dec.v27_pn_strata == sid)])) / w_bg_tot
            for sid in range(4)
        }
        expected_dec = {0: 0.45, 1: 0.21, 2: 0.17, 3: 0.17}
        for sid, exp_sh in expected_dec.items():
            assert abs(bg_shares_dec[sid] - exp_sh) < 1e-4, f"Decoupled bg share sid={sid}: got {bg_shares_dec[sid]:.5f}, expected {exp_sh:.5f}"

        w_pos_dec = float(np.sum(b_dec.v27_pn_weights[~neg_m]))
        w_neg_dec = float(np.sum(b_dec.v27_pn_weights[neg_m]))
        assert abs(w_pos_dec - w_neg_dec) < 1e-3, f"Decoupled global pos/neg imbalance: {w_pos_dec} vs {w_neg_dec}"

        w_by_g = {int(sl): float(wv) for sl, wv in zip(b_dec.v27_pn_slots.tolist(), b_dec.v27_pn_weights.tolist())}
        for s_syn, s_nat in zip(syn_paired_pre + syn_paired_dm, mf_nat_pre + mf_nat_dm):
            g_s = syn_start + syn_list.index(s_syn)
            g_n = mf_nat_globals[v27.seq_sha256(s_nat)]
            assert abs(w_by_g[g_s] - w_by_g[g_n]) < 1e-4, f"Within-family weight mismatch: syn={w_by_g[g_s]} vs nat={w_by_g[g_n]}"

        # (c) Legacy subtract_mf: Pre2021 background gets drained below decoupled 0.21 while Excised/Post absorb excess!
        b_sub = _run_split(["--matched-family-bg-mode", "subtract_mf"])
        neg_sub = b_sub.v27_pn_labels < 0.5
        is_bg_sub = neg_sub & np.array([int(s) not in mf_g_set for s in b_sub.v27_pn_slots], dtype=bool)
        w_bg_sub_tot = float(np.sum(b_sub.v27_pn_weights[is_bg_sub]))
        bg_shares_sub = {
            sid: float(np.sum(b_sub.v27_pn_weights[is_bg_sub & (b_sub.v27_pn_strata == sid)])) / w_bg_sub_tot
            for sid in range(4)
        }
        assert bg_shares_sub[1] < bg_shares_dec[1] - 0.05, f"Expected subtract_mf to drain Pre2021 bg: {bg_shares_sub[1]:.3f} vs {bg_shares_dec[1]:.3f}"
        assert bg_shares_sub[3] > bg_shares_dec[3] + 0.05, f"Expected subtract_mf to inflate Excised bg: {bg_shares_sub[3]:.3f} vs {bg_shares_dec[3]:.3f}"

        # (d) Custom --matched-family-bg-stratum-shares override
        b_cust = _run_split([
            "--matched-family-bg-mode", "decoupled",
            "--matched-family-bg-stratum-shares",
            "DarkMatter_Metagenomic:0.50,Pre2021_InDist:0.20,Post2021_Temporal:0.15,Excised_Domains:0.15",
        ])
        neg_c = b_cust.v27_pn_labels < 0.5
        is_bg_c = neg_c & np.array([int(s) not in mf_g_set for s in b_cust.v27_pn_slots], dtype=bool)
        w_bg_c_tot = float(np.sum(b_cust.v27_pn_weights[is_bg_c]))
        for sid, exp_sh in {0: 0.50, 1: 0.20, 2: 0.15, 3: 0.15}.items():
            got_sh = float(np.sum(b_cust.v27_pn_weights[is_bg_c & (b_cust.v27_pn_strata == sid)])) / w_bg_c_tot
            assert abs(got_sh - exp_sh) < 1e-4, f"Custom bg share sid={sid}: got {got_sh:.5f}, expected {exp_sh:.5f}"

    # 3. Verify Fix 2: co-batched hybrid training with paired_loss_weight=0.0, paired_margin=1.5 runs cleanly!
    torch.manual_seed(43)
    n_fam = 32
    fam_sig = torch.randn(n_fam, 1, 152) * 1.2
    syn_sig = torch.zeros(1, 1, 152)
    syn_sig[0, 0, :8] = 1.4
    x_pos = fam_sig.expand(n_fam, 20, 152) + syn_sig + 0.3 * torch.randn(n_fam, 20, 152)
    x_neg = fam_sig.expand(n_fam, 20, 152) + 0.3 * torch.randn(n_fam, 20, 152)
    tok_p = torch.cat([x_pos, x_neg], dim=0).half()
    msk_p = torch.ones(2 * n_fam, 20, dtype=torch.bool)
    y_p = np.r_[np.ones(n_fam, dtype=np.float32), np.zeros(n_fam, dtype=np.float32)]
    pairs_p = np.stack([np.arange(n_fam), np.arange(n_fam, 2 * n_fam)], axis=1).astype(np.int64)
    net_z, _ = hd27.train_v27_clean_head(
        tok_p, msk_p, y_p, train_slots=np.arange(2 * n_fam),
        pair_edges=pairs_p, paired_co_batch=True, paired_loss_weight=0.0, paired_margin=1.5,
        epochs=5, batch_size=16, select_mode="last", device="cpu", seed=43,
    )
    preds_z = hd27.predict_v27_clean_head(net_z, tok_p, msk_p, slots=np.arange(2 * n_fam), device="cpu")
    assert bool(np.all(np.isfinite(preds_z)))
    margin_z = float(np.mean(preds_z[:n_fam] - preds_z[n_fam:]))
    assert margin_z > 0.5, f"Co-batched w=0.0 head failed to separate within-family pairs (margin={margin_z:.2f})"
    print(f"[PASS] v3 fixes: uncond censor guard, decoupled bg shares (45/21/17/17 vs subtract_mf drain), custom override, co-batch w=0.0 (margin={margin_z:+.2f})")


def main() -> None:
    test_oob_anchored_stratum_tracker_no_collapse()
    test_stage_a_per_epoch_oob_selection_and_swa()
    test_l12_compressed_cache_and_186d_parity()
    test_rebalanced_budgets_and_smooth_oob_metrics()
    test_dynamic_arm_specs_and_partial_fold_ref_import()
    test_matched_family_fold_safety_weights_crossfit_and_oob()
    test_paired_training_cobatching_weights_and_loss()
    test_v3_bg_decoupled_uncond_censor_guard_and_cobatch_zero_weight()
    if "--fast-preflight" not in sys.argv:
        test_end_to_end_stage_a_ablate_l12_and_full_stage_b_predict()
    print("ALL v2.7 LORA PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    main()
