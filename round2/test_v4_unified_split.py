#!/usr/bin/env python3
"""Unit & invariant test suite for the unified `v4` jointly <25%-ID-clustered split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

from build_v4_unified_split import NAT_STRATA_ORDER, norm_trim_sha256  # noqa: E402
from v4_split_loader import build_v4_split, load_v4_dataset  # noqa: E402


def test_v4_bg_nat_prefix_contiguous(ds_v4):
    """All `bg_nat` rows must occupy a contiguous prefix `0 .. n_bg_nat - 1` for H_last cache parity."""
    bg_idxs = [i for i, r in enumerate(ds_v4.roles) if r == "bg_nat"]
    assert len(bg_idxs) > 30000
    assert bg_idxs == list(range(len(bg_idxs)))


def test_v4_zero_exact_and_construct_duplicates(ds_v4):
    assert len(ds_v4.seq_shas) == len(set(ds_v4.seq_shas))
    norm_shas = [norm_trim_sha256(s) for s in ds_v4.all_seqs]
    assert len(norm_shas) == len(set(norm_shas))


def test_v4_all_5_folds_component_and_template_disjoint(ds_v4):
    for fi in range(5):
        sp = build_v4_split(ds_v4, test_fold=fi, protocol="full", oob_shards_count=1)
        assert len(sp.test_cells) == 31
        assert len(sp.oob_val_cell_names) == 31
        assert len(sp.test_nat_global) >= 6500
        assert len(sp.oob_val_nat_global) >= 3000

        # Strictly no mf_train_only in OOB or test naturals
        assert all(ds_v4.roles[int(i)] == "bg_nat" for i in sp.oob_val_nat_global)
        assert all(ds_v4.roles[int(i)] == "bg_nat" for i in sp.test_nat_global)

        # Zero component overlap across train / OOB / test
        tr_c = set(ds_v4.component_ids[sp.canon_global].tolist())
        oob_c = set(ds_v4.component_ids[np.concatenate([sp.oob_val_nat_global, sp.oob_val_syn_global])].tolist())
        te_syn = np.concatenate([sp.test_syn_by_cell[c] for c in sp.test_cells])
        te_c = set(ds_v4.component_ids[np.concatenate([sp.test_nat_global, te_syn])].tolist())
        assert tr_c.isdisjoint(oob_c)
        assert tr_c.isdisjoint(te_c)
        assert oob_c.isdisjoint(te_c)

        # Zero exact template overlap across train / OOB / test
        def _tmpls(arr):
            return {
                (ds_v4.template_kinds[int(i)], ds_v4.template_ids[int(i)])
                for i in arr
                if ds_v4.template_kinds[int(i)] and ds_v4.template_ids[int(i)]
            }

        assert _tmpls(sp.pos_canon_global).isdisjoint(_tmpls(te_syn))
        assert _tmpls(sp.pos_canon_global).isdisjoint(_tmpls(sp.oob_val_syn_global))
        assert _tmpls(sp.oob_val_syn_global).isdisjoint(_tmpls(te_syn))

        # Every cell has substantial test count (no N=40 tiny cells!)
        min_cell_n = min(len(v) for v in sp.test_syn_by_cell.values())
        assert min_cell_n >= 60, f"Fold {fi} min cell N={min_cell_n} < 60"


def test_v4_matched_pairs_same_shard_and_weights_valid(ds_v4):
    sp = build_v4_split(ds_v4, test_fold=0, protocol="full", oob_shards_count=1)
    assert sp.n_matched_pairs > 15000
    assert sp.pair_edges_canon is not None
    assert sp.pair_neg_weights_canon is not None
    assert len(sp.pair_edges_canon) == sp.n_matched_pairs
    assert np.all(np.isfinite(sp.w_canon)) and np.all(sp.w_canon > 0)
    # Check all matched pairs in dataset share exact component & shard
    for si, ni in ds_v4.syn_to_nat_idx.items():
        assert ds_v4.component_ids[si] == ds_v4.component_ids[ni]
        assert ds_v4.shards[si] == ds_v4.shards[ni]


def test_v4_generalization_protocols_zero_aux_amputation_and_strict_arch_isolation(ds_v4):
    sp_full = build_v4_split(ds_v4, test_fold=0, protocol="full", oob_shards_count=1)
    strict_protos = (
        "loao_PoET-2",
        "loao_EvoDiff",
        "loao_Dayhoff",
        "loao_ProtMamba",
        "loao_ProGen3",
        "lofo_structure_strict",
        "lofo_structure_pure_invfold",
        "lofo_ssm_strict",
        "lofo_diffusion_strict",
        "lofo_esm_lineage_strict",
        "lofo_progen_lineage_strict",
        "loco_homolog_strict",
        "loco_ec_tag_strict",
    )
    for proto in strict_protos:
        sp_p = build_v4_split(ds_v4, test_fold=0, protocol=proto, oob_shards_count=1)
        # ZERO background natural (Nat12k + AuxV26) amputation!
        assert sp_p.n_bg_nat_train == sp_full.n_bg_nat_train, f"{proto} amputated bg_nat!"
        assert len(sp_p.oob_val_nat_global) == len(sp_full.oob_val_nat_global), f"{proto} shrunk oob_val_nat!"
        assert len(sp_p.test_nat_global) == len(sp_full.test_nat_global), f"{proto} changed test_nat!"
        # ZERO held-out architecture leakage into train OR OOB syn!
        tr_archs = {ds_v4.archs[int(i)] for i in sp_p.pos_canon_global}
        oob_archs = {ds_v4.archs[int(i)] for i in sp_p.oob_val_syn_global}
        te_archs = {ds_v4.archs[int(i)] for v in sp_p.test_syn_by_cell.values() for i in v}
        assert tr_archs.isdisjoint(te_archs), f"{proto} leaked test arch into train!"
        assert oob_archs.isdisjoint(te_archs), f"{proto} leaked test arch into OOB!"
        assert len(sp_p.test_cells) >= 1


def test_v4_family_slices_complete(ds_v4):
    sl = ds_v4.family_slices
    assert len(sl["all_31"]) == 31
    assert len(sl["non_esm_23"]) == 23
    assert len(sl["non_progen_27"]) == 27
    assert len(sl["neutral_19"]) == 19
    assert set(sl["neutral_19"]) == set(sl["non_esm_23"]) & set(sl["non_progen_27"])


def test_v4_shootout_pipeline_wiring(ds_v4):
    import train_pangram_lora_shootout as pls

    args = pls.build_arg_parser().parse_args(["--split-version", "v4", "--v4-split-dir", str(V4_DIR)])
    ds_b = pls.load_benchmark_dataset(args)
    assert ds_b.v4_dataset is not None
    assert len(ds_b.clean_names) == 31
    assert len(ds_b.w55_cell_names) == 0

    sp, nat_tr, nat_te, te_cells, te_w55, ev_g = pls.prepare_fold_or_loao_split(ds_b, fi=0, exclude_arch=None)
    assert len(te_cells) == 31 and len(te_w55) == 0
    assert len(nat_te) >= 6500
    assert np.all(nat_tr < len(ds_b.nat.seqs))
    assert set(nat_tr.tolist()).isdisjoint(set(nat_te.tolist()))

    # Verify unpack_eval_vector + eval_fold0_metrics on synthetic logits
    rng = np.random.RandomState(0)
    fake_lg = rng.randn(len(ev_g)).astype(np.float32)
    sd, na, wd, sca, nca = pls.unpack_eval_vector(ds_b, 0, fake_lg)
    assert len(sd) == 31 and len(na) == len(nat_te) and len(wd) == 0
    m = pls.eval_fold0_metrics(ds_b, 0, sd, na, wd, sca, nca)
    assert np.isfinite(m["pb_cb_pauc2"]) and np.isfinite(m["pb_cb_pauc2_bal"])
    assert np.isfinite(m["pb_tpr1_pool_bal"]) and np.isfinite(m["pb_tpr1_max_stratum"])
    assert set(m["family_slices"].keys()) == {"all_31", "non_esm_23", "non_progen_27", "neutral_19"}
    assert "cb_pauc2_bal" in m["family_slices"]["all_31"]
    assert set(m["fpr_nat12k_vs_aux26_at_bal1"].keys()) == set(NAT_STRATA_ORDER)

    # Verify LOAO & LOFO/LOCO wiring via shootout helper
    sp_l, n_tr_l, n_te_l, te_c_l, te_w_l, ev_g_l = pls.prepare_fold_or_loao_split(ds_b, fi=0, exclude_arch="PoET-2")
    assert len(n_tr_l) == len(nat_tr), "LOAO amputated background naturals!"
    assert all(ds_b.cells[c].spec.arch == "PoET-2" for c in te_c_l)
    loao_m = pls.eval_loao_arch_entry(
        ds_b,
        {"te_cells": te_c_l, "te_w55_cells": te_w_l, "nat_te_local": n_te_l},
        rng.randn(len(ev_g_l)).astype(np.float32),
        fi=0,
    )
    assert np.isfinite(loao_m["pb_pauc2"]) and np.isfinite(loao_m["pb_pauc2_bal"]) and np.isfinite(loao_m["pb_tpr1_bal"])

    # Verify LOFO/LOCO protocols are directly runnable through shootout CLI helper
    sp_lf, n_tr_lf, _, te_c_lf, _, _ = pls.prepare_fold_or_loao_split(ds_b, fi=0, exclude_arch="lofo_structure_strict")
    assert len(n_tr_lf) == len(nat_tr), "LOFO amputated background naturals!"
    assert len(te_c_lf) == 6 and all(ds_b.cells[c].spec.conditioning == "structure" for c in te_c_lf)
    assert "cond_macro_pauc2_bal" in m["family_slices"]["neutral_19"]
    assert set(m["cond_pauc2_bal"].keys()) == {"uncond", "structure", "homolog", "ec_tag"}

    # Verify Stage-B dynamic cropping achieves ~35% rate (not 10% double-Bernoulli) with 100% pair sync
    ep_specs = pls.build_epoch_dynamic_view_specs(
        sp.canon_global, ds_b.view_specs, sp.pair_edges_canon, crop_prob=0.35, rng=np.random.RandomState(42)
    )
    elig_n = sum(1 for g in sp.canon_global if len(ds_b.view_specs[int(g)][1]) >= 95)
    cropped_n = sum(
        1 for i, g in enumerate(sp.canon_global)
        if len(ds_b.view_specs[int(g)][1]) >= 95 and len(ep_specs[i][1]) < len(ds_b.view_specs[int(g)][1])
    )
    crop_rate = cropped_n / max(1, elig_n)
    assert 0.30 <= crop_rate <= 0.40, f"Expected ~0.35 dynamic crop rate, got {crop_rate:.3f}"
    # Every eligible matched pair (both L_int>=95) must be identically cropped or uncropped
    asym_pairs = 0
    for rp, rn in sp.pair_edges_canon:
        gp, gn = int(sp.canon_global[int(rp)]), int(sp.canon_global[int(rn)])
        if len(ds_b.view_specs[gp][1]) >= 95 and len(ds_b.view_specs[gn][1]) >= 95:
            cp_b = len(ep_specs[int(rp)][1]) < len(ds_b.view_specs[gp][1])
            cn_b = len(ep_specs[int(rn)][1]) < len(ds_b.view_specs[gn][1])
            if cp_b != cn_b:
                asym_pairs += 1
    assert asym_pairs == 0, f"Found {asym_pairs} unsynchronized matched pairs in Stage-B dynamic cropping!"


def test_v42_invariants_zero_parent_and_hi50_leaks_and_balanced_neg(ds_v4):
    """Verify v4.2+ Fold N_eff balance, alignment_mode==3, symmetric viral exclusions, 0 exact-parent
    cross-fold leaks, 0 >=50%-ID 1-sided leaks, balanced train negative strata, and uniform OOB selection."""
    meta = ds_v4.metadata
    assert meta.get("version") in ("v4.2", "v4.3", "v4.4"), f"Expected v4.2/v4.3/v4.4, got {meta.get('version')}"
    assert meta["mmseqs_params"].get("alignment_mode") == 3
    assert abs(float(meta["mmseqs_params"].get("high_id_onesided_thresh", 1.0)) - 0.50) < 1e-6
    vsp = meta.get("viral_scrub_params", {})
    assert vsp.get("symmetric") is True and vsp.get("manifest_flag_used") is False

    # Verify zero manifest_flag_only exclusions in v4_viral_exclusions.tsv
    import csv as _csv
    with (V4_DIR / "v4_viral_exclusions.tsv").open("r", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh, delimiter="\t"):
            assert row["max_viral_fid"] != "manifest_flag", "Found asymmetric manifest_flag viral exclusion!"

    # Verify ALL active-active pairs in matched_family_pairs_v3_w71.tsv + w72_matched_pairs.tsv are same-shard!
    sha_to_idx = {sh: i for i, sh in enumerate(ds_v4.seq_shas)}
    for raw_pairs_p in (
        ROUND2_DIR / "matched_family_pairs_v3_w71.tsv",
        ROUND2_DIR.parent / "sequences_wave72_filtered" / "w72_matched_pairs.tsv",
    ):
        if raw_pairs_p.is_file():
            with raw_pairs_p.open("r", encoding="utf-8") as fh:
                for row in _csv.DictReader(fh, delimiter="\t"):
                    s_sh = (row.get("syn_seq_sha256") or "").strip()
                    n_sh = (row.get("nat_seq_sha256") or "").strip()
                    if s_sh in sha_to_idx and n_sh in sha_to_idx:
                        si, ni = sha_to_idx[s_sh], sha_to_idx[n_sh]
                        assert ds_v4.shards[si] == ds_v4.shards[ni], f"Exact-parent pair ({si},{ni}) crossed shard!"

    # Verify balanced total training negative weights (~25/25/25/25) & uniform OOB is_hard (all False)
    sp0 = build_v4_split(ds_v4, test_fold=0, protocol="full", oob_shards_count=1)
    assert not bool(np.any(sp0.oob_val_syn_is_hard)), "OOB is_hard should be uniform (all False)!"
    assert isinstance(sp0.oob_id_filter_stats, dict) and sp0.oob_id_filter_stats.get("n_oob_nat", 0) > 0
    neg_m = sp0.y_canon < 0.5
    w_neg_tot = float(np.sum(sp0.w_canon[neg_m]))
    for sid in range(len(NAT_STRATA_ORDER)):
        sh_s = float(np.sum(sp0.w_canon[neg_m & (sp0.st_canon == sid)])) / w_neg_tot
        assert 0.23 <= sh_s <= 0.27, f"Train neg stratum {sid} imbalanced: {sh_s:.4f}"

    # Verify balanced Kish N_eff across all 5 folds (no Fold-0 mega-component pileup!)
    from collections import Counter as _Counter
    neffs = []
    for fi in range(5):
        cs = _Counter(int(ds_v4.component_ids[i]) for i in range(len(ds_v4.all_seqs)) if ds_v4.folds[i] == fi)
        vals = np.array(list(cs.values()), dtype=np.float64)
        neffs.append(float((vals.sum() ** 2) / np.sum(vals ** 2)))
    assert min(neffs) / max(neffs) >= 0.40, f"Unbalanced fold N_eff: {neffs}"
    assert min(neffs) >= 800.0, f"Fold N_eff too low: {neffs}"


def test_v43_pinned_provenance_and_pre_gpu_gate(ds_v4):
    """Verify cryptographic provenance stamp, tamper rejection, FrozenHLastCache hash guard,
    2.A.2/2.A.3 loader invariants, DPLM-2 K=5 cap (in v4.4), and full `run_pre_gpu_split_gate`."""
    from collections import Counter as _Counter
    import pangram_lora_detector as pld
    from pre_gpu_split_gate import run_pre_gpu_split_gate
    from v4_split_loader import verify_v4_split_provenance

    meta = ds_v4.metadata
    ver = str(meta.get("version", ""))
    assert ver in ("v4.3", "v4.4"), f"Expected v4.3 or v4.4, got {ver}"
    assert "provenance" in meta and len(ds_v4.split_sha256) == 64
    assert len(ds_v4.all_seqs) >= 105000, f"Unexpectedly small v4.3/v4.4 corpus: {len(ds_v4.all_seqs)}"
    assert len(ds_v4.syn_to_nat_idx) >= 24500, f"Expected >=24.5k matched pairs, got {len(ds_v4.syn_to_nat_idx)}"

    if ver == "v4.4":
        assert abs(float(meta["mmseqs_params"].get("strong_onesided_id", 1.0)) - 0.30) < 1e-6
        assert abs(float(meta["mmseqs_params"].get("strong_onesided_evalue", 1.0)) - 1e-15) < 1e-20
        for cap_c in ("dplm2_650m_uncond", "dplm2_650m_uncond_soft"):
            cc = _Counter(int(ds_v4.component_ids[i]) for i in range(len(ds_v4.all_seqs)) if ds_v4.cells[i] == cap_c)
            assert cc and max(cc.values()) <= 5, f"{cap_c} exceeded K=5/component cap: max={max(cc.values())}"

    # Verify 2.A.3 water-fill + 8% global bg floor across full + worst-case holdouts
    for proto in ("full", "lofo_diffusion_strict", "loao_EvoDiff"):
        sp_p = build_v4_split(ds_v4, test_fold=0, protocol=proto, oob_shards_count=1)
        nm = sp_p.y_canon < 0.5
        w_neg = sp_p.w_canon[nm]
        st_neg = sp_p.st_canon[nm]
        n_pos = int(np.sum(~nm))
        w_mf = np.zeros(len(w_neg), dtype=np.float64)
        if sp_p.pair_edges_canon is not None and sp_p.pair_neg_weights_canon is not None:
            for (_, r_n), pw in zip(sp_p.pair_edges_canon, sp_p.pair_neg_weights_canon):
                w_mf[int(r_n) - n_pos] += float(pw)
        w_bg = w_neg.astype(np.float64) - w_mf
        w_tot = float(np.sum(w_neg))
        ess = (w_tot ** 2) / float(np.sum(w_neg.astype(np.float64) ** 2)) / len(w_neg)
        assert ess >= 0.72, f"{proto} negESS={ess:.4f} < 0.72 after water-fill!"
        for sid in range(len(NAT_STRATA_ORDER)):
            bg_sh = float(np.sum(w_bg[st_neg == sid])) / w_tot
            assert bg_sh >= 0.079, f"{proto} stratum {sid} bg_share={bg_sh:.4f} < 0.08 floor!"

    # Tamper test: forged metadata provenance hash must raise RuntimeError
    tampered_meta = dict(meta)
    tampered_meta["provenance"] = {**dict(meta["provenance"]), "split_sha256": "0" * 64}
    raised = False
    try:
        verify_v4_split_provenance(V4_DIR, metadata=tampered_meta, require_recorded=True)
    except RuntimeError:
        raised = True
    assert raised, "verify_v4_split_provenance failed to reject tampered split_sha256!"

    # Cache provenance guard test
    dummy_cache = pld.FrozenHLastCache(
        d_emb=8,
        n_naturals=2,
        mean_h_raw=np.zeros((2, 8), dtype=np.float32),
        aa_freq=np.zeros((2, 20), dtype=np.float32),
        h_eos_raw=np.zeros((2, 8), dtype=np.float32),
        nat_aa_sum=np.zeros((2, 20, 8), dtype=np.float32),
        nat_aa_cnt=np.zeros((2, 20), dtype=np.int32),
        nat_sum_sq=np.zeros(2, dtype=np.float64),
        nat_tok_sample=np.zeros((2, 8), dtype=np.float32),
        nat_tok_sample_aa=np.zeros(2, dtype=np.int16),
        nat_tok_sample_seq=np.zeros(2, dtype=np.int32),
        basis_k=np.eye(8, dtype=np.float32),
        ragged_proj=np.zeros((2, 8), dtype=np.float16),
        ragged_aa=np.zeros(2, dtype=np.uint8),
        view_offsets=np.array([0, 1, 2], dtype=np.int64),
        split_version="v4.2",
        split_sha256="f" * 64,
    )
    pld.verify_frozen_hlast_cache_provenance(dummy_cache, "f" * 64)
    for bad_cache_sha in ("a" * 64, ""):
        dummy_cache.split_sha256 = bad_cache_sha
        raised_c = False
        try:
            pld.verify_frozen_hlast_cache_provenance(dummy_cache, ds_v4.split_sha256)
        except RuntimeError:
            raised_c = True
        assert raised_c, f"verify_frozen_hlast_cache_provenance failed to reject cache sha={bad_cache_sha!r}!"

    # Missing provenance block must fail when require_recorded=True
    missing_prov_meta = {k: v for k, v in meta.items() if k != "provenance"}
    raised_mp = False
    try:
        verify_v4_split_provenance(V4_DIR, metadata=missing_prov_meta, require_recorded=True)
    except RuntimeError:
        raised_mp = True
    assert raised_mp, "verify_v4_split_provenance failed to reject missing provenance block!"

    # Full pre-GPU split gate check (verifies all 25 protocols + oob_shards in {1,2} + syn<->nat accessions)
    gate_res = run_pre_gpu_split_gate(V4_DIR, ds=ds_v4, require_recorded_provenance=True, quiet=True)
    assert gate_res["status"] == "PASS"
    if ver == "v4.3":
        assert gate_res["pinned_base_rows_verified"] == 104474
    assert gate_res["protocols_verified"] >= 25 and gate_res["oob_modes_verified"] == [1, 2]


def main() -> None:
    ds = load_v4_dataset(V4_DIR, prepare_views=False)
    tests = [
        test_v4_bg_nat_prefix_contiguous,
        test_v4_zero_exact_and_construct_duplicates,
        test_v4_all_5_folds_component_and_template_disjoint,
        test_v4_matched_pairs_same_shard_and_weights_valid,
        test_v4_generalization_protocols_zero_aux_amputation_and_strict_arch_isolation,
        test_v4_family_slices_complete,
        test_v4_shootout_pipeline_wiring,
        test_v42_invariants_zero_parent_and_hi50_leaks_and_balanced_neg,
        test_v43_pinned_provenance_and_pre_gpu_gate,
    ]
    for fn in tests:
        fn(ds)
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} v4 split invariant tests PASSED.", flush=True)


if __name__ == "__main__":
    main()
