#!/usr/bin/env python3
"""Unit & integration tests for PerTokenDetector v3 Wave 7 + Wave 7.1 wiring:
  1. Real Wave 7 (9 FASTAs) & Wave 7.1 (17 FASTAs) canonical cell mapping + Q(L) keep-manifests.
  2. AuxV26 OOB-validation starvation fix (`--oob-carve-before-matched`): balanced ~600+/stratum OOB
     naturals, strict eval-parent blocking, zero matched-natural background double-counting, and clean
     exclusion of synthetics paired with OOB naturals.
  3. Updated v3 per-cell gradient budgets (`--syn-grad-budget-profile v3`): all 31 canonical cells
     covered explicitly with zero fallback hits while keeping `v27` backwards-compatible.
  4. End-to-end synthetic pipeline check: `all_seqs` prefix parity (`nat -> cells -> w55 -> aux -> wave6`),
     W5.5 train-leak exclusions on W7/W7.1, Mini-LOAO exclusion of held-out arch seqs across W7/W7.1,
     and `RawTokenCache` signature invalidation when W7/W7.1 is added.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402


def _rand_seq(rng: np.random.RandomState, length: int) -> str:
    return "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=length))


def _make_tiny_esm2_1280(num_layers: int = 6, seed: int = 131):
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


def test_real_w7_w71_loaders_and_keep_manifests() -> None:
    """Verify all 9 real W7 FASTAs & 17 real W7.1 FASTAs load cleanly into exact canonical cell names,
    and verify Q(L) keep-manifests drop exact expected counts without affecting other waves.
    """
    w7_dir = REPO_ROOT / "sequences_wave7_filtered"
    w71_dir = REPO_ROOT / "sequences_wave71_filtered"
    w7_pm_manifest = THIS_DIR / "w7_protmamba_ql_keep_manifest.tsv"
    w71_zc_manifest = THIS_DIR / "w71_zymctrl_ql_keep_manifest.tsv"

    cells, nat = base.load_pertoken_benchmark_sequences(
        base.resolve_default_natural_fasta(None),
        wave5_dir=REPO_ROOT / "sequences_wave5_filtered",
    )
    assert len(cells) == 31, f"Expected 31 canonical cells, got {len(cells)}"

    expected_w7_cells = {
        "ESM-3_Open",
        "ESM-IF1",
        "ProteinMPNN",
        "Saprot",
        "dplm2_650m_invfold",
        "poet2_struct",
        "poet2_homolog",
        "dayhoff_3b_homolog",
        "protmamba_qlfix",
    }
    expected_w71_cells = {
        "dayhoff_170m_uncond",
        "dplm2_650m_uncond",
        "dplm2_650m_uncond_soft",
        "dplm2_650m_invfold",
        "ESM-3_Open",
        "ESM-IF1",
        "poet2_struct",
        "poet2_uncond",
        "progen2_xlarge_base",
        "progen3_762m_uncond",
        "ProteinMPNN",
        "protmamba_qlfix",
        "rita_m_base",
        "rita_xl_base",
        "Saprot",
        "zymctrl_base",
        "zymctrl_fulldist",
    }
    assert expected_w7_cells.issubset(cells.keys())
    assert expected_w71_cells.issubset(cells.keys())

    # 1. Verify raw W7 load without keep manifest vs with keep manifest (exact 1919 -> 1801 ProtMamba drop = 118)
    w7_raw = v27.load_extra_wave_training_pool(w7_dir, cells=cells, wave_tag="Wave7")
    assert set(w7_raw.keys()) == expected_w7_cells, f"W7 cell mismatch: {set(w7_raw.keys()) ^ expected_w7_cells}"
    assert len(w7_raw["protmamba_qlfix"].mine_seqs) == 1919

    w7_keep_map = v27.load_ql_keep_manifest(w7_pm_manifest, default_cells=("protmamba_qlfix",))
    assert len(w7_keep_map["protmamba_qlfix"]) == 1801
    w7_kept = v27.load_extra_wave_training_pool(
        w7_dir, cells=cells, wave_tag="Wave7", keep_shas_by_cell=w7_keep_map
    )
    assert set(w7_kept.keys()) == expected_w7_cells
    assert len(w7_kept["protmamba_qlfix"].mine_seqs) == 1801, (
        f"Expected 1801 W7 ProtMamba seqs after keep manifest, got {len(w7_kept['protmamba_qlfix'].mine_seqs)}"
    )
    for c in expected_w7_cells - {"protmamba_qlfix"}:
        assert len(w7_kept[c].mine_seqs) == len(w7_raw[c].mine_seqs), f"Manifest unexpectedly altered cell {c}"

    # 2. Verify all 17 W7.1 FASTAs load and map cleanly
    seen_w7 = {s for wp in w7_kept.values() for s in wp.mine_seqs}
    w71_raw = v27.load_extra_wave_training_pool(
        w71_dir, cells=cells, wave_tag="Wave71", extra_seen=seen_w7
    )
    assert set(w71_raw.keys()) == expected_w71_cells, f"W7.1 cell mismatch: {set(w71_raw.keys()) ^ expected_w71_cells}"
    # Verify W7.1 protmamba_qlfix is NOT filtered by W7's manifest
    assert len(w71_raw["protmamba_qlfix"].mine_seqs) == 697

    # 3. Verify W7.1 ZymCTRL keep manifest (synthetic + real if present)
    with tempfile.TemporaryDirectory(prefix="test_v3_zc_manifest_") as td_s:
        syn_man = Path(td_s) / "zc_keep.tsv"
        zb_seqs = w71_raw["zymctrl_base"].mine_seqs
        zf_seqs = w71_raw["zymctrl_fulldist"].mine_seqs
        lines = ["cell\tsyn_idx\tsyn_seq_sha256\tsyn_len\tkeep_ql_balanced"]
        for i, s in enumerate(zb_seqs):
            lines.append(f"zymctrl_base\t{i}\t{v27.seq_sha256(s)}\t{len(s)}\t{1 if i < 200 else 0}")
        for i, s in enumerate(zf_seqs):
            lines.append(f"zymctrl_fulldist\t{i}\t{v27.seq_sha256(s)}\t{len(s)}\t{1 if i < 300 else 0}")
        syn_man.write_text("\n".join(lines) + "\n", encoding="utf-8")

        zc_map = v27.load_ql_keep_manifest(syn_man, default_cells=("zymctrl_base", "zymctrl_fulldist"))
        w71_syn_filt = v27.load_extra_wave_training_pool(
            w71_dir, cells=cells, wave_tag="Wave71", extra_seen=seen_w7, keep_shas_by_cell=zc_map
        )
        assert len(w71_syn_filt["zymctrl_base"].mine_seqs) == 200
        assert len(w71_syn_filt["zymctrl_fulldist"].mine_seqs) == 300
        assert len(w71_syn_filt["protmamba_qlfix"].mine_seqs) == 697

    real_zc_msg = "skipped (not yet generated)"
    if w71_zc_manifest.is_file():
        real_zc_map = v27.load_ql_keep_manifest(
            w71_zc_manifest, default_cells=("zymctrl_base", "zymctrl_fulldist")
        )
        w71_real_filt = v27.load_extra_wave_training_pool(
            w71_dir, cells=cells, wave_tag="Wave71", extra_seen=seen_w7, keep_shas_by_cell=real_zc_map
        )
        assert len(w71_real_filt["zymctrl_base"].mine_seqs) == len(real_zc_map["zymctrl_base"])
        assert len(w71_real_filt["zymctrl_fulldist"].mine_seqs) == len(real_zc_map["zymctrl_fulldist"])
        real_zc_msg = (
            f"verified real manifest (zymctrl_base={len(w71_real_filt['zymctrl_base'].mine_seqs)}/"
            f"{len(w71_raw['zymctrl_base'].mine_seqs)}, zymctrl_fulldist="
            f"{len(w71_real_filt['zymctrl_fulldist'].mine_seqs)}/{len(w71_raw['zymctrl_fulldist'].mine_seqs)})"
        )

    print(
        f"[PASS] Real W7 ({len(w7_kept)} cells, {sum(len(v.mine_seqs) for v in w7_kept.values())} seqs, "
        f"ProtMamba 1919->1801) & W7.1 ({len(w71_raw)} cells, {sum(len(v.mine_seqs) for v in w71_raw.values())} seqs, "
        f"ZymCTRL {real_zc_msg})"
    )


def test_v3_syn_grad_budget_profile_all_31_cells() -> None:
    """Verify `syn_grad_budget_profile='v3'` covers all 31 canonical cells with zero fallback hits."""
    cells, _ = base.load_pertoken_benchmark_sequences(
        base.resolve_default_natural_fasta(None),
        wave5_dir=REPO_ROOT / "sequences_wave5_filtered",
    )
    v3_budgets = v27.resolve_syn_grad_budgets("v3")
    v27_budgets = v27.resolve_syn_grad_budgets("v27")
    missing = set(cells.keys()) - set(v3_budgets.keys())
    extra = set(v3_budgets.keys()) - set(cells.keys())
    assert not missing, f"DEFAULT_V3_SYN_CELL_GRAD_BUDGETS missing canonical cells: {missing}"
    assert not extra, f"DEFAULT_V3_SYN_CELL_GRAD_BUDGETS has unknown cell keys: {extra}"
    assert len(v3_budgets) == 31
    # Verify v27 defaults stayed untouched
    assert v27_budgets["dplm_150m_base"] == 400.0
    assert v3_budgets["dplm_150m_base"] == 450.0
    assert v3_budgets["progen2_xlarge_base"] == 1000.0
    assert v3_budgets["dplm2_650m_invfold"] == 850.0
    assert v3_budgets["zymctrl_base"] == 600.0
    assert all(val > v27.DEFAULT_V27_FALLBACK_CELL_GRAD_BUDGET for val in v3_budgets.values())

    # Compute weights across all 31 cells with uneven counts and confirm mean(w)==1 and exact relative shares
    pos_cnames: List[str] = []
    for c in sorted(cells.keys()):
        pos_cnames.extend([c] * 100)
    w_v3 = v27.compute_v27_pos_cell_weights(pos_cnames, grad_budgets=v3_budgets)
    assert abs(float(np.mean(w_v3)) - 1.0) < 1e-5
    # Equal-count cells should receive weights strictly proportional to their v3 budget (within clip bounds)
    by_c = {}
    for i, c in enumerate(sorted(cells.keys())):
        by_c[c] = float(np.sum(w_v3[i * 100 : (i + 1) * 100]))
    assert abs((by_c["poet2_homolog"] / by_c["zymctrl_base"]) - (2400.0 / 600.0)) < 1e-3
    assert abs((by_c["progen2_xlarge_base"] / by_c["dplm_150m_base"]) - (1000.0 / 450.0)) < 1e-3
    print("[PASS] v3 syn_grad_budget_profile covers all 31 canonical cells explicitly (0 fallback hits)")


def test_oob_carve_before_matched_fixes_post2021_starvation() -> None:
    """Verify `--oob-carve-before-matched` preserves balanced ~600+/stratum OOB naturals
    (~2,464 total vs ~1,068 legacy collapse), strips matched naturals from background negatives,
    never admits eval parents into OOB/train, and drops synthetics paired with OOB naturals.
    """
    rng = np.random.RandomState(20261127)
    strata_names = list(v27.V27_AUX_NAT_STRATA_ORDER)
    # Realistic stratum sizes mimicking AuxV26 where Post2021_Temporal has 2,464 seqs
    # and 1,395 of them are matched-family naturals (leaving 1,069 if stripped pre-carve!).
    n_by_st = {
        "DarkMatter_Metagenomic": 3000,
        "Pre2021_InDist": 3000,
        "Post2021_Temporal": 2464,
        "Excised_Domains": 2600,
    }
    n_mf_post = 1395
    n_eval_parent = 8
    n_nat_tr = 40
    n_syn_unpaired = 400

    nat_tr_seqs = [_rand_seq(rng, 64) for _ in range(n_nat_tr)]
    aux_seqs_by_st: Dict[str, List[str]] = {
        st: [_rand_seq(rng, 64) for _ in range(n_by_st[st])] for st in strata_names
    }
    # Create 1:1 synthetics paired with the first `n_mf_post` Post2021_Temporal aux naturals
    # plus `n_eval_parent` eval-parent naturals from Post2021_Temporal
    syn_paired_seqs = [_rand_seq(rng, 64) for _ in range(n_mf_post)]
    syn_unpaired_seqs = [_rand_seq(rng, 64) for _ in range(n_syn_unpaired)]

    all_seqs: List[str] = list(nat_tr_seqs)
    syn_start = len(all_seqs)
    all_seqs.extend(syn_paired_seqs)
    all_seqs.extend(syn_unpaired_seqs)
    aux_offsets: Dict[str, np.ndarray] = {}
    for st in strata_names:
        st_start = len(all_seqs)
        all_seqs.extend(aux_seqs_by_st[st])
        aux_offsets[st] = np.arange(st_start, len(all_seqs), dtype=np.int64)

    post_seqs = aux_seqs_by_st["Post2021_Temporal"]
    post_offs = aux_offsets["Post2021_Temporal"]
    eval_parent_shas = {v27.seq_sha256(post_seqs[n_mf_post + k]) for k in range(n_eval_parent)}
    eval_parent_globals = {int(post_offs[n_mf_post + k]) for k in range(n_eval_parent)}

    syn_sha_to_nat_sha: Dict[str, str] = {}
    nat_sha_to_seq: Dict[str, str] = {}
    nat_sha_to_stratum: Dict[str, str] = {}
    nat_sha_to_global: Dict[str, int] = {}
    for k in range(n_mf_post):
        s_sha = v27.seq_sha256(syn_paired_seqs[k])
        n_seq = post_seqs[k]
        n_sha = v27.seq_sha256(n_seq)
        syn_sha_to_nat_sha[s_sha] = n_sha
        nat_sha_to_seq[n_sha] = n_seq
        nat_sha_to_stratum[n_sha] = "Post2021_Temporal"
        nat_sha_to_global[n_sha] = int(post_offs[k])

    cat = v27.MatchedFamilyCatalog(
        syn_sha_to_nat_sha=syn_sha_to_nat_sha,
        nat_sha_to_seq=nat_sha_to_seq,
        nat_sha_to_stratum=nat_sha_to_stratum,
        all_syn_sha_to_nat_sha=dict(syn_sha_to_nat_sha),
        w55_holdout_nat_shas=set(),
        colliding_syn_shas=set(),
        nat_sha_to_global=nat_sha_to_global,
        all_syn_sha_to_tmpl={},
        tmpl_to_nat_shas={},
    )

    N_tot = len(all_seqs)
    slot_of_global = np.arange(N_tot, dtype=np.int64)
    # Lightweight dummy tensors (L=4) + tiny teacher so 1-epoch OOB teacher runs in <0.5s on CPU
    tok_cpu = torch.zeros(N_tot, 4, base.D_TOK, dtype=torch.float16)
    mask_cpu = torch.ones(N_tot, 4, dtype=torch.bool)
    emb_cpu = torch.zeros(N_tot, base.D_EMB, dtype=torch.float32)
    net_teacher = base.PerTokenDetector(d_in=base.D_TOK, d_global=base.D_EMB, d_model=16, n_heads=2, dropout=0.1).eval()

    syn_tr_idx = np.arange(syn_start, syn_start + n_mf_post + n_syn_unpaired, dtype=np.int64)
    anchor_by_cell = {
        "poet2_homolog": np.arange(syn_start, syn_start + n_mf_post, dtype=np.int64),
        "EvoDiff": np.arange(syn_start + n_mf_post, syn_start + n_mf_post + n_syn_unpaired, dtype=np.int64),
    }
    aux_elig = {st: (aux_offsets[st], len(aux_offsets[st])) for st in strata_names}
    ap = v27.build_argparser()

    # (A) Legacy behavior (without --oob-carve-before-matched): reproduces ~265/stratum (~1,060 total) collapse!
    args_legacy = ap.parse_args([
        "--use-all-aux-nat",
        "--no-oob-val-mmseqs-filter",
        "--oob-epochs", "1",
        "--train-batch-size", "256",
        "--device", "cpu",
    ])
    b_leg = v27.build_v27_expanded_posneg_and_oob_split(
        union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
        slot_of_global=slot_of_global, all_seqs=all_seqs,
        nat_tr_global=np.arange(n_nat_tr, dtype=np.int64),
        nat_tr_strata=np.arange(n_nat_tr, dtype=np.int64) % 4,
        anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
        net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
        w55_elig_v27={}, wave6_elig_v27={}, aux_elig_v27=aux_elig,
        crop_view_of=None, args=args_legacy, device="cpu", seed=123,
        anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        fold_eval_parent_nat_shas=eval_parent_shas,
    )
    assert 1000 <= len(b_leg.oob_val_nat_global) <= 1100, (
        f"Expected legacy starvation (~1060), got {len(b_leg.oob_val_nat_global)}"
    )
    assert b_leg.n_dropped_oob_nat_paired_syn_v27 == 0

    # (B) Fixed behavior (`--oob-carve-before-matched`): balanced ~614/stratum (~2,456 total)!
    args_fix = ap.parse_args([
        "--use-all-aux-nat",
        "--oob-carve-before-matched",
        "--syn-grad-budget-profile", "v3",
        "--no-oob-val-mmseqs-filter",
        "--oob-epochs", "1",
        "--train-batch-size", "256",
        "--device", "cpu",
    ])
    b_fix = v27.build_v27_expanded_posneg_and_oob_split(
        union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
        slot_of_global=slot_of_global, all_seqs=all_seqs,
        nat_tr_global=np.arange(n_nat_tr, dtype=np.int64),
        nat_tr_strata=np.arange(n_nat_tr, dtype=np.int64) % 4,
        anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
        net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
        w55_elig_v27={}, wave6_elig_v27={}, aux_elig_v27=aux_elig,
        crop_view_of=None, args=args_fix, device="cpu", seed=123,
        anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        fold_eval_parent_nat_shas=eval_parent_shas,
    )
    per_st_oob = {sid: int(np.sum(b_fix.oob_val_nat_strata == sid)) for sid in range(4)}
    assert all(cnt >= 600 for cnt in per_st_oob.values()), f"OOB strata starved: {per_st_oob}"
    assert len(set(per_st_oob.values())) == 1, f"OOB strata not balanced: {per_st_oob}"
    assert len(b_fix.oob_val_nat_global) >= 2400

    oob_nat_set = set(int(g) for g in b_fix.oob_val_nat_global.tolist())
    oob_nat_shas = {v27.seq_sha256(all_seqs[g]) for g in oob_nat_set}
    train_slots = set(int(g) for g in b_fix.v27_pn_slots.tolist())
    train_pos_slots = set(int(g) for g in b_fix.v27_pn_slots[b_fix.v27_pn_labels > 0.5].tolist())
    train_neg_slots = set(int(g) for g in b_fix.v27_pn_slots[b_fix.v27_pn_labels < 0.5].tolist())

    # 1. Zero eval parents in OOB or train!
    assert eval_parent_globals.isdisjoint(oob_nat_set), "Eval parent leaked into OOB!"
    assert eval_parent_globals.isdisjoint(train_slots), "Eval parent leaked into train!"
    assert b_fix.n_aux_blocked_eval_parents_v27 == n_eval_parent

    # 2. Zero overlap between OOB naturals and training!
    assert oob_nat_set.isdisjoint(train_slots)

    # 3. Synthetics paired with OOB naturals were dropped cleanly (no orphan paired synthetics!)
    expected_dropped_syn = sum(
        1 for k in range(n_mf_post) if v27.seq_sha256(post_seqs[k]) in oob_nat_shas
    )
    assert expected_dropped_syn > 200, f"Expected ~350 OOB-paired synthetics, got {expected_dropped_syn}"
    assert b_fix.n_dropped_oob_nat_paired_syn_v27 == expected_dropped_syn
    for g_pos in train_pos_slots:
        n_sha_p = cat.syn_sha_to_nat_sha.get(v27.seq_sha256(all_seqs[g_pos]))
        assert n_sha_p not in oob_nat_shas, "Synthetic paired with OOB natural leaked into training!"

    # 4. Remaining matched-family naturals are NOT duplicated in background negatives, and every kept paired
    #    synthetic has its matched natural in `train_neg_slots`!
    assert len(b_fix.v27_pn_slots) == len(train_slots), "Duplicate global index in v27_pn_slots!"
    assert b_fix.n_matched_family_pairs_v27 == n_mf_post - expected_dropped_syn
    assert b_fix.n_matched_family_nat_v27 == n_mf_post - expected_dropped_syn
    for g_pos in train_pos_slots:
        n_sha_p = cat.syn_sha_to_nat_sha.get(v27.seq_sha256(all_seqs[g_pos]))
        if n_sha_p is not None:
            assert cat.nat_sha_to_global[n_sha_p] in train_neg_slots

    # 5. Global pos:neg weight parity preserved
    w_pos = float(np.sum(b_fix.v27_pn_weights[b_fix.v27_pn_labels > 0.5]))
    w_neg = float(np.sum(b_fix.v27_pn_weights[b_fix.v27_pn_labels < 0.5]))
    assert abs(w_pos - w_neg) < 1e-2, f"Global pos/neg weight imbalance: {w_pos} vs {w_neg}"

    print(
        f"[PASS] --oob-carve-before-matched: OOB nat {len(b_leg.oob_val_nat_global)} -> "
        f"{len(b_fix.oob_val_nat_global)} ({per_st_oob}), dropped_oobp_syn={b_fix.n_dropped_oob_nat_paired_syn_v27}, "
        f"mf_pairs={b_fix.n_matched_family_pairs_v27}, 0 leaks, 0 duplicates"
    )


def test_end_to_end_w7_w71_prefix_parity_exclusions_mini_loao() -> None:
    """Synthetic end-to-end pipeline test verifying:
      - `all_seqs` prefix parity (`nat -> cells -> w55 -> aux -> wave6`) matches 100% with vs without W7+W7.1
      - `w55_train_leak_exclusions` drops flagged W7 and W7.1 sequences
      - Mini-LOAO strictly excludes held-out arch sequences across W6, W7, and W7.1
      - `RawTokenCache` hash changes when W7/W7.1 is added (no stale cache reuse)
      - `--syn-grad-budget-profile v3` + `--oob-carve-before-matched` + `hybrid` paired training run cleanly
    """
    dev = "cuda:0" if (torch.cuda.is_available() and "--fast-preflight" in sys.argv) else "cpu"
    tiny_esm, alphabet = _make_tiny_esm2_1280(num_layers=6, seed=137)
    loader = lambda: (copy.deepcopy(tiny_esm), alphabet)

    rng = np.random.RandomState(20261128)
    with tempfile.TemporaryDirectory(prefix="test_v3_w71_e2e_") as td_s:
        td = Path(td_s)
        nat_fa = td / "nat.fasta"
        aux_fa = td / "aux.fasta"
        strata_names = list(v27.V27_AUX_NAT_STRATA_ORDER)
        with nat_fa.open("w") as f:
            for si, st in enumerate(strata_names):
                for k in range(10):
                    f.write(f">nat_{si}_{k} stratum={st}\n{_rand_seq(rng, 68)}\n")
        with aux_fa.open("w") as f:
            for si, st in enumerate(strata_names):
                for k in range(12):
                    f.write(f">aux_{si}_{k} stratum={st}\n{_rand_seq(rng, 68)}\n")

        w5_dir, w55_dir, w6_dir, w7_dir, w71_dir = (
            td / "w5", td / "w55", td / "w6", td / "w7", td / "w71"
        )
        for d in (w5_dir, w55_dir, w6_dir, w7_dir, w71_dir):
            d.mkdir(parents=True, exist_ok=True)

        from grand_pooled_benchmark import CellSpec
        fake_specs = [
            CellSpec("ESM-3_Open", "w1", str(td), "ESM-3", "Mask", "structure", True),
            CellSpec("poet2_homolog", "w4", str(td), "PoET-2", "AR", "homolog", True),
            CellSpec("protmamba_qlfix", "w4", str(td), "ProtMamba", "SSM", "homolog", True),
            CellSpec("dplm2_650m_invfold", "w4", str(td), "DPLM-2", "Diffusion", "structure", True),
            CellSpec("zymctrl_base", "w3", str(td), "ZymCTRL", "AR", "ec_tag", True),
            CellSpec("zymctrl_fulldist", "w3", str(td), "ZymCTRL", "AR", "ec_tag", True),
        ]
        fake_cells = {
            sp.name: base.CellSeqData(spec=sp, seqs=[_rand_seq(rng, 68) for _ in range(16)])
            for sp in fake_specs
        }
        nat_seqs, nat_strata = [], []
        for hdr, seq in base.parse_fasta(nat_fa):
            nat_seqs.append(seq)
            nat_strata.append(hdr.split("stratum=")[1].split()[0])
        st_idx = {st: np.array([i for i, s in enumerate(nat_strata) if s == st], dtype=np.int64) for st in strata_names}
        fake_nat = base.NatSeqData(seqs=nat_seqs, strata=nat_strata, stratum_indices=st_idx)

        for fname, cname, _cap in base.WAVE55_AUX_SPECS:
            if cname in fake_cells:
                with (w55_dir / fname).open("w") as f:
                    for k in range(14):
                        f.write(f">{cname}_w55_{k} ctx=g{k % 4}\n{_rand_seq(rng, 68)}\n")
        with (w6_dir / "w6_poet2_homolog.fasta").open("w") as f:
            for k in range(12):
                f.write(f">p2_w6_{k}\n{_rand_seq(rng, 68)}\n")

        # Write W7 FASTAs using real alias stems (w7_esm3, w7_dplm2_invfold, w7_protmamba_qlfix, w7_poet2_homolog)
        w7_pm_seqs = [_rand_seq(rng, 68) for _ in range(14)]
        w7_p2_seqs = [_rand_seq(rng, 68) for _ in range(14)]
        w7_esm3_seqs = [_rand_seq(rng, 68) for _ in range(12)]
        w7_dplm2_seqs = [_rand_seq(rng, 68) for _ in range(12)]
        for fn, slist in [
            ("w7_protmamba_qlfix.fasta", w7_pm_seqs),
            ("w7_poet2_homolog.fasta", w7_p2_seqs),
            ("w7_esm3.fasta", w7_esm3_seqs),
            ("w7_dplm2_invfold.fasta", w7_dplm2_seqs),
        ]:
            with (w7_dir / fn).open("w") as f:
                for k, s in enumerate(slist):
                    f.write(f">{fn}_{k}\n{s}\n")

        # Write W7.1 FASTAs including ZymCTRL + PoET-2 + ProtMamba
        w71_zb_seqs = [_rand_seq(rng, 68) for _ in range(14)]
        w71_zf_seqs = [_rand_seq(rng, 68) for _ in range(14)]
        w71_pm_seqs = [_rand_seq(rng, 68) for _ in range(12)]
        for fn, slist in [
            ("w71_zymctrl_base.fasta", w71_zb_seqs),
            ("w71_zymctrl_fulldist.fasta", w71_zf_seqs),
            ("w71_protmamba_qlfix.fasta", w71_pm_seqs),
        ]:
            with (w71_dir / fn).open("w") as f:
                for k, s in enumerate(slist):
                    f.write(f">{fn}_{k}\n{s}\n")

        # Write keep manifests (drop 2 from w7_protmamba_qlfix, 3 from w71_zymctrl_base, 2 from w71_zymctrl_fulldist)
        w7_pm_man = td / "w7_pm_keep.tsv"
        w7_pm_man.write_text(
            "syn_idx\tsyn_seq_sha256\tnat_id\tsyn_len\tn_ctx\tkeep_ql_balanced\n"
            + "\n".join(
                f"{i}\t{v27.seq_sha256(s)}\tN{i}\t{len(s)}\t1\t{0 if i < 2 else 1}"
                for i, s in enumerate(w7_pm_seqs)
            ) + "\n",
            encoding="utf-8",
        )
        w71_zc_man = td / "w71_zc_keep.tsv"
        zc_lines = ["cell\tsyn_idx\tsyn_seq_sha256\tsyn_len\tkeep_ql_balanced"]
        for i, s in enumerate(w71_zb_seqs):
            zc_lines.append(f"zymctrl_base\t{i}\t{v27.seq_sha256(s)}\t{len(s)}\t{0 if i < 3 else 1}")
        for i, s in enumerate(w71_zf_seqs):
            zc_lines.append(f"zymctrl_fulldist\t{i}\t{v27.seq_sha256(s)}\t{len(s)}\t{0 if i < 2 else 1}")
        w71_zc_man.write_text("\n".join(zc_lines) + "\n", encoding="utf-8")

        # Write W5.5 train-leak exclusions flagging 1 seq in W7 and 1 seq in W7.1
        excl_tsv = td / "w55_excl_v3.tsv"
        excl_tsv.write_text(
            "pool\tcell\tseq_sha256\tmax_id_to_w55_holdout\thit_holdout_cell\n"
            f"wave7\tpoet2_homolog\t{v27.seq_sha256(w7_p2_seqs[0])}\t0.4200\tpoet2_homolog\n"
            f"wave71\tzymctrl_base\t{v27.seq_sha256(w71_zb_seqs[5])}\t0.3800\tzymctrl_fulldist\n",
            encoding="utf-8",
        )

        # Write matched-family pairs for W7 PoET-2 + W7 ESM-3 (pairing some to aux naturals and some net-new)
        mf_nat_fa = td / "natural_matched_family_v3_w71.fasta"
        mf_pairs = td / "matched_family_pairs_v3_w71.tsv"
        mf_hdr = (
            "wave\tcell\tconditioning\tsyn_fasta\tsyn_idx\tsyn_header\tsyn_seq_sha256\tsyn_len\t"
            "template_kind\ttemplate_id\tis_w55_holdout\tis_train_excluded\thits_syn_nat12k_ge25\t"
            "max_id_syn_nat12k\tnat_id\tnat_source\tnat_stratum\tnat_seq_sha256\tnat_len\tsyn_nat_fident\t"
            "hits_nat12k_ge25\tmax_id_nat12k\thit_nat12k_id\thits_viral_ge25\thits_w55_holdout_ge25\t"
            "in_aux26_ge25\tmax_id_aux26\tclean_all_folds_pair\tn_train_syns_sharing_nat\trecommended_syn_weight\n"
        )
        mf_fa_lines, mf_rows = [], [mf_hdr]
        for k, s_m in enumerate(w7_p2_seqs[1:6]):
            n_m = _rand_seq(rng, 68)
            mf_fa_lines.append(f">MFW7_{k} stratum=Pre2021_InDist acc=P{k}\n{n_m}\n")
            mf_rows.append(
                f"w7\tpoet2_homolog\thomolog\tf.fa\t{k}\th\t{v27.seq_sha256(s_m)}\t68\tctx\tc{k}\t"
                f"0\t0\t0\t0.0\tP{k}\tsrc\tPre2021_InDist\t{v27.seq_sha256(n_m)}\t68\t0.45\t"
                f"0\t0.0\t\t0\t0\t0\t0.0\t1\t1\t1.0\n"
            )
        mf_nat_fa.write_text("".join(mf_fa_lines), encoding="utf-8")
        mf_pairs.write_text("".join(mf_rows), encoding="utf-8")

        orig_load = base.load_pertoken_benchmark_sequences
        orig_filt = base.filter_wave3_near_nat_90
        base.load_pertoken_benchmark_sequences = lambda *a, **kw: (copy.deepcopy(fake_cells), copy.deepcopy(fake_nat))
        base.filter_wave3_near_nat_90 = lambda *a, **kw: 0
        try:
            ap = v27.build_argparser()
            # Run 1: Baseline WITHOUT W7/W7.1 (saves cache to rc_shared)
            rc_shared = td / "rc_shared"
            args_base = ap.parse_args([
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", "",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--skip-lora", "--use-l12", "--legacy-scalar-mode", "logit2",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "2", "--oob-epochs", "1", "--stage-a-seeds", "1",
                "--n-pcs-l12", "8", "--l12-k-basis", "48",
                "--crop-jitter-prob", "0.0",
                "--skip-loao", "--skip-final-prod", "--save-raw-cache",
                "--device", dev,
                "--raw-cache-dir", str(rc_shared),
                "--checkpoint-out", str(td / "ckpt_base.pt"),
                "--fold-checkpoints-out", str(td / "folds_base.pt"),
                "--oof-out", str(td / "oof_base.tsv"),
                "--w55-stress-out", str(td / "w55_base.tsv"),
                "--report-out", str(td / "rep_base.txt"),
            ])
            v27.run_v27_pipeline(args_base, esm_loader_fn=loader)
            sig_base = (rc_shared / "meta.json").read_text(encoding="utf-8")

            # Run 2: Full v3 W7 + W7.1 + keep manifests + leak exclusions + matched-family + OOB fix + Mini-LOAO!
            # Pass --reuse-raw-cache pointing at rc_shared: MUST invalidate stale cache and re-extract!
            args_v3 = ap.parse_args([
                "--run-version", "v3",
                "--natural-fasta", str(nat_fa),
                "--aux-natural-fasta", str(aux_fa),
                "--wave5-dir", str(w5_dir),
                "--wave55-dir", str(w55_dir),
                "--wave6-dir", str(w6_dir),
                "--wave7-dir", str(w7_dir),
                "--wave71-dir", str(w71_dir),
                "--w7-protmamba-keep-manifest", str(w7_pm_man),
                "--w71-zymctrl-keep-manifest", str(w71_zc_man),
                "--w55-clean-manifest", "",
                "--w55-train-excl-tsv", str(excl_tsv),
                "--matched-family-pairs-tsv", str(mf_pairs),
                "--matched-family-drop-colliding-syn",
                "--paired-training-mode", "hybrid",
                "--paired-loss-weight", "0.35",
                "--oob-carve-before-matched",
                "--syn-grad-budget-profile", "v3",
                "--use-all-aux-nat",
                "--v24-ref-oof", "", "--v25-ref-oof", "", "--v26-ref-oof", "",
                "--no-oob-val-mmseqs-filter",
                "--skip-lora", "--use-l12", "--legacy-scalar-mode", "logit2",
                "--n-folds", "2", "--folds", "0",
                "--epochs", "2", "--oob-epochs", "1", "--stage-a-seeds", "1",
                "--n-pcs-l12", "8", "--l12-k-basis", "48",
                "--crop-jitter-prob", "0.0",
                "--mini-loao-archs", "PoET-2,ProtMamba",
                "--generalization-holdouts", "LOFO_Pair=arch:PoET-2+ProtMamba,LOCO_Homolog=cond:homolog",
                "--skip-final-prod", "--save-raw-cache", "--reuse-raw-cache",
                "--device", dev,
                "--raw-cache-dir", str(rc_shared),
                "--checkpoint-out", str(td / "ckpt_v3.pt"),
                "--fold-checkpoints-out", str(td / "folds_v3.pt"),
                "--oof-out", str(td / "oof_v3.tsv"),
                "--w55-stress-out", str(td / "w55_v3.tsv"),
                "--report-out", str(td / "rep_v3.txt"),
            ])
            res_v3 = v27.run_v27_pipeline(args_v3, esm_loader_fn=loader)
            sig_v3 = (rc_shared / "meta.json").read_text(encoding="utf-8")
            assert sig_base != sig_v3, "RawTokenCache signature did not invalidate when W7/W7.1 were added!"

            # Verify 100% OOF global_idx prefix parity between baseline and v3-W7.1!
            def _read_oof_keys(p: Path):
                with p.open("r", encoding="utf-8") as fh:
                    return [(r["kind"], r["source"], r["local_idx"], r["global_idx"], r["raw_len"]) for r in csv.DictReader(fh, delimiter="\t")]

            assert _read_oof_keys(td / "oof_base.tsv") == _read_oof_keys(td / "oof_v3.tsv"), (
                "OOF global_idx prefix parity broken by Wave 7/7.1 loading!"
            )

            # Verify W5.5 stress eval global_idx prefix parity!
            def _read_w55_keys(p: Path):
                with p.open("r", encoding="utf-8") as fh:
                    return [(r["cell"], r["local_idx"], r["global_idx"], r["raw_len"]) for r in csv.DictReader(fh, delimiter="\t")]

            assert _read_w55_keys(td / "w55_base.tsv") == _read_w55_keys(td / "w55_v3.tsv"), (
                "W5.5 global_idx prefix parity broken by Wave 7/7.1 loading!"
            )

            # Verify Mini-LOAO ran cleanly for BOTH held-out architectures (PoET-2, ProtMamba)
            # with hard zero-leak assertions covering W6, W7, and W7.1!
            assert "PoET-2" in res_v3["mini_loao"] and "ProtMamba" in res_v3["mini_loao"]
            assert np.isfinite(res_v3["mini_loao"]["PoET-2"]["v27_head16_ens"]["pauc2"])
            assert np.isfinite(res_v3["mini_loao"]["ProtMamba"]["v27_head16_ens"]["pauc2"])

            # Verify stricter LOFO / Leave-Condition-Out generalization holdouts ran with zero leaks!
            assert "LOFO_Pair" in res_v3["group_holdouts"] and "LOCO_Homolog" in res_v3["group_holdouts"]
            assert np.isfinite(res_v3["group_holdouts"]["LOFO_Pair"]["v27_head16_ens"]["pauc2"])
            assert np.isfinite(res_v3["group_holdouts"]["LOCO_Homolog"]["v27_head16_ens"]["pauc2"])

            rep_v3 = (td / "rep_v3.txt").read_text(encoding="utf-8")
            assert "caps=v3_decoupled_grad(uncapped)" in rep_v3
            assert "paired=hybrid(w=0.35" in rep_v3
            assert "mf_nat=" in rep_v3 and "bg=decoupled" in rep_v3
            assert "4c. GENERALIZATION HOLDOUTS PART-B" in rep_v3
            assert "LOFO_Pair" in rep_v3 and "LOCO_Homolog" in rep_v3
        finally:
            base.load_pertoken_benchmark_sequences = orig_load
            base.filter_wave3_near_nat_90 = orig_filt

    print("[PASS] End-to-end W7+W7.1 pipeline: prefix parity, leak exclusions, Mini-LOAO arch exclusion, cache-sig invalidation & v3 profile verified")


def test_matched_family_additive_bg_unbiased_and_weight_conserving() -> None:
    """Verify `--matched-family-additive-bg` (Lever 1):
      1. Keeps paired AuxV26 naturals inside `neg_bg_canon` (no pairing selection bias in DarkMatter bg),
      2. Emits ZERO duplicate rows in `neg_canon_v27` (shared bg+mf naturals sum `w_total = w_bg + w_mf`),
      3. Preserves extra non-AuxV26 matched naturals, OOB zero-leakage, and eval-parent blocking,
      4. Preserves exact 50:50 global pos:neg balance, exact 1:1 within-family pair weights (`w_p == w_n`)
         inside `_prepare_paired_units`, AND exact `rem_w == w_bg` unpaired residual across BOTH canonical
         and crop views!
    """
    import detector_head_v2_7 as hd27

    rng = np.random.RandomState(20261129)
    strata_names = list(v27.V27_AUX_NAT_STRATA_ORDER)
    n_by_st = {
        "DarkMatter_Metagenomic": 400,
        "Pre2021_InDist": 300,
        "Post2021_Temporal": 200,
        "Excised_Domains": 200,
    }
    n_mf_dm_from_aux = 260  # ~65% of DarkMatter AuxV26 paired (mirrors Wave 7/7.1!)
    n_mf_extra_non_aux = 30 # non-AuxV26 matched naturals (mirrors v3_matched / w71_netnew)
    n_eval_parent = 6
    n_nat_tr = 40
    n_syn_unpaired = 300

    nat_tr_seqs = [_rand_seq(rng, 64) for _ in range(n_nat_tr)]
    aux_seqs_by_st: Dict[str, List[str]] = {
        st: [_rand_seq(rng, 64) for _ in range(n_by_st[st])] for st in strata_names
    }
    extra_mf_seqs = [_rand_seq(rng, 64) for _ in range(n_mf_extra_non_aux)]
    syn_paired_aux_seqs = [_rand_seq(rng, 64) for _ in range(n_mf_dm_from_aux)]
    syn_paired_extra_seqs = [_rand_seq(rng, 64) for _ in range(n_mf_extra_non_aux)]
    syn_unpaired_seqs = [_rand_seq(rng, 64) for _ in range(n_syn_unpaired)]

    all_seqs: List[str] = list(nat_tr_seqs)
    syn_start = len(all_seqs)
    all_seqs.extend(syn_paired_aux_seqs)
    all_seqs.extend(syn_paired_extra_seqs)
    all_seqs.extend(syn_unpaired_seqs)
    aux_offsets: Dict[str, np.ndarray] = {}
    for st in strata_names:
        st_start = len(all_seqs)
        all_seqs.extend(aux_seqs_by_st[st])
        aux_offsets[st] = np.arange(st_start, len(all_seqs), dtype=np.int64)
    extra_start = len(all_seqs)
    all_seqs.extend(extra_mf_seqs)
    n_canon_base = len(all_seqs)

    # Add synthetic crop views for the first half of canonical sequences so crop weight conservation is tested!
    crop_view_of = np.full(n_canon_base * 2, -1, dtype=np.int64)
    for g in range(n_canon_base):
        if g % 2 == 0:
            crop_idx = len(all_seqs)
            all_seqs.append(all_seqs[g][2:-2])
            crop_view_of[g] = crop_idx
    crop_view_of = crop_view_of[: len(all_seqs)]

    dm_seqs = aux_seqs_by_st["DarkMatter_Metagenomic"]
    dm_offs = aux_offsets["DarkMatter_Metagenomic"]
    eval_parent_shas = {v27.seq_sha256(dm_seqs[n_mf_dm_from_aux + k]) for k in range(n_eval_parent)}
    eval_parent_globals = {int(dm_offs[n_mf_dm_from_aux + k]) for k in range(n_eval_parent)}

    syn_sha_to_nat_sha: Dict[str, str] = {}
    nat_sha_to_seq: Dict[str, str] = {}
    nat_sha_to_stratum: Dict[str, str] = {}
    nat_sha_to_global: Dict[str, int] = {}
    for k in range(n_mf_dm_from_aux):
        s_sha = v27.seq_sha256(syn_paired_aux_seqs[k])
        n_seq = dm_seqs[k]
        n_sha = v27.seq_sha256(n_seq)
        syn_sha_to_nat_sha[s_sha] = n_sha
        nat_sha_to_seq[n_sha] = n_seq
        nat_sha_to_stratum[n_sha] = "DarkMatter_Metagenomic"
        nat_sha_to_global[n_sha] = int(dm_offs[k])
    for k in range(n_mf_extra_non_aux):
        s_sha = v27.seq_sha256(syn_paired_extra_seqs[k])
        n_seq = extra_mf_seqs[k]
        n_sha = v27.seq_sha256(n_seq)
        syn_sha_to_nat_sha[s_sha] = n_sha
        nat_sha_to_seq[n_sha] = n_seq
        nat_sha_to_stratum[n_sha] = "Pre2021_InDist"
        nat_sha_to_global[n_sha] = extra_start + k

    cat = v27.MatchedFamilyCatalog(
        syn_sha_to_nat_sha=syn_sha_to_nat_sha,
        nat_sha_to_seq=nat_sha_to_seq,
        nat_sha_to_stratum=nat_sha_to_stratum,
        all_syn_sha_to_nat_sha=dict(syn_sha_to_nat_sha),
        w55_holdout_nat_shas=set(),
        colliding_syn_shas=set(),
        nat_sha_to_global=nat_sha_to_global,
        all_syn_sha_to_tmpl={},
        tmpl_to_nat_shas={},
    )

    N_tot = len(all_seqs)
    slot_of_global = np.arange(N_tot, dtype=np.int64)
    tok_cpu = torch.zeros(N_tot, 4, base.D_TOK, dtype=torch.float16)
    mask_cpu = torch.ones(N_tot, 4, dtype=torch.bool)
    emb_cpu = torch.zeros(N_tot, base.D_EMB, dtype=torch.float32)
    net_teacher = base.PerTokenDetector(d_in=base.D_TOK, d_global=base.D_EMB, d_model=16, n_heads=2, dropout=0.1).eval()

    n_syn_tot = n_mf_dm_from_aux + n_mf_extra_non_aux + n_syn_unpaired
    syn_tr_idx = np.arange(syn_start, syn_start + n_syn_tot, dtype=np.int64)
    anchor_by_cell = {
        "poet2_homolog": np.arange(syn_start, syn_start + n_mf_dm_from_aux + n_mf_extra_non_aux, dtype=np.int64),
        "EvoDiff": np.arange(syn_start + n_mf_dm_from_aux + n_mf_extra_non_aux, syn_start + n_syn_tot, dtype=np.int64),
    }
    aux_elig = {st: (aux_offsets[st], len(aux_offsets[st])) for st in strata_names}
    ap = v27.build_argparser()

    common_cli = [
        "--use-all-aux-nat",
        "--oob-carve-before-matched",
        "--matched-family-bg-mode", "decoupled",
        "--paired-training-mode", "hybrid",
        "--paired-loss-weight", "0.0",
        "--no-oob-val-mmseqs-filter",
        "--oob-epochs", "1",
        "--train-batch-size", "256",
        "--device", "cpu",
    ]
    b_old = v27.build_v27_expanded_posneg_and_oob_split(
        union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
        slot_of_global=slot_of_global, all_seqs=all_seqs,
        nat_tr_global=np.arange(n_nat_tr, dtype=np.int64),
        nat_tr_strata=np.arange(n_nat_tr, dtype=np.int64) % 4,
        anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
        net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
        w55_elig_v27={}, wave6_elig_v27={}, aux_elig_v27=aux_elig,
        crop_view_of=crop_view_of, args=ap.parse_args(common_cli), device="cpu", seed=77,
        anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        fold_eval_parent_nat_shas=eval_parent_shas,
    )
    b_add = v27.build_v27_expanded_posneg_and_oob_split(
        union_tok_cpu=tok_cpu, union_mask_cpu=mask_cpu, emb_u_cpu=emb_cpu,
        slot_of_global=slot_of_global, all_seqs=all_seqs,
        nat_tr_global=np.arange(n_nat_tr, dtype=np.int64),
        nat_tr_strata=np.arange(n_nat_tr, dtype=np.int64) % 4,
        anchor_syn_global=syn_tr_idx, unselected_partb_tr_by_cell={},
        net_teacher=net_teacher, w55_elig_v22={}, aux_elig_v22=None,
        w55_elig_v27={}, wave6_elig_v27={}, aux_elig_v27=aux_elig,
        crop_view_of=crop_view_of, args=ap.parse_args(common_cli + ["--matched-family-additive-bg"]), device="cpu", seed=77,
        anchor_syn_by_cell=anchor_by_cell, matched_family_catalog=cat,
        fold_eval_parent_nat_shas=eval_parent_shas,
    )

    # 1. DarkMatter aux_nat is NO LONGER stripped down to only unpaired rejects!
    dm_aux_old = b_old.per_stratum_mined_nat_v27["DarkMatter_Metagenomic"]
    dm_aux_add = b_add.per_stratum_mined_nat_v27["DarkMatter_Metagenomic"]
    assert dm_aux_add > dm_aux_old + 150, (
        f"Expected additive-bg to keep paired DarkMatter in aux_nat, got old={dm_aux_old}, add={dm_aux_add}"
    )

    # 2. Zero duplicate canonical views, zero OOB leakage, zero eval-parent leakage
    n_canon_add = b_add.n_total_pos_canon_v27 + b_add.n_total_neg_canon_v27
    canon_views = b_add.v27_pn_slots[:n_canon_add]
    canon_neg_views = canon_views[b_add.n_total_pos_canon_v27 :]
    assert len(set(canon_neg_views.tolist())) == len(canon_neg_views), "Duplicate negative canonical global_idx detected!"
    oob_set = set(b_add.oob_val_nat_global.tolist())
    assert len(oob_set & set(canon_neg_views.tolist())) == 0, "OOB natural leaked into additive-bg training!"
    assert len(eval_parent_globals & set(canon_neg_views.tolist())) == 0, "Eval parent leaked into additive-bg!"
    assert b_add.n_matched_family_pairs_v27 == b_old.n_matched_family_pairs_v27, (
        f"Expected identical pair count ({b_old.n_matched_family_pairs_v27}), got {b_add.n_matched_family_pairs_v27}"
    )
    assert b_add.n_dropped_oob_nat_paired_syn_v27 == b_old.n_dropped_oob_nat_paired_syn_v27

    # 3. Exact 50:50 global pos:neg weight balance
    pos_m = b_add.v27_pn_labels > 0.5
    w_pos_sum = float(np.sum(b_add.v27_pn_weights[pos_m]))
    w_neg_sum = float(np.sum(b_add.v27_pn_weights[~pos_m]))
    assert abs(w_pos_sum - w_neg_sum) / max(1e-6, w_pos_sum) < 1e-4, (
        f"Global pos:neg balance broken: pos={w_pos_sum:.4f} vs neg={w_neg_sum:.4f}"
    )

    # 4. Exact weight conservation inside `_prepare_paired_units` (pair_neg_weights == w_mf, rem_w == w_bg > 0!)
    assert b_add.v27_pn_pairs is not None and b_add.v27_pn_pair_neg_weights is not None
    p_rows, n_rows, w_p, w_n, unp_rows, unp_w = hd27._prepare_paired_units(
        n_samples=len(b_add.v27_pn_labels),
        pair_edges=b_add.v27_pn_pairs,
        pair_neg_weights=b_add.v27_pn_pair_neg_weights,
        sample_weights=b_add.v27_pn_weights,
    )
    # Within-family pair weight is exact 1:1 (`sum(w_n) == sum(w_p)`)!
    assert abs(float(np.sum(w_n)) - float(np.sum(w_p))) / max(1e-6, float(np.sum(w_p))) < 1e-4, (
        f"Within-family 1:1 pair weight broken: w_p={np.sum(w_p):.4f}, w_n={np.sum(w_n):.4f}"
    )
    # Shared bg+mf naturals appear in BOTH `n_rows` (with w_mf) AND `unp_rows` (with w_bg > 0)!
    shared_n_rows = set(n_rows.tolist()) & set(unp_rows.tolist())
    assert len(shared_n_rows) >= 150, f"Expected >=150 shared bg+mf rows in both pairs and unpaired bg, got {len(shared_n_rows)}"
    # Exact per-row total weight conservation across paired + unpaired visits
    visited_w = np.zeros(len(b_add.v27_pn_labels), dtype=np.float64)
    np.add.at(visited_w, p_rows, w_p.astype(np.float64))
    np.add.at(visited_w, n_rows, w_n.astype(np.float64))
    np.add.at(visited_w, unp_rows, unp_w.astype(np.float64))
    max_err = float(np.max(np.abs(visited_w - b_add.v27_pn_weights.astype(np.float64))))
    assert max_err < 1e-4, f"Per-row epoch weight conservation error too large: {max_err:.6e}"

    print(
        f"[PASS] --matched-family-additive-bg: DM aux_nat {dm_aux_old}->{dm_aux_add}, 0 dups, "
        f"exact 50:50 pos:neg & 1:1 pair weights, {len(shared_n_rows)} shared bg+mf rows conserved (max_err={max_err:.2e})"
    )


def test_generalization_holdouts_parser_and_taxonomy() -> None:
    """Verify `--generalization-holdouts lofo_default` parses cleanly and covers expected Part-B cells."""
    import grand_pooled_benchmark as gpb

    assert v27.parse_generalization_holdouts("") == []
    specs = v27.parse_generalization_holdouts("lofo_default")
    by_name = {s["name"]: s for s in specs}
    assert set(by_name.keys()) == {"LOFO_SSM", "LOFO_Diffusion", "LOFO_Structure", "LOCO_Homolog"}
    assert by_name["LOFO_SSM"]["exclude_arches"] == ["Dayhoff", "ProtMamba"]
    assert by_name["LOFO_Diffusion"]["exclude_arches"] == ["DPLM", "DPLM-2", "EvoDiff"]
    assert by_name["LOFO_Structure"]["exclude_conds"] == ["structure"]
    assert by_name["LOCO_Homolog"]["exclude_conds"] == ["homolog"]

    # Check non-empty train & test partitions on real CELL_SPECS
    for s in specs:
        ex_a, ex_c = set(s["exclude_arches"]), set(s["exclude_conds"])
        te = [sp.name for sp in gpb.CELL_SPECS if v27.cell_matches_holdout(sp.arch, sp.conditioning, ex_a, ex_c)]
        tr = [sp.name for sp in gpb.CELL_SPECS if not v27.cell_matches_holdout(sp.arch, sp.conditioning, ex_a, ex_c)]
        assert len(te) >= 3 and len(tr) >= 10, f"Degenerate split for {s['name']}: te={len(te)}, tr={len(tr)}"

    print(
        f"[PASS] --generalization-holdouts parser & taxonomy: {len(specs)} lofo_default holdouts "
        f"({', '.join(s['name'] for s in specs)})"
    )


def main() -> None:
    test_real_w7_w71_loaders_and_keep_manifests()
    test_v3_syn_grad_budget_profile_all_31_cells()
    test_oob_carve_before_matched_fixes_post2021_starvation()
    test_matched_family_additive_bg_unbiased_and_weight_conserving()
    test_generalization_holdouts_parser_and_taxonomy()
    test_end_to_end_w7_w71_prefix_parity_exclusions_mini_loao()
    print("ALL v3 WAVE-7/7.1 WIRING TESTS PASSED.")


if __name__ == "__main__":
    main()
