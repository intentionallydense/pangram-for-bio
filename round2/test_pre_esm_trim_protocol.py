#!/usr/bin/env python3
"""Fast CPU unit tests for pre-ESM-2 trimming, 2-view construct-crop jitter, fold isolation,
v1 checkpoint backward compatibility, and self-contained FASTA loading.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "round2"))

import train_pertoken_detector as tpd  # noqa: E402


def _make_m_marked_seq(length: int) -> str:
    """Create a synthetic protein starting with 'M' followed strictly by non-'M' residues."""
    body_aas = "ACDEFGHIKLNPQRSTVWY"
    return "M" + "".join(body_aas[i % len(body_aas)] for i in range(max(0, length - 1)))


def test_prepare_esm_input_and_two_view_planning() -> None:
    lengths = [35, 45, 50, 120, 512, 650]
    crop_cases = [(0, 0), (10, 5), (35, 25)]

    for mode in ("pre_esm", "post_esm"):
        for L in lengths:
            seq = _make_m_marked_seq(L)
            for extra_n, extra_c in crop_cases:
                s_esm, s_int, tok_off = tpd.prepare_esm_input(
                    seq, trim_mode=mode, extra_n=extra_n, extra_c=extra_c
                )
                assert 1 <= len(s_int) <= tpd.L_MAX_TRIM
                assert tok_off >= 1
                assert s_esm[tok_off - 1 : tok_off - 1 + len(s_int)] == s_int, (
                    f"Alignment mismatch for mode={mode}, L={L}, extra=({extra_n},{extra_c})"
                )

                if mode == "pre_esm" and L >= 45:
                    # 'M' only appears at seq[0]; physical pre-ESM-2 slice must exclude seq[0]
                    assert "M" not in s_esm, (
                        f"N-terminal seq[0]='M' leaked into pre_esm input for L={L}, extra=({extra_n},{extra_c})"
                    )
                if mode == "post_esm":
                    assert s_esm == seq[: tpd.MAX_LEN]

    # Verify plan_two_view_inputs invariants
    seqs = [_make_m_marked_seq(L) for L in [60, 110, 180, 300, 512, 650] * 10]
    specs_off, crop_off = tpd.plan_two_view_inputs(seqs, trim_mode="pre_esm", crop_jitter_prob=0.0)
    assert len(specs_off) == len(seqs)
    assert np.all(crop_off == -1)

    specs_on, crop_on = tpd.plan_two_view_inputs(seqs, trim_mode="pre_esm", crop_jitter_prob=0.5)
    assert len(specs_on) > len(seqs)
    for i, cv in enumerate(crop_on):
        if len(seqs[i][: tpd.MAX_LEN]) < 110:
            assert cv == -1
        if cv >= 0:
            assert len(seqs) <= cv < len(specs_on)
            s_esm_c, s_int_c, tok_off_c = specs_on[cv]
            assert len(s_int_c) >= 50
            assert "M" not in s_esm_c
            assert s_esm_c[tok_off_c - 1 : tok_off_c - 1 + len(s_int_c)] == s_int_c
    print("[PASS] test_prepare_esm_input_and_two_view_planning")


def test_augment_with_crop_views_fold_isolation() -> None:
    N = 200
    seqs = [_make_m_marked_seq(150 + (i % 200)) for i in range(N)]
    labels = np.array([1 if i >= 100 else 0 for i in range(N)], dtype=np.float32)
    specs, crop_view_of = tpd.plan_two_view_inputs(seqs, trim_mode="pre_esm", crop_jitter_prob=0.6)

    parent_of = {i: i for i in range(N)}
    for p_idx, cv_idx in enumerate(crop_view_of):
        if cv_idx >= 0:
            parent_of[int(cv_idx)] = p_idx

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=tpd.SEED)
    for fold_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(N), labels)):
        tr_aug, y_tr_aug = tpd.augment_with_crop_views(tr_idx, labels[tr_idx], crop_view_of)
        assert len(tr_aug) == len(y_tr_aug)
        assert len(tr_aug) >= len(tr_idx)

        te_crops = crop_view_of[te_idx]
        te_crops = te_crops[te_crops >= 0]
        te_views = np.concatenate([te_idx, te_crops])

        assert set(tr_aug.tolist()).isdisjoint(set(te_views.tolist())), (
            f"Fold {fold_i}: index overlap between train_aug and test views!"
        )
        tr_parents = {parent_of[int(x)] for x in tr_aug}
        te_parents = {parent_of[int(x)] for x in te_views}
        assert tr_parents.isdisjoint(te_parents), (
            f"Fold {fold_i}: parent sequence leakage between train_aug and test views!"
        )
    print("[PASS] test_augment_with_crop_views_fold_isolation")


def test_checkpoint_backward_compatibility() -> None:
    v1_path = REPO_ROOT / "round2" / "checkpoints" / "pertoken_detector_v1.pt"
    assert v1_path.exists(), f"Missing v1 checkpoint at {v1_path}"

    ckpt = torch.load(v1_path, map_location="cpu", weights_only=False)
    assert ckpt.get("trim_mode", "post_esm") == "post_esm"

    prep = tpd.FoldTokenPreprocessor(n_pcs=64, d_emb=tpd.D_EMB, d_tok=ckpt["d_tok"])
    prep.load_state_dict(ckpt["preprocessor_state_dict"])
    prep.eval()

    net = tpd.PerTokenDetector(
        d_in=ckpt["d_tok"],
        d_global=ckpt["d_global"],
        d_model=ckpt["d_model"],
        n_heads=ckpt["n_heads"],
        dropout=0.0,
    )
    net.load_state_dict(ckpt["detector_state_dict"])
    net.eval()

    # Run dummy CPU forward pass through both FoldTokenPreprocessor and PerTokenDetector
    L_i = 42
    t24 = torch.randn(L_i, tpd.D_EMB)
    t33 = torch.randn(L_i, tpd.D_EMB)
    lp20 = torch.log_softmax(torch.randn(L_i, 20), dim=-1)
    aa_ids = torch.randint(0, 20, (L_i,), dtype=torch.long)

    f_tok = prep.transform_sequence_tokens(t24, t33, lp20, aa_ids, apply_f158_center=True)
    assert f_tok.shape == (L_i, ckpt["d_tok"])

    x_tok = f_tok.unsqueeze(0)
    mask = torch.ones((1, L_i), dtype=torch.bool)
    x_glob = ((t33.mean(dim=0) - prep.emb_mean) / prep.emb_std).unsqueeze(0)
    s_seq, h_seq, s_tok = net(x_tok, mask, x_glob if net.d_global > 0 else None)
    assert s_seq.shape == (1,)
    assert h_seq.shape == (1, ckpt["d_model"])
    assert s_tok.shape == (1, L_i)

    # Also verify format_version=2 pre_esm round-trip save & reload in a temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        v2_path = Path(tmpdir) / "test_v2.pt"
        tpd.save_detector_checkpoint(
            v2_path,
            prep,
            net,
            thresholds={"logit_1pct_fpr": 0.5},
            metadata={"unit_test": True},
            trim_mode="pre_esm",
            rope_buf_n=tpd.ROPE_BUF_N,
            rope_buf_c=tpd.ROPE_BUF_C,
            crop_jitter_prob=0.35,
            natural_fasta="natural_strata_combined.fasta",
        )
        ckpt2 = torch.load(v2_path, map_location="cpu", weights_only=False)
        assert ckpt2.get("trim_mode", "post_esm") == "pre_esm"
        assert ckpt2.get("rope_buf_n") == tpd.ROPE_BUF_N
        assert ckpt2.get("rope_buf_c") == tpd.ROPE_BUF_C
        assert ckpt2["metadata"]["trim_mode"] == "pre_esm"
    print("[PASS] test_checkpoint_backward_compatibility")


def test_self_contained_sequence_loader() -> None:
    nat_path = REPO_ROOT / "round2" / "natural_strata_combined.fasta"
    assert nat_path.exists(), f"Missing {nat_path}"
    cells, nat = tpd.load_pertoken_benchmark_sequences(nat_path)
    assert len(cells) == 27, f"Expected 27 clean cells, got {len(cells)}"
    assert len(nat.seqs) == 3000, f"Expected 3000 natural seqs, got {len(nat.seqs)}"
    assert set(nat.stratum_indices.keys()) == {
        "Pre2021_InDist",
        "Post2021_Temporal",
        "DarkMatter_Metagenomic",
    }

    pre_total = sum(len(cd.seqs) for cd in cells.values())
    dropped = tpd.filter_wave3_near_nat_90(cells)
    post_total = sum(len(cd.seqs) for cd in cells.values())
    assert dropped == 4, f"Expected 4 Wave-3 near_nat_id>=0.90 drops, got {dropped}"
    assert pre_total - post_total == 4

    folds = tpd.get_nat_folds(nat, n_folds=5, seed=tpd.SEED)
    assert len(folds) == 5
    c_folds = tpd.per_cell_folds(cells, sorted(cells.keys()), n_folds=5, seed=tpd.SEED)
    assert len(c_folds) == 27

    offsets = {}
    cur = len(nat.seqs)
    for cname in sorted(cells.keys()):
        n_c = len(cells[cname].seqs)
        offsets[cname] = np.arange(cur, cur + n_c, dtype=np.int64)
        cur += n_c
    rng = np.random.RandomState(tpd.SEED)
    picked_3k = tpd.sample_weighted_cell_indices(sorted(cells.keys()), cells, offsets, 3000, rng)
    picked_all = tpd.sample_weighted_cell_indices(sorted(cells.keys()), cells, offsets, 0, rng)
    assert len(picked_3k) <= 3000 and len(picked_3k) > 2500
    assert len(picked_all) == post_total

    nat_9k_path = REPO_ROOT / "round2" / "natural_strata_9k.fasta"
    nat_12k_path = REPO_ROOT / "round2" / "natural_strata_12k.fasta"
    if nat_9k_path.exists():
        _, nat9 = tpd.load_pertoken_benchmark_sequences(nat_9k_path)
        assert len(nat9.seqs) == 9000
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"):
            assert len(nat9.stratum_indices[st]) == 3000
    if nat_12k_path.exists():
        assert tpd.resolve_default_natural_fasta(None) == nat_12k_path
        _, nat12 = tpd.load_pertoken_benchmark_sequences(nat_12k_path)
        assert len(nat12.seqs) == 12000, f"Expected 12000 natural seqs, got {len(nat12.seqs)}"
        for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
            assert len(nat12.stratum_indices[st]) == 3000, (
                f"Expected 3000 in stratum {st}, got {len(nat12.stratum_indices.get(st, []))}"
            )
    elif nat_9k_path.exists():
        assert tpd.resolve_default_natural_fasta(None) == nat_9k_path
    print("[PASS] test_self_contained_sequence_loader")


def _make_unique_valid_seq(idx: int, body_len: int = 120) -> str:
    """Create a unique, valid high-entropy canonical protein sequence for mock FASTA tests."""
    aas = tpd.CANONICAL_AA_STR
    digits = []
    v = idx
    for _ in range(6):
        digits.append(aas[v % 20])
        v //= 20
    cycle = "".join(aas[(j * 7 + idx) % 20] for j in range(body_len))
    return "".join(d + cycle[i * 15 : (i + 1) * 15] for i, d in enumerate(digits)) + cycle[6 * 15 :]


def _write_fasta(path: Path, seqs: list[str], prefix: str = "seq") -> None:
    lines = []
    for i, s in enumerate(seqs):
        lines.append(f">{prefix}_{i:04d}\n{s}\n")
    path.write_text("".join(lines), encoding="utf-8")


def test_tiered_sampling_and_wave5_loader() -> None:
    nat_path = REPO_ROOT / "round2" / "natural_strata_combined.fasta"
    assert nat_path.exists(), f"Missing {nat_path}"

    # Read an existing poet2_homolog sequence to test exact-sequence deduplication
    base_poet_recs = tpd.parse_fasta(REPO_ROOT / "sequences_wave4_filtered" / "poet2_homolog.fasta")
    dup_seq = next(s for _, s in base_poet_recs if tpd.is_valid_synthetic_seq(s))

    with tempfile.TemporaryDirectory() as tmpdir:
        w5_dir = Path(tmpdir)
        # w5_poet2_homolog: 1 duplicate + 2 invalid + 800 new valid unique sequences
        w5_homolog_seqs = [dup_seq, "ACDEFGHIK", "M" + "X" * 60] + [
            _make_unique_valid_seq(10000 + i) for i in range(800)
        ]
        _write_fasta(w5_dir / "w5_poet2_homolog.fasta", w5_homolog_seqs, prefix="w5_poet2_hom")

        # w5_poet2_struct: 500 new valid unique sequences (so poet2_struct has 200 + 500 = 700 >= 500)
        _write_fasta(
            w5_dir / "w5_poet2_struct.fasta",
            [_make_unique_valid_seq(20000 + i) for i in range(500)],
            prefix="w5_poet2_str",
        )

        # poet2_fulldist: 600 new valid unique sequences -> new clean cell under PoET-2
        _write_fasta(
            w5_dir / "poet2_fulldist.fasta",
            [_make_unique_valid_seq(30000 + i) for i in range(600)],
            prefix="poet2_fd",
        )

        cells, _ = tpd.load_pertoken_benchmark_sequences(nat_path, wave5_dir=w5_dir)
        assert cells["poet2_homolog"].v1_count == 185, f"Expected v1_count==185, got {cells['poet2_homolog'].v1_count}"
        assert len(cells["poet2_homolog"].seqs) == 185 + 800, (
            f"Expected 985 seqs after dedup/validity filtering, got {len(cells['poet2_homolog'].seqs)}"
        )
        assert "poet2_fulldist" in cells
        assert cells["poet2_fulldist"].v1_count == 0
        assert len(cells["poet2_fulldist"].seqs) == 600
        assert cells["poet2_fulldist"].spec.arch == "PoET-2"

        arches = {cd.spec.arch for cd in cells.values()}
        assert len(arches) == 15, f"Expected strictly 15 unique architectures, got {len(arches)}"

        # Wave-3 near-nat>=0.90 filtering already ran before Wave-5 deltas and is idempotent
        assert cells["zymctrl_fulldist"].v1_count == 199
        assert tpd.filter_wave3_near_nat_90(cells) == 0

        clean_names = list(cells.keys())
        offsets: dict[str, np.ndarray] = {}
        cur = 3000
        for cname in clean_names:
            n_c = len(cells[cname].seqs)
            offsets[cname] = np.arange(cur, cur + n_c, dtype=np.int64)
            cur += n_c

        def count_per_cell(picked: np.ndarray) -> dict[str, int]:
            counts: dict[str, int] = {}
            for cname in clean_names:
                lo = int(offsets[cname][0])
                hi = int(offsets[cname][-1]) + 1
                counts[cname] = int(np.sum((picked >= lo) & (picked < hi)))
            return counts

        # Full-pool tiered budgets
        rng_full = np.random.RandomState(tpd.SEED)
        picked_full = tpd.sample_weighted_cell_indices(
            clean_names, cells, offsets, 0, rng_full, subset_indices=None, sampling_mode="tiered", n_folds=5
        )
        c_full = count_per_cell(picked_full)
        assert c_full["poet2_homolog"] == 800, f"Expected 800 for poet2_homolog, got {c_full['poet2_homolog']}"
        assert c_full["poet2_fulldist"] == 400, f"Expected 400 for poet2_fulldist, got {c_full['poet2_fulldist']}"
        assert c_full["poet2_struct"] == 500, f"Expected 500 for poet2_struct, got {c_full['poet2_struct']}"
        assert c_full["ProteinMPNN"] == 150, f"Expected 150 for ProteinMPNN, got {c_full['ProteinMPNN']}"

        # 5-fold CV tiered budgets (4/5 of full cap)
        folds = tpd.per_cell_folds(cells, clean_names, n_folds=5, seed=tpd.SEED)
        tr_sub = {cname: folds[cname][0][0] for cname in clean_names}
        rng_fold = np.random.RandomState(tpd.SEED + 1)
        picked_fold = tpd.sample_weighted_cell_indices(
            clean_names, cells, offsets, 0, rng_fold, subset_indices=tr_sub, sampling_mode="tiered", n_folds=5
        )
        c_fold = count_per_cell(picked_fold)
        assert c_fold["poet2_homolog"] == 640, f"Expected 640 for poet2_homolog in 5-fold, got {c_fold['poet2_homolog']}"
        assert c_fold["poet2_fulldist"] == 320, f"Expected 320 for poet2_fulldist in 5-fold, got {c_fold['poet2_fulldist']}"
        assert c_fold["poet2_struct"] == 400, f"Expected 400 for poet2_struct in 5-fold, got {c_fold['poet2_struct']}"
        assert c_fold["ProteinMPNN"] == 120, f"Expected 120 for ProteinMPNN in 5-fold, got {c_fold['ProteinMPNN']}"

        # Verify sampling_mode='all' and 'arch_balanced' still work cleanly
        picked_all = tpd.sample_weighted_cell_indices(
            clean_names, cells, offsets, 0, rng_full, subset_indices=None, sampling_mode="all", n_folds=5
        )
        assert len(picked_all) == sum(len(cells[c].seqs) for c in clean_names)
        picked_ab = tpd.sample_weighted_cell_indices(
            clean_names, cells, offsets, 3000, rng_full, subset_indices=None, sampling_mode="arch_balanced", n_folds=5
        )
        assert 2500 < len(picked_ab) <= 3000

    print("[PASS] test_tiered_sampling_and_wave5_loader")


def test_construct_tag_stripping_in_prepare_and_inference() -> None:
    """Verify bit-for-bit identical ESM-2 inputs & deployment logits with vs. without cloning tags."""
    core_orf = _make_m_marked_seq(220)
    base_esm, base_int, base_off = tpd.prepare_esm_input(core_orf, trim_mode="pre_esm")

    tagged_variants = [
        # pET28a NdeI (20-aa His6-Thrombin leader) + C-term XhoI-His6
        "MGSSHHHHHHSSGLVPRGSH" + core_orf + "LEHHHHHH",
        # pET28a BamHI (34-aa His6-Thrombin-T7tag leader)
        "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS" + core_orf,
        # SGC LIC His6-TEV + C-term Twin-Strep
        "MHHHHHHSSGVDLGTENLYFQS" + core_orf + "SAWSHPQFEK",
        # PelB secretion leader + 3xFLAG + GGGGS + HRV 3C + C-term Sortase-His6
        "MKYLLPTAAAGLLLLAAQPAMADYKDHDGDYKDHDIDYKDDDDKGGGGSLEVLFQGP" + core_orf + "LPETGGHHHHHH",
        # Near-MAX_LEN (505 aa) core + 22-aa leader -> stripping before [:MAX_LEN] preserves full 505-aa core!
    ]
    for tv in tagged_variants:
        s_esm, s_int, tok_off = tpd.prepare_esm_input(tv, trim_mode="pre_esm")
        assert (s_esm, s_int, tok_off) == (base_esm, base_int, base_off), (
            f"Construct tag stripping failed exact invariance on variant len={len(tv)}"
        )

    long_core = _make_m_marked_seq(505)
    long_tagged = "MHHHHHHSSGVDLGTENLYFQS" + long_core + "KLAAALEHHHHHH"
    assert tpd.prepare_esm_input(long_tagged, trim_mode="pre_esm") == tpd.prepare_esm_input(
        long_core, trim_mode="pre_esm"
    ), "Tag stripping must run BEFORE [:MAX_LEN] truncation so C-terminal protein residues are not lost!"

    # Legacy post_esm defaults to strip_tags=False unless explicitly requested, while still sanitizing to 20-AA
    assert tpd.prepare_esm_input("MGSSHHHHHH" + core_orf, trim_mode="post_esm")[0] == ("MGSSHHHHHH" + core_orf)[: tpd.MAX_LEN]

    # Verify special characters, lowercase, gaps, non-canonical IUPAC codes, and <eos>/<mask> are sanitized
    dirty_tagged = "  mgsshhhhhhssglvprgsh\n" + core_orf[:40].lower() + "-.*123XBUZJO<eos><mask> " + core_orf[40:] + "lehhhhhh*\n"
    assert tpd.prepare_esm_input(dirty_tagged, trim_mode="pre_esm") == (base_esm, base_int, base_off)
    assert tpd.prepare_esm_input("*---<>", trim_mode="pre_esm") == ("", "", 1)

    # Verify CLI defaults protect v2 artifacts and match v2 crop_jitter_prob=0.35
    parsed_defaults = tpd.build_argparser().parse_args([])
    assert Path(parsed_defaults.checkpoint_out).name == "pertoken_detector_v2_1.pt"
    assert Path(parsed_defaults.fold_checkpoints_out).name == "pertoken_detector_v2_1_folds.pt"
    assert Path(parsed_defaults.oof_out).name == "oof_predictions_v2_1.tsv"
    assert Path(parsed_defaults.report_out).name == "train_pertoken_detector_v2_1_report.txt"
    assert abs(parsed_defaults.crop_jitter_prob - 0.35) < 1e-9
    print("[PASS] test_construct_tag_stripping_in_prepare_and_inference")


def test_hard_mining_and_fold_teacher_checkpoints() -> None:
    """Verify fold-local hard-example mining, warm-start vs scratch training, and fold-bundle round-trip."""
    rng = np.random.RandomState(tpd.SEED)
    n_nat_tr = 200
    n_syn_tr = 160
    n_te = 40
    # Global layout: 0..199 nat_tr, 200..239 nat_te, 240..399 syn_tr, 400..439 syn_te
    nat_tr_g = np.arange(0, n_nat_tr, dtype=np.int64)
    syn_tr_g = np.arange(240, 240 + n_syn_tr, dtype=np.int64)
    te_g = np.r_[np.arange(200, 200 + n_te, dtype=np.int64), np.arange(400, 400 + n_te, dtype=np.int64)]

    s_nat = rng.normal(loc=-2.5, scale=1.5, size=n_nat_tr).astype(np.float32)
    s_nat[-5:] = np.array([3.2, 3.6, 4.1, 4.8, 5.5], dtype=np.float32)
    # 50 evaders below q99, 30 margin huggers, 80 easy synthetics
    s_syn = np.r_[
        rng.uniform(-1.5, 2.5, size=50),
        rng.uniform(3.5, 5.0, size=30),
        rng.uniform(7.0, 12.0, size=80),
    ].astype(np.float32)

    pools = tpd.mine_fold_hard_pools(syn_tr_g, s_syn, nat_tr_g, s_nat, syn_margin=1.5)
    assert set(pools.hard_syn_global.tolist()).issubset(set(syn_tr_g.tolist()))
    assert set(pools.hard_nat_global.tolist()).issubset(set(nat_tr_g.tolist()))
    assert set(pools.hard_syn_global.tolist()).isdisjoint(set(te_g.tolist()))
    assert set(pools.hard_nat_global.tolist()).isdisjoint(set(te_g.tolist()))
    assert abs(float(np.sum(pools.p_hard_syn)) - 1.0) < 1e-6
    assert abs(float(np.sum(pools.p_hard_nat)) - 1.0) < 1e-6
    assert pools.n_evader_syn >= 50

    # Add View-2 construct crops for training indices only; leave test indices unmaterialized (-1)
    n_canon_tot = 440
    crop_view_of = np.full(n_canon_tot, -1, dtype=np.int64)
    next_cv = n_canon_tot
    for g in np.r_[nat_tr_g[:30], syn_tr_g[:30]]:
        crop_view_of[g] = next_cv
        next_cv += 1

    tr_views, _ = tpd.augment_with_crop_views(
        np.r_[syn_tr_g, nat_tr_g],
        np.r_[np.ones(len(syn_tr_g)), np.zeros(len(nat_tr_g))],
        crop_view_of,
    )
    assert set(tr_views.tolist()).isdisjoint(set(te_g.tolist()))

    L_small = 24
    M_mat = len(tr_views)
    union_tok = torch.randn((M_mat, L_small, tpd.D_TOK), dtype=torch.float16)
    union_mask = torch.ones((M_mat, L_small), dtype=torch.bool)
    union_glob = torch.randn((M_mat, tpd.D_EMB), dtype=torch.float32)
    slot_of_global = np.full(next_cv, -1, dtype=np.int64)
    slot_of_global[tr_views] = np.arange(M_mat, dtype=np.int64)
    assert np.all(slot_of_global[te_g] == -1)

    teacher = tpd.train_pertoken_detector(
        union_tok[:64],
        union_mask[:64],
        union_glob[:64],
        np.r_[np.ones(32), np.zeros(32)],
        epochs=2,
        batch_size=32,
        seed=tpd.SEED,
    )
    teacher_sd = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    for a_frac in (0.0, 0.30):
        for init_sd in (None, teacher_sd):
            net_hm = tpd.train_pertoken_mined_detector(
                union_tok=union_tok,
                union_mask=union_mask,
                union_glob=union_glob,
                slot_of_global=slot_of_global,
                anchor_syn_global=syn_tr_g[:100],
                anchor_nat_global=nat_tr_g,
                pools=pools,
                crop_view_of=crop_view_of,
                anchor_frac=a_frac,
                n_pos_budget=64,
                n_neg_budget=64,
                init_state_dict=init_sd,
                epochs=3,
                batch_size=32,
                lr=3e-4 if init_sd is not None else 1.5e-3,
                seed=tpd.SEED + 7,
            )
            preds = tpd.predict_logits(net_hm, union_tok[:16], union_mask[:16], union_glob[:16])
            assert preds.shape == (16,) and np.all(np.isfinite(preds))

    # Round-trip fold teacher bundle save & reload
    prep_dummy = tpd.FoldTokenPreprocessor()
    with tempfile.TemporaryDirectory() as tmpdir:
        f_ckpt = Path(tmpdir) / "folds_test.pt"
        tpd.save_fold_teacher_checkpoints(
            f_ckpt,
            fold_entries=[
                {
                    "fold": 0,
                    "nat_train_indices": nat_tr_g,
                    "nat_test_indices": np.arange(200, 240, dtype=np.int64),
                    "syn_test_local_indices": {"mock_cell": np.arange(0, 10, dtype=np.int64)},
                    "preprocessor_state_dict": prep_dummy.state_dict(),
                    "detector_state_dict": teacher.state_dict(),
                    "train_thresholds": pools.train_thresholds,
                }
            ],
            d_global=teacher.d_global,
            d_model=teacher.d_model,
            n_heads=teacher.n_heads,
            metadata={"unit_test": True},
        )
        loaded_f = torch.load(f_ckpt, map_location="cpu", weights_only=False)
        assert loaded_f["kind"] == "cv_fold_teachers"
        assert loaded_f["n_folds"] == 1
        assert "train_nat_q99" in loaded_f["folds"][0]["train_thresholds"]
    print("[PASS] test_hard_mining_and_fold_teacher_checkpoints")


def main() -> None:
    test_prepare_esm_input_and_two_view_planning()
    test_construct_tag_stripping_in_prepare_and_inference()
    test_augment_with_crop_views_fold_isolation()
    test_checkpoint_backward_compatibility()
    test_self_contained_sequence_loader()
    test_tiered_sampling_and_wave5_loader()
    test_hard_mining_and_fold_teacher_checkpoints()
    print("\nALL PRE-ESM-2 TRIM PROTOCOL UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
