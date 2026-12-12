#!/usr/bin/env python3
"""Unit & Parity Tests for ESM-2 3B (`esm2_t36_3B_UR50D`) v4.4 Frozen + All-Layer Attention-LoRA Pipeline."""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Tuple

import esm
import numpy as np
import torch

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import CANONICAL_AA_STR  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_esm2_3b_v44_frozen as e3f  # noqa: E402
import train_esm2_3b_v44_lora as e3l  # noqa: E402
import train_lora_detector_v2_3 as v23  # noqa: E402
from v4_split_loader import NAT_STRATA_ORDER, V4Dataset  # noqa: E402


def _make_tiny_esm2(num_layers: int = 4, embed_dim: int = 48, heads: int = 6) -> Tuple[Any, Any, Any]:
    alphabet = esm.data.Alphabet.from_architecture("ESM-1b")
    m = esm.model.esm2.ESM2(
        num_layers=num_layers,
        embed_dim=embed_dim,
        attention_heads=heads,
        alphabet=alphabet,
        token_dropout=True,
    )
    m.contact_head = None
    return m.eval(), alphabet, alphabet.get_batch_converter()


def test_esm2_sdpa_parity_and_padding_invariance() -> None:
    torch.manual_seed(123)
    m_ref, _alph, bc = _make_tiny_esm2(num_layers=4, embed_dim=48, heads=6)
    m_sdpa = copy.deepcopy(m_ref)
    v23.patch_esm2_sdpa(m_sdpa)
    m_sdpa.eval()

    _, _, toks = bc([("s0", "MKTAYIAKQRQISFVKSHFSRQ"), ("s1", "ACDEFGHIKLM"), ("s2", "WCMHYFNPQK")])
    with torch.no_grad():
        o_ref = m_ref(toks, repr_layers=[1, 2, 3, 4], return_contacts=False)
        o_sdpa = m_sdpa(toks, repr_layers=[1, 2, 3, 4], return_contacts=False)
        for li in (1, 2, 3, 4):
            dh = float((o_ref["representations"][li] - o_sdpa["representations"][li]).abs().max().item())
            assert dh < 1e-5, f"SDPA parity L{li} diff={dh}"
        dl = float((o_ref["logits"] - o_sdpa["logits"]).abs().max().item())
        assert dl < 5e-5, f"SDPA lm_head parity diff={dl}"

    s_short = "ACDEFGHIKLMNP"
    s_long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ"
    _, _, t_solo = bc([("short", s_short)])
    _, _, t_pair = bc([("long", s_long), ("short", s_short)])
    with torch.no_grad():
        o_solo = m_sdpa(t_solo, repr_layers=[4], return_contacts=False)
        o_pair = m_sdpa(t_pair, repr_layers=[4], return_contacts=False)
        L = t_solo.size(1)
        dh_pad = float((o_solo["representations"][4][0, :L] - o_pair["representations"][4][1, :L]).abs().max().item())
        dl_pad = float((o_solo["logits"][0, :L] - o_pair["logits"][1, :L]).abs().max().item())
        assert dh_pad < 1e-5 and dl_pad < 1e-5, f"Padding invariance failed: dh={dh_pad}, dl={dl_pad}"
    print(f"[PASS] test_esm2_sdpa_parity_and_padding_invariance (sdpa_dl={dl:.2e}, pad_dh={dh_pad:.2e})")


def test_esm2_3b_lora_injection_grads_ckpt_and_wise() -> None:
    torch.manual_seed(99)
    for ckpt_n in (0, 1, 2):
        m, _alph, bc = _make_tiny_esm2(num_layers=4, embed_dim=48, heads=6)
        m.lm_head = None
        try:
            pld.inject_esm2_attn_lora(m, start_layer_1idx=1, end_layer_1idx=4, r=4, alpha=8.0, target_projs=("q_proj", "fc1"))
            raise AssertionError("Expected ValueError for non-attention target!")
        except ValueError:
            pass

        head = pld.UniversalPangramReadout(d_emb=48, readout_mode="pooled_plus_eos")
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="esm2_3b",
            backbone=m,
            batch_converter=bc,
            head=head,
            lora_start_1idx=1,
            lora_end_1idx=4,
            early_cutoff_1idx=2,
            lora_r=4,
            lora_alpha=8.0,
            attn_dropout=0.10,
            ckpt_every_n=ckpt_n,
        )
        groups = det.build_layerwise_lora_param_groups(attn_lr=2.8e-4, attn_wd=0.05, early_lr_mult=0.75)
        assert len(groups) == 2 and abs(groups[0]["lr"] - 2.8e-4 * 0.75) < 1e-12 and abs(groups[1]["lr"] - 2.8e-4) < 1e-12
        n_lp = sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad)
        assert n_lp == 4 * 4 * 2 * 48 * 4, f"Unexpected LoRA param count: {n_lp}"

        specs = [("AAMKTAYIAKQRQISAA", "MKTAYIAKQRQIS", 3), ("GGACDEFGG", "ACDEF", 3)]
        det.set_mode_train(True)
        logits = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
        assert torch.isfinite(logits).all()
        logits.pow(2).mean().backward()

        g0 = det.backbone.layers[0].self_attn.q_proj.lora_B.grad
        g3 = det.backbone.layers[3].self_attn.out_proj.lora_B.grad
        assert g0 is not None and torch.isfinite(g0).all() and float(g0.abs().sum()) > 0, f"ckpt={ckpt_n}: L1 zero grad!"
        assert g3 is not None and torch.isfinite(g3).all() and float(g3.abs().sum()) > 0, f"ckpt={ckpt_n}: L4 zero grad!"
        assert det.backbone.embed_tokens.weight.grad is None
        assert det.backbone.emb_layer_norm_after.weight.grad is None
        for lyr in det.backbone.layers:
            for p in list(lyr.fc1.parameters()) + list(lyr.fc2.parameters()):
                assert not p.requires_grad and p.grad is None
            for ln in (lyr.self_attn_layer_norm, lyr.final_layer_norm):
                assert all((not p.requires_grad and p.grad is None) for p in ln.parameters())

        det.set_mode_train(False)
        with torch.no_grad():
            for _, u in pld.iter_pangram_lora_units(det.backbone):
                u.lora_B.data.normal_(0.0, 0.1)
            det.set_wise_scale_mult(1.0)
            l_one = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
            det.set_wise_scale_mult(0.0)
            l_zero = det.forward_batch_specs(specs, device="cpu", use_bf16_autocast=False)
            assert float((l_one - l_zero).abs().max()) > 1e-4
    print("[PASS] test_esm2_3b_lora_injection_grads_ckpt_and_wise (ckpt=0, 1, 2)")


def _make_mini_v4_dataset() -> V4Dataset:
    rng = np.random.default_rng(42)
    aas = list(CANONICAL_AA_STR)

    def rseq(n: int) -> str:
        return "".join(rng.choice(aas, size=n).tolist())

    n_nat = 80
    n_syn = 40
    N = n_nat + n_syn
    seqs = [rseq(int(rng.integers(24, 38))) for _ in range(N)]
    view_specs = [(s, s[2:-2], 3) for s in seqs]

    roles = ["bg_nat"] * n_nat + ["syn"] * n_syn
    labels = np.array([0] * n_nat + [1] * n_syn, dtype=np.int8)
    nat_strata: List[str] = []
    nat_strata_ids: List[int] = []
    cells: List[str] = []
    archs: List[str] = []
    conds: List[str] = []
    fam_groups: List[str] = []
    waves: List[str] = []
    folds: List[int] = []
    subfolds: List[int] = []
    shards: List[int] = []

    for i in range(n_nat):
        sid = i % 4
        fi = (i // 4) % 5
        sf = (i // 20) % 2
        nat_strata.append(NAT_STRATA_ORDER[sid])
        nat_strata_ids.append(sid)
        cells.append("")
        archs.append("Natural")
        conds.append("natural")
        fam_groups.append("")
        waves.append("nat12k")
        folds.append(fi)
        subfolds.append(sf)
        shards.append(2 * fi + sf)

    cell_defs = [
        ("ProteinMPNN", "ProteinMPNN", "structure", "neutral_other"),
        ("poet2_homolog", "PoET-2", "homolog", "neutral_other"),
    ]
    for j in range(n_syn):
        c_nm, a_nm, cd_nm, fg_nm = cell_defs[j % 2]
        fi = (j // 2) % 5
        sf = (j // 10) % 2
        nat_strata.append("")
        nat_strata_ids.append(-1)
        cells.append(c_nm)
        archs.append(a_nm)
        conds.append(cd_nm)
        fam_groups.append(fg_nm)
        waves.append("wave72")
        folds.append(fi)
        subfolds.append(sf)
        shards.append(2 * fi + sf)

    return V4Dataset(
        split_dir=V4_DIR,
        metadata={"n_folds": 5, "n_subfolds": 2, "n_shards": 10},
        all_seqs=seqs,
        seq_shas=[f"sha_{i}" for i in range(N)],
        labels=labels,
        roles=roles,
        cells=cells,
        archs=archs,
        conditionings=conds,
        family_groups=fam_groups,
        waves=waves,
        nat_strata=nat_strata,
        nat_strata_ids=np.array(nat_strata_ids, dtype=np.int64),
        template_kinds=[""] * N,
        template_ids=[""] * N,
        component_ids=np.arange(N, dtype=np.int64),
        shards=np.array(shards, dtype=np.int64),
        folds=np.array(folds, dtype=np.int64),
        subfolds=np.array(subfolds, dtype=np.int64),
        cell_names=["ProteinMPNN", "poet2_homolog"],
        cell_to_arch={"ProteinMPNN": "ProteinMPNN", "poet2_homolog": "PoET-2"},
        cell_to_cond={"ProteinMPNN": "structure", "poet2_homolog": "homolog"},
        cell_to_family={"ProteinMPNN": "neutral_other", "poet2_homolog": "neutral_other"},
        family_slices={"neutral_19": ["ProteinMPNN", "poet2_homolog"], "non_esm_23": ["ProteinMPNN", "poet2_homolog"]},
        syn_to_nat_idx={},
        view_specs=view_specs,
        crop_view_of=np.full(N, -1, dtype=np.int64),
        split_version="v4.4-test",
        split_sha256="0" * 64,
    )


def test_esm2_3b_end_to_end_and_7way_cross_cmp() -> None:
    torch.manual_seed(17)
    base_m, alph, bc = _make_tiny_esm2(num_layers=3, embed_dim=48, heads=6)
    base_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
    aa20_ids = [int(alph.get_idx(aa)) for aa in CANONICAL_AA_STR]

    def _loader_lora(dev: str) -> Tuple[Any, Any]:
        m = esm.model.esm2.ESM2(num_layers=3, embed_dim=48, attention_heads=6, alphabet=alph, token_dropout=True).eval()
        m.contact_head = None
        m.load_state_dict(base_sd, strict=True)
        m.lm_head = None
        v23.patch_esm2_sdpa(m)
        return m.to(dev), bc

    def _loader_frozen(_mid: str, dev: str) -> Tuple[Any, Any, List[int], int, int]:
        m = esm.model.esm2.ESM2(num_layers=3, embed_dim=48, attention_heads=6, alphabet=alph, token_dropout=True).eval()
        m.contact_head = None
        m.load_state_dict(base_sd, strict=True)
        v23.patch_esm2_sdpa(m)
        return m.to(dev), bc, list(aa20_ids), 48, 3

    ds = _make_mini_v4_dataset()

    # 1. Exact algebraic LP-FT equivalence
    hcache = e3l.extract_esm2_3b_hlast_summary_cache(ds, devices=["cpu"], batch_size=16, esm2_loader_fn=_loader_lora)
    head = pld.UniversalPangramReadout(d_emb=48, eos_weight=0.35, readout_mode="pooled_plus_eos").eval()
    mu_aa, inv_rms_tok, mu_eos, inv_rms_eos = pld.fit_fold_calibration_from_hlast_cache(
        hcache, np.arange(16, dtype=np.int64)
    )
    head.set_fold_natural_stats(mu_aa, inv_rms_tok, mu_eos, inv_rms_eos)
    torch.manual_seed(5)
    head.w_cls.weight.data.normal_(0, 0.2)
    head.w_cls.bias.data.fill_(0.1)
    head.w_eos.weight.data.normal_(0, 0.2)
    head.w_gate.weight.data.zero_()

    m_live, bc_live = _loader_lora("cpu")
    det = pld.PangramBackboneLoRADetector(
        "esm2_3b", m_live, bc_live, head, lora_start_1idx=1, lora_end_1idx=3, lora_r=2, lora_alpha=4.0, ckpt_every_n=0
    )
    det.set_mode_train(False)
    det.set_wise_scale_mult(0.0)
    with torch.no_grad():
        s_cached = head.forward_from_means(
            torch.from_numpy(hcache.mean_h_raw[:10]),
            torch.from_numpy(hcache.aa_freq[:10]),
            torch.from_numpy(hcache.h_eos_raw[:10]),
        )
        s_live = det.forward_batch_specs(ds.view_specs[:10], device="cpu", use_bf16_autocast=False)
        diff = float((s_cached - s_live).abs().max().item())
        assert diff < 1e-4, f"LP-FT algebraic equivalence violated: diff={diff:.6e}"

    # 2. Frozen extraction + QR mu_ref span + bit-identical 1-worker vs 2-worker Pass-2 parity
    cache_fr_1 = e3f.extract_esm2_3b_multilayer_cache(
        ds=ds,
        layers=[1, 2, 3],
        devices=["cpu"],
        batch_size=16,
        k_basis=36,
        samples_per_nat=8,
        basis_n_nat=16,
        basis_exclude_folds=(0,),
        esm2_loader_fn=_loader_frozen,
    )
    cache_fr = e3f.extract_esm2_3b_multilayer_cache(
        ds=ds,
        layers=[1, 2, 3],
        devices=["cpu", "cpu"],
        batch_size=16,
        k_basis=36,
        samples_per_nat=8,
        basis_n_nat=16,
        basis_exclude_folds=(0,),
        esm2_loader_fn=_loader_frozen,
    )
    assert cache_fr.d_emb == 48 and cache_fr.layers == [1, 2, 3]
    assert torch.equal(cache_fr_1.lp20_cpu, cache_fr.lp20_cpu)
    assert torch.equal(cache_fr_1.nat_aa_cnt, cache_fr.nat_aa_cnt)
    for l in [1, 2, 3]:
        assert torch.equal(cache_fr_1.coef_by_layer[l], cache_fr.coef_by_layer[l]), f"L{l} 1w vs 2w coef diff!"
        assert torch.equal(cache_fr_1.nat_aa_sum_by_layer[l], cache_fr.nat_aa_sum_by_layer[l]), f"L{l} 1w vs 2w nat_aa_sum diff!"
        B_l = cache_fr.B_by_layer[l]
        mu_l = cache_fr.mu_ref_by_layer[l]
        mu_perp = float((mu_l - (mu_l @ B_l) @ B_l.T).norm().item())
        assert mu_perp < 1e-4, f"L{l} mu_ref not in span(B_l): {mu_perp:.3e}"

    # Verify 1-wave 4-job scheduling with --lora-gen-ranks 8 (highest rank queued first)
    args_1w = e3l.build_arg_parser().parse_args([
        "--folds", "0", "--lora-ranks", "4,8", "--lora-gen-ranks", "8", "--gen-protocols", "loao_Dayhoff,loao_EvoDiff"
    ])
    jids_1w = [j["job_id"] for j in e3l._build_lora_job_specs(args_1w)]
    assert jids_1w == [
        "main_r8_fold0", "main_r4_fold0", "gen_r8_loao_Dayhoff_fold0", "gen_r8_loao_EvoDiff_fold0"
    ], f"Unexpected 1-wave job order: {jids_1w}"

    # 3. End-to-end LoRA (r=2, 4) + Frozen Stage-1 greedy + Stage-2 export + 7-way comparison
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "esm2_3b_lora_mini"
        args = e3l.build_arg_parser().parse_args([
            "--out-dir", str(out_dir),
            "--esm2-3b-frozen-dir", str(Path(td) / "no_frozen"),
            "--folds", "0",
            "--gen-protocols", "",
            "--lp-seeds", "1",
            "--lp-epochs", "2",
            "--lp-batch-size", "16",
            "--lora-ranks", "2,4",
            "--lora-epochs", "1",
            "--lora-micro-batch-size", "8",
            "--lora-effective-batch-size", "16",
            "--lora-eval-batch-size", "16",
            "--lora-ckpt-every-n", "2",
            "--lora-wise-alphas", "0.50",
            "--lora-start-layer", "1",
            "--lora-early-cutoff", "1",
            "--skip-split-gate",
        ])
        e3l.run_phase_lp(ds, args, devices=["cpu"], out_dir=out_dir, esm2_loader_fn=_loader_lora)
        e3l.run_phase_lora(ds, args, devices=["cpu"], out_dir=out_dir, esm2_loader_fn=_loader_lora)
        rep = e3l.run_phase_aggregate(ds, args, out_dir=out_dir)
        assert rep.is_file() and (out_dir / "sweep_summary.json").is_file()
        assert (out_dir / "oof_predictions_esm2_3b_lora_v44.tsv").is_file()
        for rk in (2, 4):
            ck = torch.load(out_dir / "checkpoints" / f"main_r{rk}_fold0_ckpt.pt", map_location="cpu", weights_only=False)
            assert ck["backbone_kind"] == "esm2_3b" and ck["split_sha256"] == ds.split_sha256

        fr_dir = Path(td) / "esm2_3b_fr_mini"
        args_fr = e3f.build_arg_parser().parse_args([
            "--out-dir", str(fr_dir),
            "--layers", "1,2,3",
            "--fixed-layers", "",
            "--greedy-seeds", "1",
            "--stage1-k-basis", "36",
            "--n-pcs", "16",
            "--k-basis", "36",
            "--samples-per-nat", "8",
            "--extract-batch-size", "16",
            "--folds", "0",
            "--seeds", "1",
            "--gen-protocols", "",
            "--head-d-model", "16",
            "--head-epochs", "1",
            "--head-batch-size", "16",
            "--head-n-heads", "2",
            "--skip-split-gate",
        ])
        orig_load = e3f.load_v4_dataset
        try:
            e3f.load_v4_dataset = lambda *a, **kw: ds  # type: ignore[assignment]
            e3f.run_esm2_3b_frozen_study(args_fr, esm2_loader_fn=_loader_frozen)
        finally:
            e3f.load_v4_dataset = orig_load  # type: ignore[assignment]
        assert "ESM-2 3B" in (fr_dir / "factorial_report.txt").read_text(encoding="utf-8")
        fr_ckpts = list((fr_dir / "checkpoints").glob("fold0__*_ckpt.pt"))
        assert len(fr_ckpts) == 1
        fck = torch.load(fr_ckpts[0], map_location="cpu", weights_only=False)
        assert fck["backbone"] == "esm2_3b" and fck["split_sha256"] == ds.split_sha256

        # 4. Full 7-way cross-paradigm comparison unit test (+ fail-closed missing cal)
        base_root = Path(td) / "mock_baselines"
        rows_in = (out_dir / "oof_predictions_esm2_3b_lora_v44.tsv").read_text(encoding="utf-8").splitlines()
        for sub_dir, tsv_name, col_name, ck_sub, ck_name, is_lora in [
            ("esm2_v44_head_export", "oof_predictions_head_2x2.tsv", "L6+L32+L33_pc64__logit2", "checkpoints", "fold0__L6+L32+L33_pc64__logit2_ckpt.pt", False),
            ("esm2_v44_lora_all33", "oof_predictions_esm2_v44.tsv", "lora_r8_bestwise", "lora", "main_r8_fold0.pt", True),
            ("progen3_3b_v44_frozen", "oof_predictions_head_2x2.tsv", "L4+L20+L23_pc64__logit2", "checkpoints", "fold0__L4+L20+L23_pc64__logit2_ckpt.pt", False),
            ("esmc_600m_v44_frozen", "oof_predictions_head_2x2.tsv", "L6+L35+L36_pc64__logit2", "checkpoints", "fold0__L6+L35+L36_pc64__logit2_ckpt.pt", False),
            ("esmc_600m_v44_lora", "oof_predictions_esmc_lora_v44.tsv", "lora_r8_bestwise", "lora", "main_r8_fold0.pt", True),
        ]:
            (base_root / sub_dir / ck_sub).mkdir(parents=True, exist_ok=True)
            hdr = rows_in[0].split("\t")[:7] + [col_name]
            out_lines = ["\t".join(hdr)]
            for ln in rows_in[1:]:
                ps = ln.split("\t")
                out_lines.append("\t".join(ps[:7] + [ps[8]]))
            (base_root / sub_dir / tsv_name).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if is_lora:
                torch.save({"oob_nat_logits": {"bestwise": np.array([0.0, 1.0, -1.0], dtype=np.float32)}}, base_root / sub_dir / ck_sub / ck_name)
            else:
                torch.save({"oob_calibration": {"oob_nat_mean": 0.0, "oob_nat_std": 1.0}}, base_root / sub_dir / ck_sub / ck_name)

        ck4 = torch.load(out_dir / "checkpoints" / "main_r4_fold0_ckpt.pt", map_location="cpu", weights_only=False)
        e3l_oof = e3l._load_oof_tsv_column(out_dir / "oof_predictions_esm2_3b_lora_v44.tsv", "lora_r4_bestwise", 0)
        cmp_res = e3l._evaluate_cross_paradigm_comparison(
            ds=ds,
            oob_shards=1,
            esm2_3b_lora_oof_by_fold={0: e3l_oof},
            esm2_3b_lora_oob_cal_by_fold={0: ck4["bestwise_oob_calibration"]},
            folds=[0],
            primary_lora_mode="lora_r4_bestwise",
            esm2_3b_frozen_dir=fr_dir,
            baseline_root=base_root,
        )
        assert cmp_res is not None
        assert "ESM2_3B_LoRA_r4" in cmp_res["blends"]
        assert "5Way_SOTA_20_25_15_20_20" in cmp_res["blends"]
        assert "5Way_Replace_Both_ESM2" in cmp_res["blends"]
        assert "7Way_Equal" in cmp_res["blends"] and "7Way_Balanced" in cmp_res["blends"]

        # Fail-closed check when OOB calibration is missing
        (base_root / "esmc_600m_v44_lora" / "lora" / "main_r8_fold0.pt").unlink()
        try:
            e3l._evaluate_cross_paradigm_comparison(
                ds=ds,
                oob_shards=1,
                esm2_3b_lora_oof_by_fold={0: e3l_oof},
                esm2_3b_lora_oob_cal_by_fold={0: ck4["bestwise_oob_calibration"]},
                folds=[0],
                primary_lora_mode="lora_r4_bestwise",
                esm2_3b_frozen_dir=fr_dir,
                baseline_root=base_root,
            )
            raise AssertionError("Expected RuntimeError when baseline OOB calibration is missing!")
        except RuntimeError:
            pass
    print(f"[PASS] test_esm2_3b_end_to_end_and_7way_cross_cmp (LP-FT diff={diff:.2e}, 2-shard Pass2, Greedy + LoRA + 7-Way OK)")


def main() -> None:
    test_esm2_sdpa_parity_and_padding_invariance()
    test_esm2_3b_lora_injection_grads_ckpt_and_wise()
    test_esm2_3b_end_to_end_and_7way_cross_cmp()
    print("\nALL ESM-2 3B v4.4 UNIT & PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
