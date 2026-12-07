#!/usr/bin/env python3
"""Unit, invariance & end-to-end synthetic-fixture tests for `round2/train_esm2_v44_sweep.py`.

Tests:
  1. `resolve_lora_alpha`: exact `equal_r` (`scaling=1.0`), `double_r` (`scaling=2.0`), and `rslora`
     (`scaling=c/sqrt(r)`) across `r=2, 4, 8, 16`.
  2. Real `v4.4` Stage-A crop-pair weight conservation & Fold-0 protocol superset invariant:
     - Loads real `round2/v4_split` (`prepare_views=True`).
     - Verifies `augment_v4_stage_a_pairs` preserves exact 1:1 Pos:Neg balance, `25/25/25/25%`
       negative stratum shares, `pair_neg_weights <= w_tr[r_n]`, and exact total weight
       conservation through `hd27._prepare_paired_units` on Fold 0 `full` AND `lofo_esm_lineage_strict`.
     - Verifies every Fold-0 generalization protocol shares byte-for-byte identical `nat_tr` with
       Fold 0 `full` and has 100% of its views inside Fold-0 `full`'s `union_views`.
  3. Full end-to-end synthetic-fixture sweep (`phase="all"`, `d_model=128,256` x 2 seeds,
     `r=2,4,8` Pangram Attention-LoRA with `alpha=r` on Folds 0 & 1 + Fold-0 LOAO & ESM-LOFO):
     - Uses a real `esm.model.esm2.ESM2(num_layers=3, embed_dim=1280, attention_heads=20)` so
       every tensor shape (`188d` L12+L24+L33+logit2, `1280d` `UniversalPangramReadout`, `d_model=128/256`
       `V27CleanPerTokenDetector`, `LoRALinear(r=2,4,8)`) is exercised at production dimensionality.
     - Verifies exact LP-FT parity (`max_abs_diff < 1e-4` between `HLastSummaryCache` LP and live
       `PangramBackboneLoRADetector` at `alpha=0`).
     - Verifies `d_model=256` param count > `d_model=128` param count, and `r=2 < r=4 < r=8` LoRA
       param counts + exact `alpha / r == 1.0`.
     - Verifies `resume=True` skips completed artifacts AND rejects tampered `split_sha256` provenance.
     - Verifies Phase-3 aggregator produces `sweep_report.txt`, `sweep_summary.json`, and
       `oof_predictions_esm2_v44.tsv` with finite metrics and exact `split_sha256`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import detector_head_v2_7 as hd27  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_esm2_v44_sweep as sw  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402
from v4_split_loader import (  # noqa: E402
    NAT_STRATA_ORDER,
    build_v4_split,
    compute_v4_split_provenance,
    load_v4_dataset,
)


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _rand_seq(rng: np.random.RandomState, length: int) -> str:
    return "".join(CANONICAL_AA_STR[i] for i in rng.randint(0, 20, size=length))


def _make_mini_esm2_1280(num_layers: int = 3, seed: int = 123):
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


def test_lora_alpha_resolution() -> None:
    for r in (2, 4, 8, 16):
        a_eq = sw.resolve_lora_alpha(r, "equal_r")
        assert abs(a_eq / r - 1.0) < 1e-12, f"equal_r failed for r={r}: {a_eq}"
        a_dbl = sw.resolve_lora_alpha(r, "double_r")
        assert abs(a_dbl / r - 2.0) < 1e-12, f"double_r failed for r={r}: {a_dbl}"
        a_rs = sw.resolve_lora_alpha(r, "rslora", rslora_alpha=4.0)
        assert abs(a_rs / r - 4.0 / math.sqrt(r)) < 1e-12, f"rslora failed for r={r}: {a_rs}"
    print("[PASS] test_lora_alpha_resolution", flush=True)


def test_real_v44_stage_a_weight_conservation_and_f0_superset() -> None:
    ds = load_v4_dataset(V4_DIR, prepare_views=True, crop_jitter_prob=0.35, seed=42, verify_provenance=True)
    n_bg = sum(1 for r in ds.roles if r == "bg_nat")

    sp0_full = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
    nat_tr_full = sp0_full.neg_canon_global[sp0_full.neg_canon_global < n_bg].astype(np.int64)
    ev0_full, _ = sw.build_eval_view_layout(ds, sp0_full, include_crops=True)
    v_tr_full, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(sp0_full, ds.crop_view_of, crop_weight_share=0.35)
    f0_union_set = set(
        np.unique(
            np.concatenate([v_tr_full, sp0_full.oob_val_nat_global, sp0_full.oob_val_syn_global, ev0_full])
        ).tolist()
    )

    for proto in ("full", "lofo_esm_lineage_strict", "loao_PoET-2", "lofo_diffusion_strict"):
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=1)
        views_tr, y_tr, w_tr, st_tr, pe, pnw = sw.augment_v4_stage_a_pairs(sp, ds.crop_view_of, crop_weight_share=0.35)
        pos_m = y_tr > 0.5
        neg_m = ~pos_m
        w_pos = float(np.sum(w_tr[pos_m]))
        w_neg = float(np.sum(w_tr[neg_m]))
        assert abs(w_pos / max(1e-9, w_neg) - 1.0) < 1e-4, f"{proto} Stage-A Pos:Neg imbalance: {w_pos} vs {w_neg}"
        for sid in range(4):
            sh = float(np.sum(w_tr[neg_m & (st_tr == sid)])) / w_neg
            assert 0.245 <= sh <= 0.255, f"{proto} Stage-A stratum {sid} share {sh:.4f} out of bounds!"
        assert pe is not None and pnw is not None and len(pe) > 0
        p_r0, p_r1, p_w0, p_w1, u_r0, u_w0 = hd27._prepare_paired_units(len(views_tr), pe, pnw, w_tr)
        tot_conserved = float(np.sum(p_w0) + np.sum(p_w1) + np.sum(u_w0))
        tot_orig = float(np.sum(w_tr))
        assert abs(tot_conserved - tot_orig) / max(1.0, tot_orig) < 1e-4, (
            f"{proto} paired-unit weight conservation mismatch: {tot_conserved} vs {tot_orig}"
        )

    # Verify EVERY default Fold-0 gen protocol shares exact nat_tr and fits strictly inside Fold-0 full union_views
    for proto in sw.parse_str_list(sw.DEFAULT_HEAD_GEN_PROTOCOLS):
        sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=1)
        nat_tr_p = sp_p.neg_canon_global[sp_p.neg_canon_global < n_bg].astype(np.int64)
        assert np.array_equal(nat_tr_p, nat_tr_full), f"{proto} nat_tr != Fold-0 full nat_tr!"
        ev_p, _ = sw.build_eval_view_layout(ds, sp_p, include_crops=False)
        v_tr_p, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(sp_p, ds.crop_view_of, crop_weight_share=0.35)
        req_set = set(
            np.unique(np.concatenate([v_tr_p, sp_p.oob_val_nat_global, sp_p.oob_val_syn_global, ev_p])).tolist()
        )
        assert req_set <= f0_union_set, f"{proto} had {len(req_set - f0_union_set)} views missing from Fold-0 full union!"

    print("[PASS] test_real_v44_stage_a_weight_conservation_and_f0_superset", flush=True)


def _write_synthetic_v4_split(tmp_dir: Path, seed: int = 77) -> Path:
    """Create a minimal, schema-complete 5-fold (10-shard) synthetic v4 split with 4 strata and 4 cells."""
    rng = np.random.RandomState(seed)
    sdir = tmp_dir / "v4_synth"
    sdir.mkdir(parents=True, exist_ok=True)

    cell_specs = [
        ("ESM-3_Open", "ESM-3", "structure", "esm_lineage"),
        ("poet2_homolog", "PoET-2", "homolog", "neutral_other"),
        ("EvoDiff", "EvoDiff", "uncond", "neutral_other"),
        ("progen3_762m_uncond", "ProGen3", "uncond", "progen_lineage"),
    ]
    rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    cid = 0

    # Contiguous bg_nat prefix: 10 shards x 4 strata x 2 seqs = 80 bg_nat (len 60..135 so some get crop views!)
    bg_by_shard: Dict[int, List[int]] = {sh: [] for sh in range(10)}
    for sh in range(10):
        for sid, st_nm in enumerate(NAT_STRATA_ORDER):
            for k in range(2):
                L = int(rng.randint(65, 135))
                seq = _rand_seq(rng, L)
                idx = len(rows)
                rows.append(
                    {
                        "v4_idx": idx,
                        "seq_sha256": _sha256(seq),
                        "norm_trim_sha256": _sha256(seq[10:-5]),
                        "seq_len": L,
                        "label": 0,
                        "role": "bg_nat",
                        "cell": "",
                        "arch": "",
                        "conditioning": "",
                        "family_group": "",
                        "wave": "nat12k" if k == 0 else "aux26",
                        "nat_stratum": st_nm,
                        "template_kind": "",
                        "template_id": "",
                        "matched_nat_sha": "",
                        "component_id": cid,
                        "component_size": 1,
                        "shard": sh,
                        "fold": sh // 2,
                        "subfold": sh % 2,
                        "seq": seq,
                    }
                )
                bg_by_shard[sh].append(idx)
                cid += 1

    # Synthetic cells: 10 shards x 4 cells x 2 seqs = 80 syn (pair 1 per shard for poet2_homolog to a bg_nat!)
    for sh in range(10):
        for c_i, (cname, arch, cond, fgrp) in enumerate(cell_specs):
            for k in range(2):
                L = int(rng.randint(65, 135))
                seq = _rand_seq(rng, L)
                idx = len(rows)
                paired_nat_idx = bg_by_shard[sh][0] if (cname == "poet2_homolog" and k == 0) else None
                comp_use = int(rows[paired_nat_idx]["component_id"]) if paired_nat_idx is not None else cid
                if paired_nat_idx is None:
                    cid += 1
                rows.append(
                    {
                        "v4_idx": idx,
                        "seq_sha256": _sha256(seq),
                        "norm_trim_sha256": _sha256(seq[10:-5]),
                        "seq_len": L,
                        "label": 1,
                        "role": "syn",
                        "cell": cname,
                        "arch": arch,
                        "conditioning": cond,
                        "family_group": fgrp,
                        "wave": "partb",
                        "nat_stratum": "",
                        "template_kind": "",
                        "template_id": "",
                        "matched_nat_sha": str(rows[paired_nat_idx]["seq_sha256"]) if paired_nat_idx is not None else "",
                        "component_id": comp_use,
                        "component_size": 2 if paired_nat_idx is not None else 1,
                        "shard": sh,
                        "fold": sh // 2,
                        "subfold": sh % 2,
                        "seq": seq,
                    }
                )
                if paired_nat_idx is not None:
                    nr = rows[paired_nat_idx]
                    pair_rows.append(
                        {
                            "syn_v4_idx": idx,
                            "nat_v4_idx": paired_nat_idx,
                            "syn_sha256": _sha256(seq),
                            "nat_sha256": nr["seq_sha256"],
                            "cell": cname,
                            "arch": arch,
                            "conditioning": cond,
                            "nat_role": "bg_nat",
                            "nat_stratum": nr["nat_stratum"],
                            "component_id": comp_use,
                            "shard": sh,
                            "fold": sh // 2,
                            "subfold": sh % 2,
                        }
                    )

    seq_cols = [
        "v4_idx", "seq_sha256", "norm_trim_sha256", "seq_len", "label", "role",
        "cell", "arch", "conditioning", "family_group", "wave", "nat_stratum",
        "template_kind", "template_id", "matched_nat_sha",
        "component_id", "component_size", "shard", "fold", "subfold", "seq",
    ]
    with (sdir / "v4_sequences.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=seq_cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    pair_cols = [
        "syn_v4_idx", "nat_v4_idx", "syn_sha256", "nat_sha256", "cell", "arch",
        "conditioning", "nat_role", "nat_stratum", "component_id", "shard", "fold", "subfold",
    ]
    with (sdir / "v4_matched_pairs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pair_cols, delimiter="\t")
        w.writeheader()
        w.writerows(pair_rows)

    with (sdir / "v4_viral_exclusions.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["seq_sha256", "role", "cell", "wave", "nat_stratum", "seq_len", "max_viral_fid", "qcov", "tcov", "viral_target"])

    cell_names = [c[0] for c in cell_specs]
    meta = {
        "version": "v4.4-synth",
        "n_folds": 5,
        "n_subfolds": 2,
        "n_shards": 10,
        "cell_names": cell_names,
        "family_slices": {
            "all_31": cell_names,
            "non_esm_23": [c[0] for c in cell_specs if c[3] != "esm_lineage"],
            "non_progen_27": [c[0] for c in cell_specs if c[3] != "progen_lineage"],
            "neutral_19": [c[0] for c in cell_specs if c[3] == "neutral_other"],
        },
        "generalization_protocols": {
            "loao_PoET-2": {"kind": "loao", "held_out_archs": ["PoET-2"], "eval_cells_filter": None},
            "lofo_esm_lineage_strict": {
                "kind": "lofo_strict",
                "held_out_archs": ["ESM-3"],
                "eval_conditioning_filter": None,
            },
        },
    }
    meta["provenance"] = compute_v4_split_provenance(sdir, version=meta["version"])
    (sdir / "v4_split_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return sdir


def test_end_to_end_synthetic_sweep_and_provenance() -> None:
    # Build one deterministic mini ESM-2 (3 layers, 1280d) and clone fresh per loader call
    base_model, base_alph = _make_mini_esm2_1280(num_layers=3, seed=123)
    base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

    def _loader():
        m, alph = _make_mini_esm2_1280(num_layers=3, seed=123)
        m.load_state_dict(base_sd, strict=True)
        return m, alph

    with tempfile.TemporaryDirectory(prefix="esm2_v44_sweep_test_") as td:
        tmp = Path(td)
        sdir = _write_synthetic_v4_split(tmp)
        out_dir = tmp / "out"

        parser = sw.build_arg_parser()
        args = parser.parse_args(
            [
                "--phase", "all",
                "--v4-split-dir", str(sdir),
                "--oob-shards", "1",
                "--out-dir", str(out_dir),
                "--devices", "cpu",
                "--skip-split-gate",
                "--k-basis", "96",
                "--k-basis-l12", "72",
                "--samples-per-nat", "8",
                "--extract-batch-size", "16",
                "--head-d-models", "128,256",
                "--head-seeds", "2",
                "--head-folds", "0,1",
                "--head-gen-protocols", "loao_PoET-2,lofo_esm_lineage_strict",
                "--head-epochs", "2",
                "--head-batch-size", "32",
                "--lp-seeds", "2",
                "--lp-epochs", "3",
                "--lp-batch-size", "32",
                "--lora-ranks", "2,4,8",
                "--lora-alpha-mode", "equal_r",
                "--lora-folds", "0,1",
                "--lora-gen-protocols", "loao_PoET-2,lofo_esm_lineage_strict",
                "--lora-epochs", "1",
                "--lora-gen-epochs", "1",
                "--lora-micro-batch-size", "16",
                "--lora-effective-batch-size", "32",
                "--lora-eval-batch-size", "32",
                "--lora-wise-alphas", "0.50",
            ]
        )
        sw.run_sweep(args, esm_loader_fn=_loader)

        # Verify all expected artifacts exist and match schema/provenance
        summary_p = out_dir / "sweep_summary.json"
        report_p = out_dir / "sweep_report.txt"
        oof_p = out_dir / "oof_predictions_esm2_v44.tsv"
        assert summary_p.is_file() and report_p.is_file() and oof_p.is_file()

        summ = json.loads(summary_p.read_text(encoding="utf-8"))
        ds = load_v4_dataset(sdir, prepare_views=True, crop_jitter_prob=0.35, seed=42, verify_provenance=True)
        assert summ["split_sha256"] == ds.split_sha256
        assert summ["all_eval_folds"] == [0, 1] and summ["matched_folds"] == [0, 1]

        expected_modes = {
            "head188_d128_s0", "head188_d128_ens2",
            "head188_d256_s0", "head188_d256_ens2",
            "pangram_lp_ens3",
            "lora_r2_bestep", "lora_r2_bestwise",
            "lora_r4_bestep", "lora_r4_bestwise",
            "lora_r8_bestep", "lora_r8_bestwise",
        }
        assert expected_modes <= set(summ["ordered_modes"]), f"Missing modes: {expected_modes - set(summ['ordered_modes'])}"

        # Verify d_model=256 has strictly more params than d_model=128
        f0_heads = torch.load(out_dir / "heads" / "main_fold0.pt", map_location="cpu", weights_only=False)
        p128 = f0_heads["heads_by_d_model"][128]["n_params"]
        p256 = f0_heads["heads_by_d_model"][256]["n_params"]
        assert p256 > 2 * p128, f"Expected d=256 params ({p256}) > 2x d=128 params ({p128})"

        # Verify LoRA alpha == r and strictly increasing parameter counts for r=2 < 4 < 8
        lp_params = []
        for r in (2, 4, 8):
            lo = torch.load(out_dir / "lora" / f"main_r{r}_fold0.pt", map_location="cpu", weights_only=False)
            assert abs(lo["alpha"] - float(r)) < 1e-12, f"Expected alpha={r}, got {lo['alpha']}"
            lp_params.append(int(lo["n_lora_params"]))
        assert lp_params[0] < lp_params[1] < lp_params[2], f"Expected r=2<4<8 params, got {lp_params}"
        assert lp_params[1] == 2 * lp_params[0] and lp_params[2] == 4 * lp_params[0]

        # Verify exact LP-FT parity (HLastSummaryCache LP == live PangramBackboneLoRADetector alpha=0)
        lp_init_f0 = torch.load(out_dir / "lp_inits" / "main_fold0.pt", map_location="cpu", weights_only=False)
        lo_r2_f0 = torch.load(out_dir / "lora" / "main_r2_fold0.pt", map_location="cpu", weights_only=False)
        lp_best_idx = int(f0_heads["pangram_lp"]["best_seed_idx"])
        lp_cached_ev = f0_heads["pangram_lp"]["per_seed_eval_logits"][lp_best_idx]
        lp_live_ev = lo_r2_f0["logits"]["lp_init"]
        max_diff = float(np.max(np.abs(lp_cached_ev - lp_live_ev)))
        assert max_diff < 1e-4, f"Stage-A LP cache vs live alpha=0 mismatch: max_abs_diff={max_diff:.3e}!"

        # Verify generalization results populated for BOTH heads AND all 3 LoRA ranks
        for proto in ("loao_PoET-2", "lofo_esm_lineage_strict"):
            assert proto in summ["generalization_fold0"]
            for m in ("head188_d128_ens2", "head188_d256_ens2", "lora_r2_bestwise", "lora_r4_bestwise", "lora_r8_bestwise"):
                val = summ["generalization_fold0"][proto][m]["cb_pauc2_bal"]
                assert math.isfinite(val), f"Non-finite {proto}/{m} cb_pauc2_bal: {val}"

        # Verify resume skips completed jobs cleanly without calling _loader again
        def _forbid_loader():
            raise AssertionError("Resume should NOT invoke ESM-2 loader when all artifacts are complete!")
        sw.run_sweep(args, esm_loader_fn=_forbid_loader)

        # Verify tampered split_sha256 fails closed!
        tampered = torch.load(out_dir / "lora" / "main_r2_fold0.pt", map_location="cpu", weights_only=False)
        tampered["split_sha256"] = "0" * 64
        torch.save(tampered, out_dir / "lora" / "main_r2_fold0.pt")
        got_err = False
        try:
            sw.run_phase_aggregate(ds, args, out_dir)
        except RuntimeError as exc:
            got_err = "split_sha256" in str(exc)
        assert got_err, "Aggregator failed to reject tampered split_sha256!"

    print(
        f"[PASS] test_end_to_end_synthetic_sweep_and_provenance "
        f"(p128={p128:,}, p256={p256:,}, lora_params={lp_params}, lp_ft_max_diff={max_diff:.2e})",
        flush=True,
    )


def main() -> None:
    test_lora_alpha_resolution()
    test_real_v44_stage_a_weight_conservation_and_f0_superset()
    test_end_to_end_synthetic_sweep_and_provenance()
    print("\nALL ESM-2 v4.4 SWEEP TESTS PASSED (3/3).", flush=True)


if __name__ == "__main__":
    main()
