#!/usr/bin/env python3
"""Unit & integration tests for Wave 5.5 disjoint inputs, job routing, and v2.2 mining/training."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import sys

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

from unittest import mock

from common import match_target_lengths, parse_fasta  # noqa: E402
from train_pertoken_detector import (  # noqa: E402
    CellSeqData,
    D_EMB,
    D_TOK,
    L_MAX_TRIM,
    NatSeqData,
    PerTokenDetector,
    RawTokenCache,
    WAVE55_AUX_SPECS,
    build_argparser,
    load_aux_natural_mining_pool,
    load_wave55_auxiliary_pool,
    mine_wave55_and_build_v22_split,
    plan_two_view_inputs,
    predict_logits,
    run_training_and_benchmark,
    train_pertoken_detector,
)


class TestWave55V22Pipeline(unittest.TestCase):
    def test_job_routing_and_disjoint_input_files(self) -> None:
        w55_sh = (ROUND2_DIR / "run_wave55_all.sh").read_text(encoding="utf-8")
        pilot_sh = (ROUND2_DIR / "run_pilot.sh").read_text(encoding="utf-8")

        jobs_block = re.search(r"JOBS_SPEC=\(\s*(.*?)\s*\)", w55_sh, re.S)
        self.assertIsNotNone(jobs_block)
        job_tags = re.findall(r'"(w55_[A-Za-z0-9_]+):(\d+)"', jobs_block.group(1))
        self.assertEqual(len(job_tags), 19)

        pilot_cells: dict[str, str] = {}
        for m in re.finditer(r'"(w55_[A-Za-z0-9_]+)\|([^"]+)"', pilot_sh):
            pilot_cells[m.group(1)] = m.group(2)

        w55_inputs_dir = ROUND2_DIR / "inputs_cache" / "wave55"
        for tag, n_str in job_tags:
            self.assertIn(tag, pilot_cells, f"Missing {tag} in run_pilot.sh")
            self.assertGreater(int(n_str), 0)
            spec_str = pilot_cells[tag]
            for ref in re.findall(r"\$W55_INPUTS/(\S+)", spec_str):
                fp = w55_inputs_dir / ref
                self.assertTrue(fp.is_file() and fp.stat().st_size > 100, f"Missing Wave-5.5 input file: {fp}")

        # Verify pairwise disjointness across all Wave-5.5 cluster & monomer JSONs
        seen_ids: set[str] = set()
        for jf in sorted(w55_inputs_dir.glob("*.json")):
            entries = json.loads(jf.read_text(encoding="utf-8"))
            self.assertGreater(len(entries), 100)
            for e in entries:
                cid = str(e.get("cluster_id") or e.get("acc"))
                self.assertNotIn(cid, seen_ids, f"Duplicate conditioning id {cid} in {jf.name}")
                seen_ids.add(cid)

        # Verify COMBINED_NAT_REF in run_wave55_all.sh does NOT end in .fasta (so identity_filter.py *.fasta skips it!)
        self.assertNotIn("_combined_nat_ref.fasta", w55_sh)
        self.assertIn(".combined_nat_ref.fa", w55_sh)

        # Verify zero sequence overlap with natural_strata_12k.fasta AND AFDB monomer pLDDT QC >= 70.0
        nat_12k = {s for _, s in parse_fasta(ROUND2_DIR / "natural_strata_12k.fasta")}
        self.assertEqual(len(nat_12k), 12000)
        w55_template_seqs: set[str] = set()
        for jf in sorted(w55_inputs_dir.glob("*.json")):
            entries = json.loads(jf.read_text(encoding="utf-8"))
            is_afdb = jf.name.startswith("afdb_")
            for e in entries:
                if "homologs" in e:
                    for hseq in e["homologs"]:
                        self.assertNotIn(hseq, nat_12k)
                        w55_template_seqs.add(hseq)
                elif "native_seq" in e:
                    self.assertNotIn(e["native_seq"], nat_12k)
                    w55_template_seqs.add(e["native_seq"])
                    if is_afdb:
                        self.assertIn("mean_plddt", e, f"Missing mean_plddt in {jf.name}")
                        self.assertGreaterEqual(float(e["mean_plddt"]), 70.0, f"Low pLDDT in {jf.name}: {e}")

        aux_nat_fp = ROUND2_DIR / "natural_aux_hardmine_pool.fasta"
        if aux_nat_fp.is_file():
            aux_recs = parse_fasta(aux_nat_fp)
            self.assertEqual(len(aux_recs), 9000)
            aux_seqs = [s for _, s in aux_recs]
            self.assertEqual(len(aux_seqs), len(set(aux_seqs)))
            self.assertTrue(nat_12k.isdisjoint(aux_seqs))
            self.assertTrue(w55_template_seqs.isdisjoint(aux_seqs))
            n_pre = sum(1 for h, _ in aux_recs if "stratum=Pre2021_InDist" in h)
            n_dm = sum(1 for h, _ in aux_recs if "stratum=DarkMatter_Metagenomic" in h)
            self.assertEqual(n_pre, 4500)
            self.assertEqual(n_dm, 4500)

    def test_wave55_loader_and_v22_mining_no_leakage(self) -> None:
        rng = np.random.RandomState(123)
        aas = list("ACDEFGHIKLMNPQRSTVWY")

        def rand_seq(ln: int = 80) -> str:
            return "".join(rng.choice(aas, size=ln))

        locked_seq = rand_seq(85)
        cells = {
            cname: CellSeqData(
                spec=SimpleNamespace(name=cname, arch=f"Arch_{i % 4}", conditioning="uncond"),
                seqs=[locked_seq if i == 0 else rand_seq(85), rand_seq(90)],
            )
            for i, (_fn, cname, _cap) in enumerate(WAVE55_AUX_SPECS[:3])
        }

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            for idx_s, (fname, _cname, _cap) in enumerate(WAVE55_AUX_SPECS[:3]):
                lines = []
                if idx_s == 0:
                    # Include locked_seq to verify global benchmark deduplication
                    lines.append(f">dup_0\n{locked_seq}")
                for j in range(40):
                    lines.append(f">s_{idx_s}_{j}\n{rand_seq(80 + (j % 15))}")
                (tdir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

            pools = load_wave55_auxiliary_pool(tdir, cells, holdout_frac=0.15, seed=77)
            self.assertEqual(len(pools), 3)
            for cname, wp in pools.items():
                self.assertEqual(len(wp.mine_seqs) + len(wp.eval_seqs), 40)
                self.assertEqual(len(wp.eval_seqs), 6)
                self.assertNotIn(locked_seq, wp.mine_seqs)
                self.assertNotIn(locked_seq, wp.eval_seqs)
                self.assertTrue(set(wp.mine_seqs).isdisjoint(wp.eval_seqs))

        # Synthetic tensor smoke test of mine_wave55_and_build_v22_split + Scratch/Warm-Start training
        n_nat = 30
        n_anc = 24
        n_w55_a = 20
        n_w55_b = 20
        n_canon = n_nat + n_anc + n_w55_a + n_w55_b
        crop_view_of = np.full(n_canon, -1, dtype=np.int64)
        # Attach crop views to 10 canonical sequences
        for ci in range(0, n_canon, 7):
            crop_view_of[ci] = n_canon + len(np.flatnonzero(crop_view_of >= 0))
        n_views = n_canon + int(np.sum(crop_view_of >= 0))

        L = 24
        torch.manual_seed(7)
        union_tok = torch.randn(n_views, L, D_TOK, dtype=torch.float16)
        union_mask = torch.ones(n_views, L, dtype=torch.bool)
        union_glob = torch.randn(n_views, D_EMB, dtype=torch.float32)
        slot_of_global = np.arange(n_views, dtype=np.int64)

        nat_tr_g = np.arange(0, n_nat, dtype=np.int64)
        anc_syn_g = np.arange(n_nat, n_nat + n_anc, dtype=np.int64)
        w55_a_g = np.arange(n_nat + n_anc, n_nat + n_anc + n_w55_a, dtype=np.int64)
        w55_b_g = np.arange(n_nat + n_anc + n_w55_a, n_canon, dtype=np.int64)
        elig = {"cell_a": (w55_a_g, 8), "cell_b": (w55_b_g, 6)}

        teacher = train_pertoken_detector(
            union_tok[: n_nat + n_anc],
            union_mask[: n_nat + n_anc],
            union_glob[: n_nat + n_anc],
            np.r_[np.zeros(n_nat, dtype=np.float32), np.ones(n_anc, dtype=np.float32)],
            epochs=2,
            batch_size=16,
            seed=11,
        )

        # 1. 2-split OOB path
        sp_oob = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell=elig,
            crop_view_of=crop_view_of,
            oob_epochs=2,
            batch_size=16,
            seed=19,
        )
        self.assertLessEqual(sp_oob.n_mined_syn_canon, 14)
        self.assertGreater(sp_oob.n_mined_syn_canon, 0)
        # Every slot in sp_oob.slots must be strictly unique (1x no-duplication invariant!)
        self.assertEqual(len(sp_oob.slots), len(np.unique(sp_oob.slots)))

        # Check canonical positive/negative total weight balance
        n_canon_in_split = n_anc + sp_oob.n_mined_syn_canon + n_nat
        canon_w = sp_oob.weights[:n_canon_in_split]
        canon_y = sp_oob.labels[:n_canon_in_split]
        self.assertAlmostEqual(float(canon_w[canon_y == 1].sum()), float(canon_w[canon_y == 0].sum()), places=3)

        # 2. Precomputed 5-fold OOF path + Warm-Start training
        sp_pre = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell=elig,
            crop_view_of=crop_view_of,
            precomputed_nat_oob=np.linspace(-3.0, 5.0, n_nat, dtype=np.float32),
            precomputed_w55_oob={
                "cell_a": np.linspace(-1.0, 6.0, n_w55_a, dtype=np.float32),
                "cell_b": np.linspace(-2.0, 4.0, n_w55_b, dtype=np.float32),
            },
            seed=19,
        )
        self.assertEqual(len(sp_pre.slots), len(np.unique(sp_pre.slots)))
        sl_t = torch.tensor(sp_pre.slots, dtype=torch.long)
        teacher_sd = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        net_wrm = train_pertoken_detector(
            union_tok,
            union_mask,
            union_glob,
            sp_pre.labels,
            epochs=2,
            batch_size=16,
            lr=3e-4,
            sample_weights=sp_pre.weights,
            init_state_dict=teacher_sd,
            seed=23,
            train_slots=sl_t,
        )
        self.assertIsInstance(net_wrm, PerTokenDetector)

        # Verify slot-indexed training & predict_logits match contiguous slicing bit-for-bit
        net_contig = train_pertoken_detector(
            union_tok[sl_t],
            union_mask[sl_t],
            union_glob[sl_t],
            sp_pre.labels,
            epochs=2,
            batch_size=16,
            lr=3e-4,
            sample_weights=sp_pre.weights,
            init_state_dict=teacher_sd,
            seed=23,
        )
        lg_slots = predict_logits(net_wrm, union_tok, union_mask, union_glob, batch_size=7, slots=sl_t)
        lg_contig = predict_logits(net_contig, union_tok[sl_t], union_mask[sl_t], union_glob[sl_t], batch_size=7)
        np.testing.assert_allclose(lg_slots, lg_contig, rtol=1e-5, atol=1e-5)

    def test_grouped_split_nat_dedup_and_fallback_group_uniqueness(self) -> None:
        rng = np.random.RandomState(456)
        aas = list("ACDEFGHIKLMNPQRSTVWY")

        def rand_seq(ln: int = 85) -> str:
            return "".join(rng.choice(aas, size=ln))

        nat_seq = rand_seq(88)
        fname, cname, _ = WAVE55_AUX_SPECS[0]
        cells = {
            cname: CellSeqData(
                spec=SimpleNamespace(name=cname, arch="Arch_Test", conditioning="homolog"),
                seqs=[rand_seq(85)],
            )
        }
        group_of_seq: dict[str, str] = {}
        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            lines = [f">nat_dup ctx=G_NAT\n{nat_seq}"]
            for g_idx in range(15):
                for rep_i in range(3):
                    s = rand_seq(80 + g_idx)
                    group_of_seq[s] = f"ctx=GRP_{g_idx:02d}"
                    lines.append(f">item_{g_idx}_{rep_i} ctx=GRP_{g_idx:02d}\n{s}")
            (tdir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

            pools = load_wave55_auxiliary_pool(tdir, cells, holdout_frac=0.20, seed=99, extra_seen=[nat_seq])
            wp = pools[cname]
            self.assertNotIn(nat_seq, wp.mine_seqs)
            self.assertNotIn(nat_seq, wp.eval_seqs)
            self.assertEqual(len(wp.mine_seqs) + len(wp.eval_seqs), 45)
            mine_grps = {group_of_seq[s] for s in wp.mine_seqs}
            eval_grps = {group_of_seq[s] for s in wp.eval_seqs}
            self.assertGreater(len(eval_grps), 0)
            self.assertTrue(mine_grps.isdisjoint(eval_grps), f"Group leaked across 85/15 split: {mine_grps & eval_grps}")

        # Verify match_target_lengths fallback preserves unique_group_key when enough groups exist
        cands = []
        for g_idx in range(12):
            for rep_i in range(3):
                cands.append((f"id_{g_idx}_{rep_i} EC=1.1.1.{g_idx}", "A" * (90 + g_idx)))
        # Targets far away (300..309) force 100% through unmatched_targets fallback
        selected = match_target_lengths(cands, [300 + k for k in range(10)], seed=7, unique_group_key="EC=")
        self.assertEqual(len(selected), 10)
        sel_ecs = [re.search(r"EC=(\S+)", h).group(1) for h, _ in selected]
        self.assertEqual(len(sel_ecs), len(set(sel_ecs)))

    def test_aux_nat_loader_and_pos_vs_posneg_invariants(self) -> None:
        rng = np.random.RandomState(321)
        aas = list("ACDEFGHIKLMNPQRSTVWY")

        def rand_seq(ln: int = 85) -> str:
            return "".join(rng.choice(aas, size=ln))

        seen_seq = rand_seq(88)
        with tempfile.TemporaryDirectory() as tmpd:
            aux_fa = Path(tmpd) / "aux_nat.fasta"
            lines = [f">seen_0 stratum=Pre2021_InDist\n{seen_seq}"]
            for i in range(12):
                lines.append(f">pre_{i} stratum=Pre2021_InDist\n{rand_seq(80 + i)}")
            for i in range(10):
                lines.append(f">dm_{i} stratum=DarkMatter_Metagenomic\n{rand_seq(90 + i)}")
            aux_fa.write_text("\n".join(lines) + "\n", encoding="utf-8")

            aux_pools = load_aux_natural_mining_pool(aux_fa, cap_per_stratum=6, extra_seen=[seen_seq])
            self.assertEqual(list(aux_pools.keys()), ["Pre2021_InDist", "DarkMatter_Metagenomic"])
            self.assertEqual(len(aux_pools["Pre2021_InDist"].seqs), 12)
            self.assertEqual(len(aux_pools["DarkMatter_Metagenomic"].seqs), 10)
            self.assertEqual(aux_pools["Pre2021_InDist"].mined_cap_full, 6)
            self.assertNotIn(seen_seq, aux_pools["Pre2021_InDist"].seqs)

        # Verify Pos-Only bit-for-bit identity + Pos+Neg artifact guard ([q85, q995]) + 50/50 canonical weight balance
        n_nat = 40
        n_anc = 24
        n_w55 = 24
        n_aux_pre = 16
        n_aux_dm = 16
        n_canon = n_nat + n_anc + n_w55 + n_aux_pre + n_aux_dm
        crop_view_of = np.full(n_canon, -1, dtype=np.int64)
        for ci in range(0, n_canon, 6):
            crop_view_of[ci] = n_canon + len(np.flatnonzero(crop_view_of >= 0))
        n_views = n_canon + int(np.sum(crop_view_of >= 0))

        L = 20
        torch.manual_seed(13)
        union_tok = torch.randn(n_views, L, D_TOK, dtype=torch.float16)
        union_mask = torch.ones(n_views, L, dtype=torch.bool)
        union_glob = torch.randn(n_views, D_EMB, dtype=torch.float32)
        slot_of_global = np.arange(n_views, dtype=np.int64)

        nat_tr_g = np.arange(0, n_nat, dtype=np.int64)
        anc_syn_g = np.arange(n_nat, n_nat + n_anc, dtype=np.int64)
        w55_g = np.arange(n_nat + n_anc, n_nat + n_anc + n_w55, dtype=np.int64)
        aux_pre_g = np.arange(n_nat + n_anc + n_w55, n_nat + n_anc + n_w55 + n_aux_pre, dtype=np.int64)
        aux_dm_g = np.arange(n_nat + n_anc + n_w55 + n_aux_pre, n_canon, dtype=np.int64)

        teacher = train_pertoken_detector(
            union_tok[: n_nat + n_anc],
            union_mask[: n_nat + n_anc],
            union_glob[: n_nat + n_anc],
            np.r_[np.zeros(n_nat, dtype=np.float32), np.ones(n_anc, dtype=np.float32)],
            epochs=2,
            batch_size=16,
            seed=17,
        )

        # 1) Precomputed path: plant extreme > q995 outlier artifacts at last 3 indices of each aux stratum
        nat_oob = np.linspace(-4.0, 4.0, n_nat, dtype=np.float32)
        q995_expected = float(np.quantile(nat_oob, 0.995))
        w55_oob = {"cell_a": np.linspace(-1.0, 5.0, n_w55, dtype=np.float32)}
        aux_pre_scores = np.r_[
            np.linspace(-2.0, q995_expected - 0.05, n_aux_pre - 3, dtype=np.float32),
            np.array([q995_expected + 1.5, q995_expected + 4.0, q995_expected + 9.0], dtype=np.float32),
        ]
        aux_dm_scores = np.r_[
            np.linspace(1.5, q995_expected - 0.02, n_aux_dm - 3, dtype=np.float32),
            np.array([q995_expected + 0.8, q995_expected + 3.0, q995_expected + 7.5], dtype=np.float32),
        ]

        sp_pos_only = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell={"cell_a": (w55_g, 10)},
            crop_view_of=crop_view_of,
            precomputed_nat_oob=nat_oob,
            precomputed_w55_oob=w55_oob,
            seed=29,
        )
        sp_with_aux = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell={"cell_a": (w55_g, 10)},
            crop_view_of=crop_view_of,
            precomputed_nat_oob=nat_oob,
            precomputed_w55_oob=w55_oob,
            aux_nat_elig_by_stratum={"Pre2021_InDist": (aux_pre_g, 6), "DarkMatter_Metagenomic": (aux_dm_g, 6)},
            precomputed_aux_nat_oob={"Pre2021_InDist": aux_pre_scores, "DarkMatter_Metagenomic": aux_dm_scores},
            posneg_rel_weight=1.35,
            seed=29,
        )

        # Bit-for-bit identical Pos-Only split whether or not aux_nat is passed!
        np.testing.assert_array_equal(sp_pos_only.slots, sp_with_aux.slots)
        np.testing.assert_array_equal(sp_pos_only.labels, sp_with_aux.labels)
        np.testing.assert_allclose(sp_pos_only.weights, sp_with_aux.weights, rtol=0, atol=0)

        # Pos+Neg invariants: 1x unique slots, > q995 artifacts excluded, exact 50/50 canonical weight balance
        self.assertIsNotNone(sp_with_aux.posneg_slots)
        assert sp_with_aux.posneg_slots is not None and sp_with_aux.posneg_labels is not None and sp_with_aux.posneg_weights is not None
        assert sp_with_aux.selected_aux_nat_global_by_stratum is not None
        self.assertGreater(sp_with_aux.n_mined_aux_nat_canon, 0)
        self.assertEqual(len(sp_with_aux.posneg_slots), len(np.unique(sp_with_aux.posneg_slots)))
        outlier_globals = set(aux_pre_g[-3:].tolist() + aux_dm_g[-3:].tolist())
        mined_aux_globals = set(sp_with_aux.selected_aux_nat_global_by_stratum["Pre2021_InDist"].tolist()) | set(
            sp_with_aux.selected_aux_nat_global_by_stratum["DarkMatter_Metagenomic"].tolist()
        )
        self.assertTrue(outlier_globals.isdisjoint(mined_aux_globals), "Artifact > q995 leaked into mined aux naturals!")

        n_canon_pn = n_anc + sp_with_aux.n_mined_syn_canon + n_nat + sp_with_aux.n_mined_aux_nat_canon
        pn_w_c = sp_with_aux.posneg_weights[:n_canon_pn]
        pn_y_c = sp_with_aux.posneg_labels[:n_canon_pn]
        self.assertAlmostEqual(float(pn_w_c[pn_y_c == 1].sum()), float(pn_w_c[pn_y_c == 0].sum()), places=3)

        # 2) Live 2-split OOB path also preserves bit-for-bit Pos-Only identity
        sp_oob_pos = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell={"cell_a": (w55_g, 8)},
            crop_view_of=crop_view_of,
            oob_epochs=2,
            batch_size=16,
            seed=41,
        )
        sp_oob_pn = mine_wave55_and_build_v22_split(
            union_tok=union_tok,
            union_mask=union_mask,
            union_glob=union_glob,
            slot_of_global=slot_of_global,
            nat_tr_global=nat_tr_g,
            anchor_syn_global=anc_syn_g,
            net_teacher=teacher,
            w55_elig_by_cell={"cell_a": (w55_g, 8)},
            crop_view_of=crop_view_of,
            oob_epochs=2,
            batch_size=16,
            aux_nat_elig_by_stratum={"Pre2021_InDist": (aux_pre_g, 5), "DarkMatter_Metagenomic": (aux_dm_g, 5)},
            seed=41,
        )
        np.testing.assert_array_equal(sp_oob_pos.slots, sp_oob_pn.slots)
        np.testing.assert_allclose(sp_oob_pos.weights, sp_oob_pn.weights, rtol=0, atol=0)
        self.assertIsNotNone(sp_oob_pn.posneg_slots)

    def test_end_to_end_pipeline_smoke_pos_vs_posneg(self) -> None:
        """Exercise full run_training_and_benchmark (LOAO + Part B + 4 v2.2 checkpoints + report 3f) on CPU."""
        rng = np.random.RandomState(2026)
        aas = list("ACDEFGHIKLMNPQRSTVWY")

        def rand_seq(ln: int = 125) -> str:
            return "M" + "".join(rng.choice(aas, size=ln - 1))

        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            nat_fa = tdir / "nat.fasta"
            aux_fa = tdir / "aux_nat.fasta"
            w55_dir = tdir / "w55_filt"
            w55_dir.mkdir()

            nat_seqs: list[str] = []
            nat_strata: list[str] = []
            nat_lines: list[str] = []
            for st_name in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
                for i in range(15):
                    s = rand_seq(120 + (i % 10))
                    nat_seqs.append(s)
                    nat_strata.append(st_name)
                    nat_lines.append(f">{st_name}_{i} stratum={st_name}\n{s}")
            nat_fa.write_text("\n".join(nat_lines) + "\n", encoding="utf-8")

            aux_lines: list[str] = []
            for st_name in ("Pre2021_InDist", "DarkMatter_Metagenomic"):
                for i in range(25):
                    aux_lines.append(f">aux_{st_name}_{i} stratum={st_name}\n{rand_seq(122 + (i % 8))}")
            aux_fa.write_text("\n".join(aux_lines) + "\n", encoding="utf-8")

            # Use 2 real WAVE55_AUX_SPECS cell names across 2 distinct architectures
            (fn_a, cname_a, _), (fn_b, cname_b, _) = WAVE55_AUX_SPECS[0], WAVE55_AUX_SPECS[1]
            cells = {
                cname_a: CellSeqData(
                    spec=SimpleNamespace(name=cname_a, arch="PoET-2", conditioning="homolog", in_clean_pool=True),
                    seqs=[rand_seq(124 + k) for k in range(20)],
                    v1_count=20,
                ),
                cname_b: CellSeqData(
                    spec=SimpleNamespace(name=cname_b, arch="Dayhoff", conditioning="homolog", in_clean_pool=True),
                    seqs=[rand_seq(126 + k) for k in range(20)],
                    v1_count=20,
                ),
            }
            for fn_w, tag_w in ((fn_a, "A"), (fn_b, "B")):
                w_lines = [f">w_{tag_w}_{g}_{r} ctx=G_{tag_w}_{g}\n{rand_seq(123 + g)}" for g in range(8) for r in range(3)]
                (w55_dir / fn_w).write_text("\n".join(w_lines) + "\n", encoding="utf-8")

            stratum_indices = {
                st: np.array([i for i, x in enumerate(nat_strata) if x == st], dtype=np.int64)
                for st in dict.fromkeys(nat_strata)
            }
            nat_data = NatSeqData(seqs=nat_seqs, strata=nat_strata, stratum_indices=stratum_indices)

            def fake_load(_nat_p: Path, wave5_dir: Path | None = None):
                return {k: CellSeqData(spec=v.spec, seqs=list(v.seqs), v1_count=v.v1_count) for k, v in cells.items()}, nat_data

            def fake_extract(
                all_seqs: list[str],
                n_naturals: int,
                device: str = "cpu",
                batch_size: int = 64,
                k_basis: int = 32,
                samples_per_nat: int = 6,
                trim_mode: str = "pre_esm",
                crop_jitter_prob: float = 0.35,
                crop_jitter_n_max: int = 60,
                crop_jitter_c_max: int = 35,
                indist_nat_indices: np.ndarray | None = None,
                strip_tags: bool | None = None,
            ):
                view_specs, crop_view_of = plan_two_view_inputs(
                    all_seqs,
                    trim_mode=trim_mode,
                    crop_jitter_prob=crop_jitter_prob,
                    crop_jitter_n_max=crop_jitter_n_max,
                    crop_jitter_c_max=crop_jitter_c_max,
                    strip_tags=strip_tags,
                )
                s_int_list = [sp[1] for sp in view_specs]
                n_tot = len(view_specs)
                l_max = L_MAX_TRIM
                l_act = 16
                g_rng = torch.Generator().manual_seed(101)
                B24, _ = torch.linalg.qr(torch.randn(D_EMB, k_basis, generator=g_rng))
                B33, _ = torch.linalg.qr(torch.randn(D_EMB, k_basis, generator=g_rng))
                aa_map = {c: idx for idx, c in enumerate("ACDEFGHIKLMNPQRSTVWY")}
                aa_cpu = torch.zeros((n_tot, l_max), dtype=torch.uint8)
                for vi, s_int in enumerate(s_int_list):
                    for ti in range(l_act):
                        aa_cpu[vi, ti] = aa_map[s_int[ti % len(s_int)]]
                mask_cpu = torch.zeros((n_tot, l_max), dtype=torch.bool)
                mask_cpu[:, :l_act] = True
                coef24 = torch.zeros((n_tot, l_max, k_basis), dtype=torch.float16)
                coef33 = torch.zeros((n_tot, l_max, k_basis), dtype=torch.float16)
                coef24[:, :l_act] = torch.randn((n_tot, l_act, k_basis), generator=g_rng).half()
                coef33[:, :l_act] = torch.randn((n_tot, l_act, k_basis), generator=g_rng).half()
                lp20 = torch.zeros((n_tot, l_max, 20), dtype=torch.float16)
                lp20[:, :l_act] = torch.log_softmax(torch.randn((n_tot, l_act, 20), generator=g_rng), dim=-1).half()
                cache = RawTokenCache(
                    B24=B24,
                    B33=B33,
                    coef24_cpu=coef24,
                    res24_sq_cpu=torch.zeros((n_tot, l_max)),
                    coef33_cpu=coef33,
                    res33_sq_cpu=torch.zeros((n_tot, l_max)),
                    dot24_33_cpu=torch.zeros((n_tot, l_max)),
                    step33_sq_cpu=torch.zeros((n_tot, l_max)),
                    lp20_cpu=lp20,
                    aa_cpu=aa_cpu,
                    mask_cpu=mask_cpu,
                    nat_aa_sum24=torch.randn((n_naturals, 20, D_EMB), generator=g_rng) * 0.1,
                    nat_aa_sum33=torch.randn((n_naturals, 20, D_EMB), generator=g_rng) * 0.1,
                    nat_aa_cnt=torch.ones((n_naturals, 20), dtype=torch.float32) * 3.0,
                    nat_tok_sample24=torch.randn((n_naturals, samples_per_nat, D_EMB), generator=g_rng).half(),
                    nat_tok_sample33=torch.randn((n_naturals, samples_per_nat, D_EMB), generator=g_rng).half(),
                    nat_tok_sample_aa=torch.randint(0, 20, (n_naturals, samples_per_nat), generator=g_rng, dtype=torch.int16),
                    crop_view_of=crop_view_of,
                    s_int_list=s_int_list,
                )
                embs = np.random.RandomState(55).randn(n_tot, D_EMB).astype(np.float32)
                return cache, embs

            ckpt_p = tdir / "pertoken_detector_v2_2.pt"
            folds_p = tdir / "pertoken_detector_v2_2_folds.pt"
            oof_p = tdir / "oof.tsv"
            w55_tsv = tdir / "w55_mine.tsv"
            rep_p = tdir / "report.txt"
            args = build_argparser().parse_args(
                [
                    "--natural-fasta", str(nat_fa),
                    "--aux-natural-fasta", str(aux_fa),
                    "--aux-nat-cap-per-stratum", "8",
                    "--no-wave5",
                    "--wave55-dir", str(w55_dir),
                    "--epochs", "2",
                    "--warm-epochs", "1",
                    "--train-batch-size", "32",
                    "--checkpoint-out", str(ckpt_p),
                    "--fold-checkpoints-out", str(folds_p),
                    "--oof-out", str(oof_p),
                    "--wave55-mining-out", str(w55_tsv),
                    "--report-out", str(rep_p),
                    "--device", "cpu",
                ]
            )
            with (
                mock.patch("train_pertoken_detector.load_pertoken_benchmark_sequences", side_effect=fake_load),
                mock.patch("train_pertoken_detector.extract_once_for_benchmark", side_effect=fake_extract),
            ):
                run_training_and_benchmark(args)

            for fn_chk in (
                ckpt_p,
                tdir / "pertoken_detector_v2_2_scr.pt",
                tdir / "pertoken_detector_v2_2_wrm.pt",
                tdir / "pertoken_detector_v2_2_posneg_scr.pt",
                tdir / "pertoken_detector_v2_2_posneg_wrm.pt",
                folds_p,
            ):
                self.assertTrue(fn_chk.is_file(), f"Missing checkpoint {fn_chk}")

            rep_txt = rep_p.read_text(encoding="utf-8")
            self.assertIn("3f. Pos-Only vs. Pos+Neg Hard-Mining A/B Comparison", rep_txt)
            self.assertIn("v22_posneg_scr", rep_txt)
            self.assertIn("v22_posneg_wrm", rep_txt)

            w55_txt = w55_tsv.read_text(encoding="utf-8")
            self.assertIn("AuxNat:Pre2021_InDist\tNatural\tnatural\taux_nat_mine", w55_txt)
            self.assertIn("AuxNat:DarkMatter_Metagenomic\tNatural\tnatural\taux_nat_mine", w55_txt)

            oof_hdr = oof_p.read_text(encoding="utf-8").splitlines()[0].split("\t")
            self.assertIn("logit_v22_posneg_scr", oof_hdr)
            self.assertIn("logit_v22_posneg_wrm", oof_hdr)

    def test_vast_wave55_shell_and_inline_python_syntax(self) -> None:
        import subprocess

        vast_dir = REPO_ROOT / "vast"
        for sh_path in (
            vast_dir / "wave55_config.sh",
            vast_dir / "wave55_run.sh",
            vast_dir / "wave55_remote.sh",
            vast_dir / "wave55_teardown.sh",
            ROUND2_DIR / "run_wave55_all.sh",
            ROUND2_DIR / "run_pilot.sh",
            ROUND2_DIR / "setup_wave4_envs.sh",
        ):
            res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"bash -n failed on {sh_path}: {res.stderr}")

        run_sh = (vast_dir / "wave55_run.sh").read_text(encoding="utf-8")
        py_blocks = re.findall(r"python3 -I -c '([^']*)'", run_sh, re.S)
        self.assertEqual(len(py_blocks), 3)
        for idx_b, blk in enumerate(py_blocks):
            compile(blk, f"wave55_run.sh:block_{idx_b}", "exec")

        mock_offers = json.dumps(
            [
                {
                    "id": 9991,
                    "gpu_name": "RTX 5090",
                    "geolocation": "US",
                    "compute_cap": "12.0",
                    "num_gpus": 4,
                    "gpu_ram": 32768,
                    "dph_total": 1.10,
                    "dlperf": 200.0,
                    "inet_down": 1000.0,
                },
                {
                    "id": 4242,
                    "gpu_name": "RTX 4090",
                    "geolocation": "US",
                    "compute_cap": "8.9",
                    "num_gpus": 4,
                    "gpu_ram": 24576,
                    "dph_total": 1.25,
                    "dlperf": 160.0,
                    "inet_down": 950.0,
                },
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", py_blocks[0]],
            input=mock_offers,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "4242 1.25 4x_RTX_4090_24576MB")


if __name__ == "__main__":
    unittest.main()
