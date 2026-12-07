#!/usr/bin/env python3
"""Unit & end-to-end synthetic-fixture tests for `train_esm2_v44_layer_ablation.py`."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (str(ROUND2_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_esm2_v44_layer_ablation as ab
import train_pertoken_detector as base
from test_esm2_v44_sweep import _write_synthetic_v4_split
from v4_split_loader import build_v4_split, load_v4_dataset


class TinyMultiLayerMockESM(nn.Module):
    """Deterministic lightweight mock ESM-2 supporting arbitrary `repr_layers` & `logits`."""

    def __init__(self, d_emb: int = 64, max_layer: int = 33, seed: int = 123):
        super().__init__()
        self.embed_dim = d_emb
        self.num_layers = max_layer
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(32, d_emb)
        nn.init.normal_(self.emb.weight, std=1.0, generator=g)
        self.layer_projs = nn.ModuleDict()
        for l in range(1, max_layer + 1):
            lin = nn.Linear(d_emb, d_emb, bias=True)
            nn.init.normal_(lin.weight, std=0.15, generator=g)
            nn.init.normal_(lin.bias, std=0.2, generator=g)
            self.layer_projs[str(l)] = lin
        self.lm_head = nn.Linear(d_emb, 32)
        nn.init.normal_(self.lm_head.weight, std=0.2, generator=g)
        nn.init.zeros_(self.lm_head.bias)

    def forward(self, tokens: torch.Tensor, repr_layers: Sequence[int] = (33,), return_contacts: bool = False):
        x = self.emb(tokens)
        # Add mild positional signal so adjacent residues differ realistically
        pos = torch.arange(tokens.size(1), device=tokens.device, dtype=x.dtype).unsqueeze(0).unsqueeze(-1)
        x = x + 0.05 * torch.sin(pos * 0.3)
        reps = {}
        max_req = max(int(l) for l in repr_layers)
        req_set = {int(l) for l in repr_layers}
        for l in range(1, max_req + 1):
            x = x + 0.1 * torch.tanh(self.layer_projs[str(l)](x))
            if l in req_set:
                reps[l] = x.clone()
        logits = self.lm_head(x)
        return {"representations": reps, "logits": logits}


def make_mock_loader(d_emb: int = 64, max_layer: int = 33):
    aa_str = base.CANONICAL_AA_STR
    tok_map = {ch: i + 4 for i, ch in enumerate(aa_str)}
    aa_tok_ids = [tok_map[ch] for ch in aa_str]

    def _bc(batch_list):
        labels = [x[0] for x in batch_list]
        seqs = [x[1] for x in batch_list]
        max_len = max(len(s) for s in seqs) + 2
        toks = torch.full((len(seqs), max_len), 1, dtype=torch.long)  # 1 = pad
        for i, s in enumerate(seqs):
            toks[i, 0] = 0  # bos
            for j, ch in enumerate(s):
                toks[i, j + 1] = tok_map.get(ch, 2)
            toks[i, len(s) + 1] = 2  # eos
        return labels, seqs, toks

    def _loader(device: str, layers: Sequence[int]):
        m = TinyMultiLayerMockESM(d_emb=d_emb, max_layer=max_layer).eval().to(device)
        return m, _bc, aa_tok_ids, d_emb

    return _loader


def test_layout_and_col_indices() -> None:
    layers = [6, 12, 18, 24, 27, 30, 32, 33]
    lay = ab.build_materialized_layout(layers, n_pcs=32)
    # 8*32 + 8 delta + 28 cos + 24 lm_head + 8 norm + 8 off = 332
    assert lay.total_dim == 332, f"Expected 332, got {lay.total_dim}"

    # 1-layer subset: L30
    assert len(lay.col_indices_for([30], "raw_pcs")) == 32
    assert len(lay.col_indices_for([30], "geom")) == 33      # +1 delta, 0 cos
    assert len(lay.col_indices_for([30], "lm_head")) == 55   # +22
    assert len(lay.col_indices_for([30], "logit2")) == 57    # +2
    assert len(lay.col_indices_for([30], "all6")) == 59      # +norm30, off30

    # 2-layer subset: L12 + L33 -> verify zero L24 leakage!
    c_geom = lay.col_indices_for([12, 33], "geom")
    assert len(c_geom) == 64 + 2 + 1  # 67
    assert lay.cos_idx[(12, 33)] in c_geom
    assert lay.cos_idx[(12, 24)] not in c_geom
    assert lay.delta_idx[24] not in c_geom

    # 3-layer subset: L12 + L24 + L33
    assert len(lay.col_indices_for([12, 24, 33], "raw_pcs")) == 96
    assert len(lay.col_indices_for([12, 24, 33], "geom")) == 96 + 3 + 3  # 102
    assert len(lay.col_indices_for([12, 24, 33], "lm_head")) == 124
    assert len(lay.col_indices_for([12, 24, 33], "logit2")) == 126
    assert len(lay.col_indices_for([12, 24, 33], "all6")) == 132

    # lm_head_only
    assert len(lay.col_indices_for([], "lm_head_only")) == 24
    print("[PASS] test_layout_and_col_indices")


def test_multilayer_math_exactness() -> None:
    with tempfile.TemporaryDirectory(prefix="ablation_math_") as td:
        split_dir = _write_synthetic_v4_split(Path(td) / "v4_split", seed=77)
        ds = load_v4_dataset(split_dir, prepare_views=True, seed=42, verify_provenance=True)
        layers = [6, 12, 24, 33]
        loader = make_mock_loader(d_emb=64, max_layer=33)

        # Full-rank basis (k_basis=64 == d_emb) -> must match exact full-d_emb stats!
        cache = ab.extract_esm2_multilayer_cache(
            ds=ds,
            layers=layers,
            devices=["cpu"],
            batch_size=32,
            k_basis=64,
            samples_per_nat=12,
            basis_exclude_folds=(0,),
            seed=42,
            esm_loader_fn=loader,
        )
        sp0 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
        nat_tr = sp0.neg_canon_global[sp0.neg_canon_global < cache.n_naturals].astype(np.int64)
        target = np.arange(min(40, len(ds.view_specs)), dtype=np.int64)
        layout, tok_t, mask_t = ab.materialize_fold_multilayer_tensor(
            cache=cache, nat_train_indices=nat_tr, target_indices=target, n_pcs=8, device="cpu", chunk_size=16
        )
        assert tok_t.shape == (len(target), base.L_MAX_TRIM, layout.total_dim)
        # Padding positions must be strictly 0
        pad_max = float(tok_t[~mask_t].abs().max().item()) if (~mask_t).any() else 0.0
        assert pad_max == 0.0, f"Non-zero padding values: {pad_max}"
        assert torch.isfinite(tok_t).all(), "Found non-finite values in materialized tensor!"

        # Check compressed k_basis=40 (< d_emb=64) also produces finite, well-behaved norms & cosines
        cache_c = ab.extract_esm2_multilayer_cache(
            ds=ds,
            layers=layers,
            devices=["cpu"],
            batch_size=32,
            k_basis=40,
            samples_per_nat=12,
            basis_exclude_folds=(0,),
            seed=42,
            esm_loader_fn=loader,
        )
        _, tok_c, mask_c = ab.materialize_fold_multilayer_tensor(
            cache=cache_c, nat_train_indices=nat_tr, target_indices=target, n_pcs=8, device="cpu", chunk_size=16
        )
        assert torch.equal(mask_t, mask_c)
        assert torch.isfinite(tok_c).all()
        # Cross-layer cosine column should match closely between full-rank and compressed basis!
        cos_col = layout.cos_idx[(12, 33)]
        cos_diff = float((tok_t[:, :, cos_col][mask_t] - tok_c[:, :, cos_col][mask_c]).abs().mean().item())
        assert cos_diff < 1e-2, f"Compressed cos(12,33) drifted too much from full-rank: {cos_diff}"
        # lm_head columns must be bitwise identical
        lp_diff = float((tok_t[:, :, layout.lp20_cols][mask_t] - tok_c[:, :, layout.lp20_cols][mask_c]).abs().max().item())
        assert lp_diff == 0.0, f"lp20 differed: {lp_diff}"
        print(f"[PASS] test_multilayer_math_exactness (cos_mean_diff={cos_diff:.5f}, lp_diff={lp_diff:.1e})")


def test_end_to_end_greedy_and_stats_ablation_plus_resume() -> None:
    with tempfile.TemporaryDirectory(prefix="ablation_e2e_") as td:
        split_dir = _write_synthetic_v4_split(Path(td) / "v4_split", seed=77)
        out_dir = Path(td) / "out"
        loader = make_mock_loader(d_emb=64, max_layer=33)

        ap = ab.build_arg_parser()
        args = ap.parse_args(
            [
                "--v4-split-dir", str(split_dir),
                "--out-dir", str(out_dir),
                "--devices", "cpu",
                "--skip-split-gate",
                "--layers", "6,12,24,33",
                "--n-pcs-per-layer", "8",
                "--k-basis", "40",
                "--samples-per-nat", "10",
                "--extract-batch-size", "32",
                "--max-layers", "3",
                "--greedy-seeds", "2",
                "--confirm-folds", "0,1",
                "--confirm-seeds", "2",
                "--loao-protocols", "loao_PoET-2",
                "--loao-seeds", "1",
                "--head-d-model", "32",
                "--head-epochs", "2",
                "--head-batch-size", "32",
            ]
        )
        ab.run_ablation(args, esm_loader_fn=loader)

        gs = json.loads((out_dir / "greedy_selection.json").read_text(encoding="utf-8"))
        assert len(gs["rounds"]) == 3
        assert len(gs["winners"]["1"]) == 1
        assert len(gs["winners"]["2"]) == 2
        assert len(gs["winners"]["3"]) == 3
        # Verify strict OOB selection at every round
        for rd in gs["rounds"]:
            top_oob = max(c["oob_cb_pauc2"] for c in rd["candidates"])
            assert abs(rd["winner"]["oob_cb_pauc2"] - top_oob) < 1e-12

        assert (out_dir / "ablation_report.txt").is_file()
        assert (out_dir / "ablation_summary.json").is_file()
        assert (out_dir / "oof_predictions_layer_ablation.tsv").is_file()

        summary = json.loads((out_dir / "ablation_summary.json").read_text(encoding="utf-8"))
        assert summary["matched_folds"] == [0, 1]
        assert "lm_head_only" in summary["main_summary"]
        assert "L12+L24+L33__logit2" in summary["main_summary"]
        assert "L12+L24+L33__all6" in summary["main_summary"]
        assert "loao_PoET-2" in summary["loao_summary"]["lm_head_only"]

        # Verify instant zero-extraction resume!
        def _fail_loader(*_a, **_kw):
            raise AssertionError("Resume should NOT re-run ESM-2 extraction!")

        ab.run_ablation(args, esm_loader_fn=_fail_loader)
        print(
            f"[PASS] test_end_to_end_greedy_and_stats_ablation_plus_resume "
            f"(winners={gs['winners']}, main_cfgs={len(summary['main_summary'])}, loao_cfgs={len(summary['loao_summary'])})"
        )


if __name__ == "__main__":
    test_layout_and_col_indices()
    test_multilayer_math_exactness()
    test_end_to_end_greedy_and_stats_ablation_plus_resume()
    print("\nALL ESM-2 v4.4 LAYER ABLATION TESTS PASSED (3/3).")
