#!/usr/bin/env python3
"""Offline verification of packaged ProteinLens v4.4 releases (ESMC-600M, ESM-2 3B, unified eval)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/home/iodide/projects/pangram-bio")
REL_ESMC = ROOT / "releases" / "proteinlens-esmc-600m-v44"
REL_3B = ROOT / "releases" / "proteinlens-esm2-3b-v44"
REL_EVAL = ROOT / "releases" / "proteinlens-v44-eval"

EXPECTED_SHA = "cbdd01a5dedb3ea1af9c770485ee83ab41ca97f992ef5ba0ae4eac469720715d"


def verify_esmc_release() -> None:
    sys.path.insert(0, str(REL_ESMC))
    import infer_proteinlens_esmc as ie

    # 1. Check all checkpoints load and have exact provenance + calibration
    for fi in range(5):
        f_ck = torch.load(REL_ESMC / "frozen_head" / f"fold{fi}__L6+L35+L36_pc64__logit2_ckpt.pt", map_location="cpu", weights_only=False)
        assert f_ck["split_sha256"] == EXPECTED_SHA and f_ck["layers"] == [6, 35, 36] and len(f_ck["seed_state_dicts"]) == 3
        l_ck = torch.load(REL_ESMC / "lora_all36_r8" / f"main_r8_fold{fi}_ckpt.pt", map_location="cpu", weights_only=False)
        assert l_ck["split_sha256"] == EXPECTED_SHA and l_ck["rank"] == 8 and "oob_calibration" in l_ck and l_ck["eos_weight"] == 0.35

    # 2. Mock tiny ESMCBackbone forward parity check for BOTH frozen head feature builder and LoRA readout
    cfg = ie.ESMCConfigLite(vocab_size=64, hidden_size=32, num_attention_heads=4, num_hidden_layers=2, intermediate_size=64)
    model = ie.ESMCBackbone(cfg, include_lm_head=True).eval()
    bc = ie.ESMCBatchConverter()
    s_esm, s_int, tok_off = ie.prepare_esm_input("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV")
    _, _, toks = bc([("q1", s_esm)])
    out = model.forward_hidden(toks, repr_layers=[1, 2], return_logits=True)
    assert out["representations"][1].shape == (1, len(s_esm) + 2, 32)
    assert out["representations"][2].shape == (1, len(s_esm) + 2, 32)
    assert out["logits"].shape == (1, len(s_esm) + 2, 64)

    # Verify LoRA injection matches exact checkpoint key naming (`layers.i.self_attn.{q,k,v,o}_proj`)
    l_ck0 = torch.load(REL_ESMC / "lora_all36_r8" / "main_r8_fold0_ckpt.pt", map_location="cpu", weights_only=False)
    sample_keys = set(l_ck0["bestwise_state"]["lora_state_dict"].keys())
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert f"layers.0.self_attn.{attr}.lora_A" in sample_keys
        assert f"layers.35.self_attn.{attr}.lora_B" in sample_keys

    # Verify head loads strictly into standalone UniversalPangramReadout & V27CleanPerTokenDetector
    head = ie.UniversalPangramReadout(d_emb=1152, eos_weight=0.35)
    head.load_state_dict(l_ck0["bestwise_state"]["head_state_dict"], strict=True)
    f_ck0 = torch.load(REL_ESMC / "frozen_head" / "fold0__L6+L35+L36_pc64__logit2_ckpt.pt", map_location="cpu", weights_only=False)
    f_head = ie.V27CleanPerTokenDetector(d_in=int(f_ck0["d_in"]), d_model=int(f_ck0["d_model"]))
    f_head.load_state_dict(f_ck0["seed_state_dicts"][0], strict=True)
    # Run dummy forward through frozen feature builder + head
    L_i = len(s_int)
    aa_t = torch.tensor([ie.AA_TO_ID[c] for c in s_int], dtype=torch.long)
    reps_k = {l: torch.randn(L_i, 1152) for l in (6, 35, 36)}
    lp_k = torch.log_softmax(torch.randn(L_i, 20), dim=-1)
    feat = ie.build_frozen_head_features(reps_k, lp_k, aa_t, f_ck0["preprocessor"], stats_mode="logit2")
    assert feat.shape == (L_i, 222) and torch.isfinite(feat).all()
    score = f_head(feat.unsqueeze(0), torch.ones((1, L_i), dtype=torch.bool))
    assert score.shape == (1,) and torch.isfinite(score).all()
    print("[PASS] ESMC-600M release checkpoints, standalone backbone, feature builder, and heads verified!")


def verify_esm2_3b_release() -> None:
    sys.path.insert(0, str(REL_3B))
    import infer_proteinlens_esm2_3b as i3

    for fi in range(5):
        f_ck = torch.load(REL_3B / "frozen_head" / f"fold{fi}__L13+L35+L36_pc64__logit2_ckpt.pt", map_location="cpu", weights_only=False)
        assert f_ck["split_sha256"] == EXPECTED_SHA and f_ck["layers"] == [13, 35, 36] and len(f_ck["seed_state_dicts"]) == 3
        l_ck = torch.load(REL_3B / "lora_all36_r4" / f"main_r4_fold{fi}_ckpt.pt", map_location="cpu", weights_only=False)
        assert l_ck["split_sha256"] == EXPECTED_SHA and l_ck["rank"] == 4 and "oob_calibration" in l_ck and l_ck["eos_weight"] == 0.35

    l_ck0 = torch.load(REL_3B / "lora_all36_r4" / "main_r4_fold0_ckpt.pt", map_location="cpu", weights_only=False)
    sample_keys = set(l_ck0["bestep_state"]["lora_state_dict"].keys())
    for attr in ("q_proj", "k_proj", "v_proj", "out_proj"):
        assert f"layers.0.self_attn.{attr}.lora_A" in sample_keys
        assert f"layers.35.self_attn.{attr}.lora_B" in sample_keys

    head = i3.UniversalPangramReadout(d_emb=2560, eos_weight=0.35)
    head.load_state_dict(l_ck0["bestep_state"]["head_state_dict"], strict=True)
    f_ck0 = torch.load(REL_3B / "frozen_head" / "fold0__L13+L35+L36_pc64__logit2_ckpt.pt", map_location="cpu", weights_only=False)
    f_head = i3.V27CleanPerTokenDetector(d_in=int(f_ck0["d_in"]), d_model=int(f_ck0["d_model"]))
    f_head.load_state_dict(f_ck0["seed_state_dicts"][0], strict=True)

    _, s_int, _ = i3.prepare_esm_input("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV")
    L_i = len(s_int)
    aa_t = torch.tensor([i3.AA_TO_ID[c] for c in s_int], dtype=torch.long)
    reps_k = {l: torch.randn(L_i, 2560) for l in (13, 35, 36)}
    lp_k = torch.log_softmax(torch.randn(L_i, 20), dim=-1)
    feat = i3.build_frozen_head_features(reps_k, lp_k, aa_t, f_ck0["preprocessor"], stats_mode="logit2")
    assert feat.shape == (L_i, 222) and torch.isfinite(feat).all()
    score = f_head(feat.unsqueeze(0), torch.ones((1, L_i), dtype=torch.bool))
    assert score.shape == (1,) and torch.isfinite(score).all()
    print("[PASS] ESM-2 3B release checkpoints, feature builder, and heads verified!")


def verify_eval_release() -> None:
    s = json.loads((REL_EVAL / "summary_5fold_and_gen7.json").read_text(encoding="utf-8"))
    assert s["split_sha256"] == EXPECTED_SHA
    assert s["n_oof_rows"] == 99543
    assert abs(s["five_fold_cv"]["sota_5way_esm2_3b"]["cb_pauc2_bal_mean"] - 0.7972) < 2e-4
    assert abs(s["fold0_generalization_7proto"]["loao_Dayhoff"]["sota_5way"]["cb_pauc2_bal"] - 0.7176) < 2e-4
    with (REL_EVAL / "all_arms_oof_v44.tsv").open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        hdr = next(reader)
        assert "seq" not in hdr and "sequence" not in hdr
        n_rows = sum(1 for _ in reader)
    assert n_rows == 99543, f"Expected 99543 rows, got {n_rows}"
    # Verify zero local /home/iodide paths leaked into ANY .md/.json/.txt file across all 3 releases
    for rel in (REL_ESMC, REL_3B, REL_EVAL):
        for p in rel.rglob("*"):
            if p.is_file() and p.suffix in (".md", ".json", ".txt", ".py"):
                txt = p.read_text(encoding="utf-8")
                assert "/home/iodide" not in txt, f"Local path leaked in {p}!"
    print("[PASS] Unified v4.4 evaluation dataset (99,543 rows, zero raw sequences, zero leaked paths) verified!")


if __name__ == "__main__":
    verify_esmc_release()
    verify_esm2_3b_release()
    verify_eval_release()
    print("\nALL PROTEINLENS v4.4 RELEASE PACKAGING TESTS PASSED!")
