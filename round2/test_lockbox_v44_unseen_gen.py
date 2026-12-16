#!/usr/bin/env python3
"""Local unit, leakage, and parity tests for ProteinLens v4.4 Option-1 Unseen-Generator Lockbox."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

import eval_lockbox_v44_regimes as ev_reg  # noqa: E402
import eval_lockbox_v44_unseen_gen as ev_u  # noqa: E402
import gen_lockbox_v44_unseen_gen as gen_u  # noqa: E402
from build_lockbox_v44_unseen_inputs import norm_trim_sha, sha256_file, sha256_str  # noqa: E402
from common import CANONICAL_AA, parse_fasta  # noqa: E402


def test_unseen_inputs_and_zero_overlap() -> None:
    udir = ROUND2_DIR / "lockbox_v44_unseen_gen"
    rdir = ROUND2_DIR / "lockbox_v44_regimes"
    spec = json.loads((udir / "preregistered_spec.json").read_text())

    # 1. SHA-256 verification of all pre-registered input files
    for key, exp_sha in spec["input_sha256"].items():
        if key.startswith("regimes_ref/"):
            p = rdir / key.split("/", 1)[1]
        else:
            p = udir / key
        assert p.is_file(), f"Missing {p}"
        got = sha256_file(p)
        assert got == exp_sha, f"SHA mismatch on {key}: {got} != {exp_sha}"
    print("[PASS] 1. Pre-registered Option-1 input SHA-256 integrity verified")

    # 2. Verify nat_inrange_sota_5fold.npz exact parity with Option-3 lockbox_scores_len512.tsv
    nat_d = dict(np.load(udir / "nat_inrange_sota_5fold.npz", allow_pickle=False))
    assert len(nat_d["seq_ids"]) == 3000
    sota_z = (
        0.20 * nat_d["esm2_3b_fr_z"]
        + 0.25 * nat_d["esm2_3b_lora4_z"]
        + 0.15 * nat_d["progen3_3b_fr_z"]
        + 0.20 * nat_d["esmc_600m_fr_z"]
        + 0.20 * nat_d["esmc_600m_lora8_z"]
    ).mean(axis=0)
    # Check against Option-3 summary calibration FPR (0.97% at +2.116277)
    thr = float(spec["frozen_v44_oof_thresholds"]["sota_5way_z"]["v44_oof_bal_q99"])
    strata = [str(s) for s in nat_d["strata"].tolist()]
    fpr_by_st = {u: float((sota_z[np.array([s == u for s in strata])] >= thr).mean()) for u in sorted(set(strata))}
    bal_fpr = float(np.mean(list(fpr_by_st.values())))
    assert abs(bal_fpr - 0.00966667) < 1e-4, f"Unexpected nat_inrange FPR: {bal_fpr}"
    print(f"[PASS] 2. Precomputed 3,000 nat_inrange SOTA scores verified (bal FPR={bal_fpr*100:.2f}%, strata={fpr_by_st})")

    # 3. Verify all 320 ProFam families have zero exact/norm-trim overlap with v4.4 & nat_inrange
    v4_shas, v4_nshas = set(), set()
    with open(ROUND2_DIR / "v4_split/v4_sequences.tsv", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        i_sha, i_nsha = hdr.index("seq_sha256"), hdr.index("norm_trim_sha256")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            v4_shas.add(p[i_sha])
            v4_nshas.add(p[i_nsha])
    nat_shas = {sha256_str(s) for _, s in parse_fasta(rdir / "nat_inrange_50_500.fasta")}

    fams = json.loads((udir / "profam_families_lt25.json").read_text())
    assert len(fams) == 320, f"Expected 320 ProFam families, got {len(fams)}"
    for fam in fams:
        seqs = fam["sequences"]
        assert 3 <= len(seqs) <= 5
        for s in seqs:
            assert 60 <= len(s) <= 460 and set(s) <= CANONICAL_AA
            sh = sha256_str(s)
            assert sh not in v4_shas and norm_trim_sha(s) not in v4_nshas, f"v4.4 leak in {fam['family_id']}"
            assert sh not in nat_shas, f"nat_inrange leak in {fam['family_id']}"
    print("[PASS] 3. All 320 ProFam-1 families verified zero overlap with v4.4 & nat_inrange")

    # 4. Exact 8-cell consistency across generator and preregistered_spec.json
    spec_cells = [c["cell"] for c in spec["unseen_generators"]]
    assert set(gen_u.ALL_CELLS) == set(spec_cells) and len(spec_cells) == 8
    print("[PASS] 4. Exact 8-cell alignment across generator and preregistered_spec.json")

    # 5. AST check: every is_valid_synthetic_seq call in gen_lockbox_v44_unseen_gen.py passes explicit min_len & max_len
    tree = ast.parse((ROUND2_DIR / "gen_lockbox_v44_unseen_gen.py").read_text(encoding="utf-8"))
    calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name == "is_valid_synthetic_seq":
                calls += 1
                kws = {kw.arg for kw in node.keywords}
                assert "min_len" in kws and "max_len" in kws, f"Line {node.lineno} missing min_len/max_len"
    assert calls >= 7, f"Expected >=7 calls, found {calls}"
    print(f"[PASS] 5. All {calls} is_valid_synthetic_seq() calls pass explicit min_len & max_len")

    # 6. End-to-end synthetic dual-view eval_view + format_report smoke test
    rng = np.random.default_rng(42)
    nat_z = ev_u.combine_sota({
        "esm2_3b_fr": nat_d["esm2_3b_fr_z"],
        "esm2_3b_lora4": nat_d["esm2_3b_lora4_z"],
        "esmc_600m_fr": nat_d["esmc_600m_fr_z"],
        "esmc_600m_lora8": nat_d["esmc_600m_lora8_z"],
        "progen3_3b_fr": nat_d["progen3_3b_fr_z"],
    })
    syn_rows = []
    for c in spec_cells[:3]:
        for k in range(40):
            syn_rows.append({"seq_id": f"{c}_{k}", "cell": c, "paradigm": "test", "seq_len": 200, "seq": "A" * 200, "v44_lt25": k < 30, "v44_hit": "none" if k < 30 else "both"})
    syn_z = ev_u.combine_sota({
        a: rng.normal(2.8, 0.8, size=(5, len(syn_rows))).astype(np.float32)
        for a in ("esm2_3b_fr", "esm2_3b_lora4", "esmc_600m_fr", "esmc_600m_lora8", "progen3_3b_fr")
    })
    summary = {
        "spec_version": spec["spec_version"],
        "v44_split_sha256": spec["v44_split_sha256"],
        "created_utc": "TEST",
        "view_raw_nonviral": ev_u.eval_view(strata, nat_z, syn_rows, syn_z, spec, only_lt25=False),
        "view_clean_lt25": ev_u.eval_view(strata, nat_z, syn_rows, syn_z, spec, only_lt25=True),
        "view_raw_sprot_only": ev_u.eval_view(strata, nat_z, syn_rows, syn_z, spec, only_lt25=False, drop_dark_matter=True),
    }
    rep = ev_u.format_report(summary)
    assert "SURVIVORSHIP BIAS CHECK" in rep and "sota_5way" in rep
    print("[PASS] 6. End-to-end dual-view eval_view + format_report smoke test passed")

    # 7. Shell syntax check on all vast/lockbox_v44_unseen_*.sh scripts
    for sh in sorted((PROJECT_DIR / "vast").glob("lockbox_v44_unseen_*.sh")):
        subprocess.run(["bash", "-n", str(sh)], check=True)
    print("[PASS] 7. bash -n syntax check passed on all vast/lockbox_v44_unseen_*.sh scripts")

    # 8. Verify v4_sequences.tsv role/label parsing produces substantial both nat and syn counts
    v4_role, v4_recs = gen_u.load_v4_role_map(ROUND2_DIR / "v4_split/v4_sequences.tsv")
    n_nat = sum(1 for v in v4_role.values() if v == "nat")
    n_syn = sum(1 for v in v4_role.values() if v == "syn")
    assert n_nat > 40000 and n_syn > 40000 and len(v4_recs) == len(v4_role), f"Unexpected v4 role counts: nat={n_nat}, syn={n_syn}"
    print(f"[PASS] 8. v4_sequences.tsv label parsing verified (nat={n_nat:,}, syn={n_syn:,})")


if __name__ == "__main__":
    test_unseen_inputs_and_zero_overlap()
    print("\nALL 8 OPTION-1 UNSEEN-GENERATOR LOCKBOX TESTS PASSED!")
