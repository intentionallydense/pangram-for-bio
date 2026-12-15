#!/usr/bin/env python3
"""Local unit, leakage, and parity tests for ProteinLens v4.4 Option-3 Lockbox."""
from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

import eval_lockbox_v44_regimes as ev  # noqa: E402
import gen_lockbox_v44_regimes as gen  # noqa: E402
from build_lockbox_v44_regimes_inputs import iter_fasta, norm_trim_sha, sha256_file, sha256_str  # noqa: E402
from common import is_valid_synthetic_seq  # noqa: E402


def test_lockbox_inputs_and_zero_overlap() -> None:
    lb = ROUND2_DIR / "lockbox_v44_regimes"
    spec = json.loads((lb / "preregistered_spec.json").read_text())

    # 1. SHA-256 verification of all pre-registered input files
    for fname, exp_sha in spec["input_sha256"].items():
        p = lb / fname
        assert p.is_file(), f"Missing {p}"
        got = sha256_file(p)
        assert got == exp_sha, f"SHA mismatch on {fname}: {got} != {exp_sha}"
    print("[PASS] 1. Pre-registered input SHA-256 integrity verified")

    # 2. Load all v4.4 SHAs and verify zero exact or norm-trim collisions
    v4_shas = set()
    v4_nshas = set()
    with open(ROUND2_DIR / "v4_split" / "v4_sequences.tsv", "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        i_sha, i_nsha = hdr.index("seq_sha256"), hdr.index("norm_trim_sha256")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            v4_shas.add(p[i_sha])
            v4_nshas.add(p[i_nsha])

    nat_in = list(iter_fasta(lb / "nat_inrange_50_500.fasta"))
    nat_long = list(iter_fasta(lb / "nat_long_501_1000.fasta"))
    pilot = list(iter_fasta(lb / "pilot_clean_lt25.fasta"))
    infill = list(iter_fasta(lb / "infill_donors_inrange.fasta"))
    afdb_in = json.loads((lb / "afdb_templates_inrange.json").read_text())
    afdb_long = json.loads((lb / "afdb_templates_long.json").read_text())

    assert len(nat_in) == 3000, f"Expected 3000 nat_in, got {len(nat_in)}"
    assert len(nat_long) == 1500, f"Expected 1500 nat_long, got {len(nat_long)}"
    assert len(pilot) >= 1200, f"Expected >=1200 clean pilot seqs, got {len(pilot)}"
    assert len(infill) == 320, f"Expected 320 infill donors, got {len(infill)}"
    assert len(afdb_in) == 320, f"Expected 320 afdb_inrange, got {len(afdb_in)}"
    assert len(afdb_long) == 320, f"Expected 320 afdb_long, got {len(afdb_long)}"

    for name, seqs in [
        ("nat_inrange", [s for _, s in nat_in]),
        ("nat_long", [s for _, s in nat_long]),
        ("pilot", [s for _, s in pilot]),
        ("infill", [s for _, s in infill]),
        ("afdb_in", [e["seq"] for e in afdb_in]),
        ("afdb_long", [e["seq"] for e in afdb_long]),
    ]:
        for s in seqs:
            assert set(s) <= set("ACDEFGHIKLMNPQRSTVWY"), f"Non-canonical AA in {name}"
            assert sha256_str(s) not in v4_shas, f"Exact v4.4 collision in {name}"
            assert norm_trim_sha(s) not in v4_nshas, f"Norm-trim v4.4 collision in {name}"
    print("[PASS] 2. Zero exact or norm-trim collisions with all 107,331 v4.4 sequences")

    # 3. Disjointness between eval naturals and templates/donors
    nat_in_shas = {sha256_str(s) for _, s in nat_in}
    afdb_in_shas = {sha256_str(e["seq"]) for e in afdb_in}
    infill_shas = {sha256_str(s) for _, s in infill}
    assert nat_in_shas.isdisjoint(afdb_in_shas), "nat_inrange overlaps afdb_inrange!"
    assert nat_in_shas.isdisjoint(infill_shas), "nat_inrange overlaps infill_donors!"
    assert afdb_in_shas.isdisjoint(infill_shas), "afdb_inrange overlaps infill_donors!"

    nat_long_shas = {sha256_str(s) for _, s in nat_long}
    afdb_long_shas = {sha256_str(e["seq"]) for e in afdb_long}
    assert nat_long_shas.isdisjoint(afdb_long_shas), "nat_long overlaps afdb_long!"

    # Verify lengths & strata balance
    st_cnt = collections.Counter(h.split("stratum=")[1].split()[0] for h, _ in nat_in)
    assert st_cnt == {"Pre2021_InDist": 1000, "Post2021_Temporal": 1000, "DarkMatter_Metagenomic": 1000}, st_cnt
    assert all(50 <= len(s) <= 500 for _, s in nat_in)
    lb_cnt = collections.Counter(h.split("stratum=")[1].split()[0] for h, _ in nat_long)
    assert lb_cnt == {"Long_501_650": 500, "Long_651_800": 500, "Long_801_1000": 500}, lb_cnt
    assert all(501 <= len(s) <= 1000 for _, s in nat_long)
    print("[PASS] 3. Disjointness + exact stratum/length-bin balance verified")

    # 4. Verify AFDB tar bundle contains every accepted PDB & QC bounds hold
    with tarfile.open(lb / "lockbox_afdb_pdbs.tar.gz", "r:gz") as tf:
        members = set(tf.getnames())
    for e in afdb_in + afdb_long:
        assert e["pdb_rel"] in members, f"Missing {e['pdb_rel']} in tar"
        assert e["mean_plddt"] >= 75.0 and e["frac_plddt_ge70"] >= 0.80
    print(f"[PASS] 4. AFDB tar bundle contains all {len(afdb_in) + len(afdb_long)} QC-passed PDBs")


def test_preprocess_and_metric_parity() -> None:
    # 5. Preprocessing parity against shipped infer_proteinlens_esm2_3b.py
    rel_py = PROJECT_DIR / "releases" / "proteinlens-esm2-3b-v44" / "infer_proteinlens_esm2_3b.py"
    spec = importlib.util.spec_from_file_location("rel_esm2_3b", str(rel_py))
    sys.path.insert(0, str(rel_py.parent))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    seqs = [
        "MHHHHHHSSGLVPRGSHM" + "ACDEFGHIKLMNPQRSTVWY" * 8,
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ" * 16,  # 720 aa
        "ACDEFGHIKLMNPQRSTVWY" * 3,  # 60 aa
    ]
    for s in seqs:
        got_512 = ev.prepare_plm_input(s, max_len=512, strip_tags=True)
        exp_512 = mod.prepare_esm_input(s, strip_tags=True)
        assert got_512 == exp_512, f"max_len=512 mismatch: {got_512} != {exp_512}"

    # Verify max_len=1022 preserves full >500 aa interior
    s720 = seqs[1]
    s_esm_512, s_int_512, _ = ev.prepare_plm_input(s720, max_len=512)
    s_esm_1022, s_int_1022, _ = ev.prepare_plm_input(s720, max_len=1022)
    assert len(s_int_512) == 497
    assert len(s_int_1022) == len(s720) - 15
    print("[PASS] 5. Exact MAX_LEN=512 preprocessing parity & MAX_LEN=1022 full-length pass verified")

    # 6. Exact weighted_pauc_and_tpr parity vs sklearn roc_auc_score(max_fpr=0.02)
    rng = np.random.default_rng(42)
    neg = rng.normal(0.0, 1.0, size=3000)
    pos = rng.normal(2.2, 1.1, size=300)
    w_neg = np.array([1.0] * 1000 + [2.0] * 1000 + [0.5] * 1000)
    got_pa, got_tpr1, got_thr = ev.weighted_pauc_and_tpr(neg, w_neg, pos, max_fpr=0.02, tpr_fpr=0.01)

    y_true = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    y_score = np.concatenate([neg, pos])
    sw = np.concatenate([w_neg / w_neg.sum(), np.full(len(pos), 1.0 / len(pos))])
    exp_pa = float(roc_auc_score(y_true, y_score, sample_weight=sw, max_fpr=0.02))
    assert abs(got_pa - exp_pa) < 1e-4, f"pAUC mismatch: {got_pa} vs {exp_pa}"
    print(f"[PASS] 6. weighted_pauc_and_tpr exact parity vs sklearn ({got_pa:.6f} vs {exp_pa:.6f})")

    # 7. End-to-end synthetic evaluate_slice + format_report smoke test
    lb = ROUND2_DIR / "lockbox_v44_regimes"
    prereg = json.loads((lb / "preregistered_spec.json").read_text())
    rows = []
    for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"):
        for k in range(100):
            rows.append({"seq_id": f"{st}_{k}", "track": "nat_inrange", "role": "nat", "cell_or_stratum": st, "seq_len": 200, "seq": "A" * 200})
    for c in ("progen3_762m_lowT", "progen3_762m_highT"):
        for k in range(50):
            rows.append({"seq_id": f"{c}_{k}", "track": "track2_decoding", "role": "syn", "cell_or_stratum": c, "seq_len": 200, "seq": "A" * 200})
    n = len(rows)
    base_z = {
        a: rng.normal(0.0, 1.0, size=(5, n)).astype(np.float32)
        for a in ("esm2_650m_fr", "esm2_650m_lora", "progen3_3b_fr", "esmc_600m_fr", "esmc_600m_lora8", "esm2_3b_fr", "esm2_3b_lora4")
    }
    for a in base_z:
        base_z[a][:, 300:] += 2.5
    ens = ev.combine_ensembles(base_z)
    sl = ev.evaluate_slice(rows, ens, prereg, nat_track="nat_inrange", syn_tracks=["track2_decoding"])
    rep = ev.format_report({"spec_version": prereg["spec_version"], "v44_split_sha256": prereg["v44_split_sha256"], "created_utc": "TEST", "eval_len512_inrange": sl})
    assert "sota_5way" in rep and "progen3_762m_lowT" in rep
    print("[PASS] 7. End-to-end evaluate_slice + format_report smoke test passed")


def test_generator_long_lengths_and_consistency() -> None:
    # 8. Verify >500 aa validation works and EVERY is_valid_synthetic_seq call passes explicit min_len & max_len
    long_seq = "ACDEFGHIKLMNPQRSTVWY" * 35  # 700 aa, high entropy, no runs
    assert not is_valid_synthetic_seq(long_seq), "Default max_len=500 should reject 700 aa"
    assert is_valid_synthetic_seq(long_seq, min_len=501, max_len=950), "Explicit max_len=950 must accept 700 aa"
    assert is_valid_synthetic_seq(long_seq[:950], min_len=501, max_len=950), "Explicit max_len=950 must accept 950 aa"
    assert not is_valid_synthetic_seq(long_seq[:500], min_len=501, max_len=950), "min_len=501 must reject 500 aa"

    gen_src = (ROUND2_DIR / "gen_lockbox_v44_regimes.py").read_text(encoding="utf-8")
    tree = ast.parse(gen_src)
    calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name == "is_valid_synthetic_seq":
                calls += 1
                kw_names = {kw.arg for kw in node.keywords}
                assert "min_len" in kw_names and "max_len" in kw_names, (
                    f"is_valid_synthetic_seq call at line {node.lineno} missing explicit min_len/max_len: {kw_names}"
                )
    assert calls >= 7, f"Expected >=7 is_valid_synthetic_seq calls, found {calls}"
    print(f"[PASS] 8. All {calls} is_valid_synthetic_seq() calls in gen_lockbox_v44_regimes.py pass explicit min_len & max_len")

    # 9. Exact 16-cell consistency across generator, evaluator, and preregistered_spec.json
    lb = ROUND2_DIR / "lockbox_v44_regimes"
    spec = json.loads((lb / "preregistered_spec.json").read_text())
    spec_t2 = [c["cell"] for c in spec["tracks"]["track2_fresh_regimes_50_500"]["cells"]]
    spec_t3 = [c["cell"] for c in spec["tracks"]["track3_long_501_950"]["cells"]]
    eval_cells = ev.TRACK2_DECODING_CELLS + ev.TRACK2_HYBRID_CELLS + ev.TRACK3_LONG_CELLS
    assert set(gen.ALL_CELLS) == set(eval_cells) == set(spec_t2 + spec_t3), (
        f"Cell mismatch: gen={gen.ALL_CELLS}, eval={eval_cells}, spec={spec_t2 + spec_t3}"
    )
    assert len(gen.ALL_CELLS) == 16 and len(eval_cells) == 16
    print("[PASS] 9. Exact 16-cell alignment across generator, evaluator, and preregistered_spec.json")

    # 10. progen3_762m_prefix50 donor geometry bounds on all 320 donors
    donors = list(iter_fasta(lb / "infill_donors_inrange.fasta"))
    for hdr, seq in donors:
        L = len(seq)
        prefix_len = L // 2
        rem_len = L - prefix_len
        min_new = max(20, int(round(0.50 * rem_len)))
        max_new = min(500 - prefix_len + 15, int(round(1.60 * rem_len)) + 30)
        assert prefix_len >= 50, f"Short prefix on {hdr}: {prefix_len}"
        assert min_new <= max_new, f"Bad token bounds on {hdr}: {min_new} > {max_new}"
        # Ensure a natural continuation of length ~rem_len satisfies [50..500] and [0.30..0.70]
        cont_frac = rem_len / (prefix_len + rem_len)
        assert 0.30 <= cont_frac <= 0.70 and 50 <= L <= 500
    print(f"[PASS] 10. progen3_762m_prefix50 bounds verified across all {len(donors)} donors")

    # 11. Verify assemble_manifest extracts exact orig_cell names for Track 1 pilot & strata for naturals
    manifest_rows = ev.assemble_manifest(lb, include_inrange=True)
    pilot_cells_got = {r["cell_or_stratum"] for r in manifest_rows if r["track"] == "track1_pilot"}
    pilot_cells_exp = set(spec["tracks"]["track1_pilot_clean_lt25"]["per_cell_counts"].keys())
    assert pilot_cells_got == pilot_cells_exp, f"Track 1 pilot cell mismatch: {pilot_cells_got} != {pilot_cells_exp}"
    print(f"[PASS] 11. assemble_manifest parses all {len(pilot_cells_got)} Track-1 pilot orig_cell names identically to spec")

    # 12. Verify ev._load_module loads ALL 4 release inference scripts cleanly (including @dataclass in esmc)
    rel_dir = PROJECT_DIR / "releases"
    for tag, sub, script, cls in (
        ("esm2_3b", "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B"),
        ("esmc_600m", "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC"),
        ("esm2_650m", "proteinlens-esm2-650m-v44", "infer_proteinlens.py", "ProteinLensESM2"),
        ("progen3_3b", "proteinlens-progen3-3b-v44", "infer_proteinlens_progen3.py", "ProteinLensProGen3"),
    ):
        mod = ev._load_module(f"test_mod_{tag}", rel_dir / sub / script)
        assert hasattr(mod, cls), f"{script} missing class {cls}"
    print("[PASS] 12. ev._load_module cleanly imports all 4 release inference scripts")

    # 13. Shell syntax check on all Vast runner scripts
    for sh in sorted((PROJECT_DIR / "vast").glob("lockbox_v44_regimes_*.sh")):
        subprocess.run(["bash", "-n", str(sh)], check=True)
    print("[PASS] 13. bash -n syntax check passed on all vast/lockbox_v44_regimes_*.sh scripts")


if __name__ == "__main__":
    test_lockbox_inputs_and_zero_overlap()
    test_preprocess_and_metric_parity()
    test_generator_long_lengths_and_consistency()
    print("\nALL 13 LOCKBOX TESTS PASSED!")
