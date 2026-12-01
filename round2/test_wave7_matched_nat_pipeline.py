#!/usr/bin/env python3
"""Unit & integration tests for the 9-cell Wave-7 Matched-Natural (0:1 unpaired AuxNatV26) pipeline."""
from __future__ import annotations

import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

import build_wave7_matched_nat_inputs as b7  # noqa: E402
import gen_matched_nat_w7 as g7  # noqa: E402


def _make_fake_pdb(
    seq: str,
    start_res: int = 1,
    plddts=None,
    chain: str = "A",
    include_o: bool = True,
    break_after: int = -1,
) -> str:
    one_to_three = {v: k for k, v in b7.THREE_TO_ONE.items()}
    atoms = (("N", 0.0), ("CA", 1.2), ("C", 2.4), ("O", 2.8)) if include_o else (("N", 0.0), ("CA", 1.2), ("C", 2.4))
    lines = []
    serial = 1
    x_shift = 0.0
    for i, aa in enumerate(seq):
        if break_after >= 0 and i == break_after + 1:
            x_shift += 12.0  # simulate missing loop / chain break (>4.5 A)
        rn = start_res + i
        res3 = one_to_three[aa]
        bf = 85.0 if plddts is None else float(plddts[i])
        for aname, dx in atoms:
            x = float(i) * 3.8 + dx + x_shift
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {res3} {chain}{rn:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{bf:6.2f}           C  "
            )
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_domain_pdb_slicing_and_qc() -> None:
    rng = random.Random(7)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    full_seq = "".join(rng.choice(aa) for _ in range(180))
    dom_seq = full_seq[30:120]
    pdb_txt = _make_fake_pdb(full_seq, start_res=1)

    clean_pdb, meta = b7.slice_and_validate_pdb_text(
        pdb_txt, expected_seq=dom_seq, span_start=31, span_end=120, min_mean_plddt=70.0
    )
    assert meta["valid"] is True, f"Expected valid domain slice, got {meta}"
    assert clean_pdb is not None

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dom.pdb"
        p.write_text(clean_pdb, encoding="utf-8")
        parsed = g7._parse_pdb_backbone(p, expected_seq=dom_seq)
        assert parsed is not None
        atomx, plddt, seq_out = parsed
        assert seq_out == dom_seq
        assert atomx.shape == (90, 3, 3)
        assert plddt.shape == (90,)
        assert abs(float(plddt.mean()) - 85.0) < 0.01

    # Missing backbone O atom must fail
    no_o_pdb = _make_fake_pdb(full_seq, start_res=1, include_o=False)
    clean_no_o, meta_no_o = b7.slice_and_validate_pdb_text(
        no_o_pdb, expected_seq=dom_seq, span_start=31, span_end=120, min_mean_plddt=70.0
    )
    assert clean_no_o is None and meta_no_o["reason"] == "missing_backbone_atom"

    bad_pdb = _make_fake_pdb(full_seq, start_res=1, plddts=[55.0] * len(full_seq))
    clean_bad, meta_bad = b7.slice_and_validate_pdb_text(
        bad_pdb, expected_seq=dom_seq, span_start=31, span_end=120, min_mean_plddt=70.0
    )
    assert clean_bad is None and meta_bad["reason"] == "low_plddt"

    # Low-to-mid global pLDDT (<80) with disordered terminus must still be rejected
    dis_pl_mid = [77.0] * len(full_seq)
    for idx in range(30, 40):
        dis_pl_mid[idx] = 40.0
    dis_pdb_mid = _make_fake_pdb(full_seq, start_res=1, plddts=dis_pl_mid)
    clean_dis, meta_dis = b7.slice_and_validate_pdb_text(
        dis_pdb_mid, expected_seq=dom_seq, span_start=31, span_end=120,
        min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=80.0,
    )
    assert clean_dis is None and meta_dis["reason"] == "terminal_disorder", f"Got {meta_dis}"

    # High global pLDDT (>=80) with N-terminal signal-peptide tail must PASS via plddt_term_bypass
    dis_pl_hi = [92.0] * len(full_seq)
    for idx in range(30, 40):
        dis_pl_hi[idx] = 40.0
    dis_pdb_hi = _make_fake_pdb(full_seq, start_res=1, plddts=dis_pl_hi)
    clean_hi, meta_hi = b7.slice_and_validate_pdb_text(
        dis_pdb_hi, expected_seq=dom_seq, span_start=31, span_end=120,
        min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=80.0,
    )
    assert clean_hi is not None and meta_hi["valid"] is True and float(meta_hi["mean_plddt"]) >= 80.0
    print("[PASS] test_domain_pdb_slicing_and_qc")


def test_banded_nw_and_homolog_gate() -> None:
    rng = random.Random(19)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    base = "".join(rng.choice(aa) for _ in range(180))

    def mutate(seq: str, keep_p: float) -> str:
        return "".join(c if rng.random() < keep_p else rng.choice([x for x in aa if x != c]) for c in seq)

    mid = mutate(base, 0.55)
    near_copy = mutate(base, 0.94)
    rand_seq = "".join(rng.choice(aa) for _ in range(180))
    sib = mutate(base, 0.60)
    sib_copy = mutate(sib, 0.97)
    too_short_cov = mid[:80]  # 80/180 = 0.444 < min_cov_ratio=0.50

    assert g7.banded_nw_identity(base, base) == 1.0
    # Default max_id is now 0.90 (Waves 4-6 parity, preserving [0.88, 0.90) hard homolog evaders)
    evader_89 = base[:160] + "".join(aa[(aa.index(c) + 1) % len(aa)] for c in base[160:])  # 160/180 = 0.8889
    st_ev89, id_ev89 = g7.evaluate_homolog_candidate(evader_89, base, [sib, base])
    assert st_ev89 == "ok" and 0.88 <= id_ev89 < 0.90, f"Expected [0.88, 0.90) evader to pass default 0.90 gate: {st_ev89}, {id_ev89}"

    st_mid, id_mid = g7.evaluate_homolog_candidate(mid, base, [sib, base], min_id=0.25, max_id=0.90)
    assert st_mid == "ok" and 0.45 <= id_mid <= 0.68, f"Unexpected mid: {st_mid}, {id_mid}"

    st_copy, id_copy = g7.evaluate_homolog_candidate(near_copy, base, [sib, base], min_id=0.25, max_id=0.90)
    assert st_copy == "too_close" and id_copy >= 0.90

    st_sib, _ = g7.evaluate_homolog_candidate(sib_copy, base, [sib, base], min_id=0.25, max_id=0.90)
    assert st_sib == "too_close"

    st_rand, id_rand = g7.evaluate_homolog_candidate(rand_seq, base, [sib, base], min_id=0.25, max_id=0.88)
    assert st_rand == "too_far" and id_rand < 0.25

    st_cov, _ = g7.evaluate_homolog_candidate(too_short_cov, base, [sib, base], min_id=0.25, max_id=0.88)
    assert st_cov == "too_far"
    print("[PASS] test_banded_nw_and_homolog_gate")


def test_foldseek_parse_and_sibling_diversity() -> None:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "test_3di.fasta"
        fp.write_text(
            ">AuxNatV26_00007.pdb_A\nDDPPVVQQ\n>AuxNatV26_00033.pdb\nAACCDD\n",
            encoding="utf-8",
        )
        m = g7.parse_foldseek_3di_fasta(fp)
        assert m == {"AuxNatV26_00007": "ddppvvqq", "AuxNatV26_00033": "aaccdd"}, f"Unexpected 3Di map: {m}"

    rng = random.Random(31)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    target = "".join(rng.choice(aa) for _ in range(100))
    # Near-identical sibling (>85% 5-mer Jaccard vs target) must be skipped; diverse siblings kept & length-sorted
    near_dup = ("W" if target[0] != "W" else "Y") + target[1:]
    div1 = "".join(rng.choice(aa) for _ in range(130))
    div2 = "".join(rng.choice(aa) for _ in range(85))
    picked = b7.select_diverse_siblings(target, [(0.92, near_dup), (0.55, div1), (0.45, div2)], max_siblings=9)
    assert near_dup not in picked
    assert picked == [div2, div1], f"Expected length-sorted diverse siblings, got {[len(x) for x in picked]}"
    print("[PASS] test_foldseek_parse_and_sibling_diversity")


def test_checkpoint_resume_and_fasta_emit() -> None:
    rng = random.Random(23)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    s1 = "".join(rng.choice(aa) for _ in range(100))
    s2 = "".join(rng.choice(aa) for _ in range(120))
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "shard.ckpt.tsv"
        out_fa = Path(td) / "shard.fasta"
        g7.append_checkpoint(ckpt, [("AuxNatV26_00001", "aux_id=AuxNatV26_00001 stratum=DarkMatter_Metagenomic", s1)])
        g7.append_checkpoint(ckpt, [("AuxNatV26_00002", "aux_id=AuxNatV26_00002 stratum=Post2021_Temporal", s2)])
        acc, seen = g7.load_checkpoint(ckpt)
        assert set(acc.keys()) == {"AuxNatV26_00001", "AuxNatV26_00002"}
        assert seen == {s1, s2}
        n_w = g7.write_final_fasta(out_fa, "ESM-3_Open", ["AuxNatV26_00002", "AuxNatV26_00001"], acc)
        assert n_w == 2
        txt = out_fa.read_text(encoding="utf-8")
        assert f">ESM-3_Open_00001 aux_id=AuxNatV26_00002 stratum=Post2021_Temporal len={len(s2)}\n" in txt
        assert f">ESM-3_Open_00002 aux_id=AuxNatV26_00001 stratum=DarkMatter_Metagenomic len={len(s1)}\n" in txt
    print("[PASS] test_checkpoint_resume_and_fasta_emit")


def test_9cell_70pct_struct_prioritized_allocation() -> None:
    assert b7.STRUCT_GENS == ("proteinmpnn", "saprot", "esm_if1", "esm3", "dplm2_invfold", "poet2_struct")
    assert b7.HOMOLOG_GENS == ("protmamba", "dayhoff_homolog", "poet2_homolog")
    assert len(b7.ALL_GENS) == 9
    assert not hasattr(b7, "REGEN_GENS"), "Hallucinated *_regen cells must not exist in Wave 7"
    assert not hasattr(g7, "run_w7_dplm_regen") and not hasattr(g7, "run_w7_evodiff_regen")

    rng = random.Random(99)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    targets = []
    pdb_meta = {}
    clean_sibs = {}
    idx = 0
    # Simulate realistic AFDB coverage across ALL 4 strata:
    # DarkMatter (20%) & Post2021 (15%) < 70% cap; Excised_Domains (80%) & Pre2021_InDist (85%) > 70% cap
    for st, n_st, pdb_frac, sib_frac in (
        ("DarkMatter_Metagenomic", 600, 0.20, 0.35),
        ("Post2021_Temporal", 200, 0.15, 0.50),
        ("Excised_Domains", 200, 0.80, 0.65),
        ("Pre2021_InDist", 400, 0.85, 0.75),
    ):
        for i_s in range(n_st):
            idx += 1
            L = rng.randint(60, 450)
            s = "".join(rng.choice(aa) for _ in range(L))
            aid = f"AuxNatV26_{idx:05d}"
            targets.append(b7.AuxTarget(aid, st, f"ACC{idx}", s, b7.seq_sha256(s), f"{aid} stratum={st}"))
            if i_s < int(round(n_st * pdb_frac)):
                pdb_meta[aid] = {"valid": True, "mean_plddt": 85.0}
            if (i_s % 100) < int(round(100 * sib_frac)):
                clean_sibs[aid] = ["A" * L]

    assigned = b7.allocate_targets_to_generators(
        targets, pdb_meta, clean_sibs=clean_sibs, max_struct_share=0.70
    )
    assert set(assigned.keys()) == set(b7.ALL_GENS)
    all_aids = [t.aux_id for lst in assigned.values() for t in lst]
    assert len(all_aids) == len(targets) and len(set(all_aids)) == len(targets)

    # Every single one of the 9 cells must receive ALL 4 strata!
    for gk in b7.ALL_GENS:
        st_c = Counter(t.stratum for t in assigned[gk])
        for st in b7.STRATA_ORDER:
            assert st_c[st] > 0, f"Cell {gk} missing stratum {st} (counts={dict(st_c)})"

    # Structure-scarce strata (<70% PDB coverage) must route 100% of available PDBs to STRUCT_GENS!
    struct_aids = {t.aux_id for gk in b7.STRUCT_GENS for t in assigned[gk]}
    for st in ("DarkMatter_Metagenomic", "Post2021_Temporal"):
        st_pdbs = {t.aux_id for t in targets if t.stratum == st and t.aux_id in pdb_meta}
        assert st_pdbs.issubset(struct_aids), f"Not all scarce {st} PDBs routed to STRUCT_GENS!"

    # Structure-rich strata (>70% PDB coverage) must cap STRUCT_GENS at exact 70% quota!
    for st, n_st in (("Excised_Domains", 200), ("Pre2021_InDist", 400)):
        n_st_struct = sum(1 for gk in b7.STRUCT_GENS for t in assigned[gk] if t.stratum == st)
        exp_q = sum(b7._largest_remainder_quotas(n_st, b7.DEFAULT_CELL_SHARES)[gk] for gk in b7.STRUCT_GENS)
        assert exp_q == int(round(0.70 * n_st))
        assert n_st_struct == exp_q, f"{st} struct count {n_st_struct} != exact 70% cap {exp_q}"

        # Furthermore, 0-sibling PDBs in structure-rich strata go to STRUCT_GENS first so surplus
        # PDBs spilling into HOMOLOG_GENS have siblings!
        hom_st_pdbs = [t for gk in b7.HOMOLOG_GENS for t in assigned[gk] if t.stratum == st and t.aux_id in pdb_meta]
        assert hom_st_pdbs and all(t.aux_id in clean_sibs for t in hom_st_pdbs), (
            f"Expected surplus PDBs routed to HOMOLOG_GENS in {st} to prioritize sibling-having targets"
        )

    # Even split across the 6 structure cells and across the 3 homolog cells
    struct_counts = [len(assigned[gk]) for gk in b7.STRUCT_GENS]
    hom_counts = [len(assigned[gk]) for gk in b7.HOMOLOG_GENS]
    assert max(struct_counts) - min(struct_counts) <= 4, f"Uneven struct cells: {struct_counts}"
    assert max(hom_counts) - min(hom_counts) <= 4, f"Uneven homolog cells: {hom_counts}"

    # Check 2-way and 4-way sharding balance
    for gk, n_sh in (("proteinmpnn", 2), ("esm3", 4), ("poet2_struct", 4), ("dayhoff_homolog", 4)):
        shards = b7.shard_round_robin_by_length(assigned[gk], n_sh)
        assert sum(len(sh) for sh in shards) == len(assigned[gk])
        assert max(len(sh) for sh in shards) - min(len(sh) for sh in shards) <= 1

    # Verify exact bijective S3 byte-slice line partitioning across every possible split step
    blob = b"\n".join(f"{i}\tAF-A0A000{i:04d}-F1-model_v6\t{i}".encode("ascii") for i in range(60)) + b"\n"
    expected_lines = blob.splitlines()
    for step in (7, 19, 31, 64, 128, 500):
        got = []
        for s_k in range(0, len(blob), step):
            e_k = min(len(blob), s_k + step)
            got.extend(
                b7._iter_lines_in_byte_slice(
                    lambda p, re_end: [blob[p : p + 13], blob[p + 13 : re_end + 1]],
                    s_k,
                    e_k,
                    len(blob),
                )
            )
        assert got == expected_lines, f"Bijective S3 chunk split failed for step={step} ({len(got)} vs {len(expected_lines)})"

    counts = {k: len(v) for k, v in assigned.items()}
    print(f"[PASS] test_9cell_70pct_struct_prioritized_allocation (counts={counts})")


def test_stratified_canary_sampling() -> None:
    entries = []
    idx = 0
    for st, n_st in (
        ("DarkMatter_Metagenomic", 80),
        ("Post2021_Temporal", 12),
        ("Excised_Domains", 30),
        ("Pre2021_InDist", 60),
    ):
        for j in range(n_st):
            idx += 1
            L = 50 + int(430 * j / max(1, n_st - 1))
            homs = ["A" * L] if (j % 4 != 3) else ["A" * L, "C" * L, "D" * L]
            entries.append({"aux_id": f"AuxNatV26_{idx:05d}", "stratum": st, "length": L, "homologs": homs})

    picked = g7.select_stratified_entries(entries, limit=16)
    assert len(picked) == 16
    assert len({x["aux_id"] for x in picked}) == 16
    st_counts = Counter(x["stratum"] for x in picked)
    assert dict(st_counts) == {
        "DarkMatter_Metagenomic": 4,
        "Post2021_Temporal": 4,
        "Excised_Domains": 4,
        "Pre2021_InDist": 4,
    }, f"Unexpected stratum counts: {st_counts}"
    lens = [x["length"] for x in picked]
    assert min(lens) <= 60 and max(lens) >= 460, f"Expected full length quantile span, got {min(lens)}..{max(lens)}"
    assert any(len(x["homologs"]) == 1 for x in picked) and any(len(x["homologs"]) >= 2 for x in picked)
    print("[PASS] test_stratified_canary_sampling")


def test_shell_and_cli_smoke() -> None:
    scripts = [
        ROUND2_DIR / "setup_wave4_envs.sh",
        ROUND2_DIR / "run_wave7_matched_nat.sh",
        REPO_ROOT / "vast" / "wave7_matched_config.sh",
        REPO_ROOT / "vast" / "wave7_matched_remote.sh",
        REPO_ROOT / "vast" / "wave7_matched_run.sh",
        REPO_ROOT / "vast" / "wave7_matched_teardown.sh",
    ]
    for sp in scripts:
        assert sp.is_file(), f"Missing script: {sp}"
        res = subprocess.run(["bash", "-n", str(sp)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed on {sp}: {res.stderr}"

    for py_sp in (
        ROUND2_DIR / "build_wave7_matched_nat_inputs.py",
        ROUND2_DIR / "gen_matched_nat_w7.py",
        ROUND2_DIR / "audit_wave7_canary.py",
    ):
        res = subprocess.run([sys.executable, str(py_sp), "--help"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"--help failed on {py_sp}: {res.stderr}"
    print(f"[PASS] test_shell_and_cli_smoke ({len(scripts)} bash scripts + 3 CLI --help checks)")


def main() -> None:
    test_domain_pdb_slicing_and_qc()
    test_banded_nw_and_homolog_gate()
    test_foldseek_parse_and_sibling_diversity()
    test_checkpoint_resume_and_fasta_emit()
    test_9cell_70pct_struct_prioritized_allocation()
    test_stratified_canary_sampling()
    test_shell_and_cli_smoke()
    print("ALL 9-CELL WAVE-7 MATCHED-NAT PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    main()
