#!/usr/bin/env python3
"""Unit & integration tests for the Wave 7.1 backfill pipeline (ESMFold+AFDB allocator,
gen_matched_nat_w7 --protmamba-max-new-tokens, shell syntax, and CLI --help checks)."""
from __future__ import annotations

import inspect
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

import build_wave7_matched_nat_inputs as b7  # noqa: E402
import esmfold_and_allocate_w71 as ef71  # noqa: E402
import gen_matched_nat_w7 as g7  # noqa: E402


def _make_fake_pdb(seq: str, plddt_val: float = 85.0, include_o: bool = True) -> str:
    one_to_three = {v: k for k, v in b7.THREE_TO_ONE.items()}
    atoms = (("N", 0.0), ("CA", 1.2), ("C", 2.4), ("O", 2.8)) if include_o else (("N", 0.0), ("CA", 1.2), ("C", 2.4))
    lines = []
    serial = 1
    for i, aa in enumerate(seq):
        rn = i + 1
        res3 = one_to_three[aa]
        for aname, dx in atoms:
            x = float(i) * 3.8 + dx
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {res3} A{rn:4d}    "
                f"{x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{plddt_val:6.2f}           C  "
            )
            serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def test_plddt_normalization_and_pure_pytorch_pdb_qc() -> None:
    rng = random.Random(71)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    seq = "".join(rng.choice(aa) for _ in range(95))

    # 1. [0, 1] B-factor scale must normalize to [0, 100] and pass QC
    pdb_01 = _make_fake_pdb(seq, plddt_val=0.84)
    norm_pdb = ef71.normalize_pdb_plddt_scale(pdb_01)
    clean_pdb, meta = b7.slice_and_validate_pdb_text(
        norm_pdb, expected_seq=seq, span_start=None, span_end=None, min_mean_plddt=70.0, plddt_term_bypass=70.0
    )
    assert clean_pdb is not None and meta["valid"] is True
    assert abs(float(meta["mean_plddt"]) - 84.0) < 0.05

    # 2. Pure-PyTorch/NumPy coords_and_plddt_to_pdb serializer -> passes QC & gen_matched_nat_w7 parser
    L = len(seq)
    bb = np.zeros((L, 4, 3), dtype=np.float32)
    for i in range(L):
        bb[i, 0] = (i * 3.8 + 0.0, 0.0, 0.0)
        bb[i, 1] = (i * 3.8 + 1.2, 0.0, 0.0)
        bb[i, 2] = (i * 3.8 + 2.4, 0.0, 0.0)
        bb[i, 3] = (i * 3.8 + 2.8, 0.5, 0.0)
    plddt_01 = np.full((L,), 0.78, dtype=np.float32)
    pdb_txt = ef71.coords_and_plddt_to_pdb(bb, plddt_01, seq=seq)
    clean_fb, meta_fb = b7.slice_and_validate_pdb_text(
        pdb_txt, expected_seq=seq, span_start=None, span_end=None, min_mean_plddt=70.0, plddt_term_bypass=70.0
    )
    assert clean_fb is not None and meta_fb["valid"] is True
    assert abs(float(meta_fb["mean_plddt"]) - 78.0) < 0.05

    # 3. Low pLDDT (<70) must fail
    low_plddt = np.full((L,), 0.62, dtype=np.float32)
    low_pdb = ef71.coords_and_plddt_to_pdb(bb, low_plddt, seq=seq)
    clean_low, meta_low = b7.slice_and_validate_pdb_text(
        low_pdb, expected_seq=seq, span_start=None, span_end=None, min_mean_plddt=70.0, plddt_term_bypass=70.0
    )
    assert clean_low is None and meta_low["reason"] == "low_plddt"
    print("[PASS] test_plddt_normalization_and_pure_pytorch_pdb_qc")


def test_weighted_6cell_stratified_allocation() -> None:
    rng = random.Random(7101)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    entries = []
    idx = 0
    # Simulate realistic Wave 7.1 merged pool: AFDB + ESMFold across all 4 strata and lengths 50..500
    specs = [
        ("DarkMatter_Metagenomic", 350, "afdb_v6", 60, 480),
        ("DarkMatter_Metagenomic", 900, "esmfold_v1", 55, 250),
        ("Post2021_Temporal", 180, "afdb_v6", 65, 490),
        ("Post2021_Temporal", 320, "esmfold_v1", 60, 460),
        ("Excised_Domains", 250, "afdb_v4", 70, 450),
        ("Excised_Domains", 70, "esmfold_v1", 250, 495),
        ("Pre2021_InDist", 230, "afdb_v4", 55, 495),
    ]
    for st, count, src, lo_l, hi_l in specs:
        for _ in range(count):
            idx += 1
            L = rng.randint(lo_l, hi_l)
            seq = "".join(rng.choice(aa) for _ in range(L))
            aid = f"AuxNatV26_{idx:05d}"
            entries.append({
                "aux_id": aid,
                "acc": f"ACC{idx:05d}",
                "stratum": st,
                "is_excised_domain": st == "Excised_Domains",
                "span": f"20..{20 + L - 1}" if st == "Excised_Domains" else "",
                "pdb_relpath": f"{'pdbs_esmfold' if src == 'esmfold_v1' else 'pdbs'}/{aid}.pdb",
                "pdb_src": src,
                "length": L,
                "mean_plddt": round(rng.uniform(71.0, 95.0), 2),
                "native_seq": seq,
                "nat_seq": seq,
                "nat_seq_sha256": ef71.seq_sha256(seq),
            })

    allocated = ef71.allocate_structures_weighted_stratified(entries)
    total = len(entries)
    all_assigned_aids = [e["aux_id"] for lst in allocated.values() for e in lst]
    assert len(all_assigned_aids) == total and len(set(all_assigned_aids)) == total

    pop_med = float(np.median([e["length"] for e in entries]))
    pop_ef_frac = sum(1 for e in entries if e["pdb_src"] == "esmfold_v1") / total

    for gen_key, target_w, n_shards in ef71.STRUCT_ALLOC_SPECS:
        cell_items = allocated[gen_key]
        act_w = len(cell_items) / total
        assert abs(act_w - target_w) < 0.002, f"{gen_key}: actual share {act_w:.4f} != target {target_w:.4f}"

        # Every cell must receive all 4 strata
        st_c = Counter(e["stratum"] for e in cell_items)
        for st in b7.STRATA_ORDER:
            assert st_c[st] > 0, f"{gen_key} missing stratum {st}"

        # AFDB vs ESMFold balance must match population within 2%
        ef_frac = sum(1 for e in cell_items if e["pdb_src"] == "esmfold_v1") / len(cell_items)
        assert abs(ef_frac - pop_ef_frac) < 0.02, f"{gen_key} ESMFold frac {ef_frac:.3f} vs pop {pop_ef_frac:.3f}"

        # Median length must closely track population median
        cell_med = float(np.median([e["length"] for e in cell_items]))
        assert abs(cell_med - pop_med) <= 12.0, f"{gen_key} median len {cell_med:.1f} vs pop {pop_med:.1f}"

        # Shard split balance
        shards = ef71.shard_entries_stratified(cell_items, n_shards)
        assert len(shards) == n_shards
        assert sum(len(sh) for sh in shards) == len(cell_items)
        assert max(len(sh) for sh in shards) - min(len(sh) for sh in shards) <= 1

    counts = {k: len(v) for k, v in allocated.items()}
    print(f"[PASS] test_weighted_6cell_stratified_allocation (total={total}, counts={counts})")


def test_skip_esmfold_merge_resume_and_excised_domain() -> None:
    rng = random.Random(7102)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    with tempfile.TemporaryDirectory(prefix="test_w71_alloc_") as td_s:
        td = Path(td_s)
        in_dir = td / "inputs"
        out_dir = td / "out"
        (in_dir / "pdbs").mkdir(parents=True)
        (in_dir / "pdbs_esmfold").mkdir(parents=True)

        afdb_list = []
        ef_cands = []
        shard0_cache = {}
        shard1_cache = {}

        # Create 40 AFDB ready PDBs across all 4 strata
        for i in range(40):
            st = b7.STRATA_ORDER[i % 4]
            L = 60 + (i * 10) % 380
            seq = "".join(rng.choice(aa) for _ in range(L))
            aid = f"AuxNatV26_{i + 1:05d}"
            pdb_rel = f"pdbs/{aid}.pdb"
            (in_dir / pdb_rel).write_text(_make_fake_pdb(seq, plddt_val=86.0), encoding="utf-8")
            afdb_list.append({
                "aux_id": aid,
                "stratum": st,
                "acc": f"P{i:05d}",
                "nat_seq": seq,
                "native_seq": seq,
                "nat_seq_sha256": ef71.seq_sha256(seq),
                "length": L,
                "span": f"10..{10 + L - 1}" if st == "Excised_Domains" else "",
                "pdb_relpath": pdb_rel,
                "mean_plddt": 86.0,
                "pdb_src": "afdb_v6",
            })

        # Create 30 ESMFold candidates: 24 valid (split across shard0 & shard1 caches, incl. Excised_Domains
        # with parent span metadata + 1..L excised PDB), 6 failed (low_plddt)
        for j in range(30):
            st = ("DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains")[j % 3]
            L = 80 + (j * 11) % 320
            seq = "".join(rng.choice(aa) for _ in range(L))
            aid = f"AuxNatV26_{100 + j:05d}"
            span_s = f"45..{45 + L - 1}" if st == "Excised_Domains" else ""
            ef_cands.append({
                "aux_id": aid,
                "stratum": st,
                "acc": f"Q{j:05d}",
                "nat_seq": seq,
                "native_seq": seq,
                "nat_seq_sha256": ef71.seq_sha256(seq),
                "length": L,
                "span": span_s,
                "pdb_relpath": f"pdbs_esmfold/{aid}.pdb",
            })
            target_cache = shard0_cache if (j % 2 == 0) else shard1_cache
            if j < 24:
                (in_dir / "pdbs_esmfold" / f"{aid}.pdb").write_text(_make_fake_pdb(seq, plddt_val=81.5), encoding="utf-8")
                target_cache[aid] = {
                    "valid": True,
                    "mean_plddt": 81.5,
                    "length": L,
                    "pdb_src": "esmfold_v1",
                    "pdb_relpath": f"pdbs_esmfold/{aid}.pdb",
                }
            else:
                target_cache[aid] = {
                    "valid": False,
                    "reason": "low_plddt",
                    "mean_plddt": 54.0,
                    "pdb_src": "esmfold_v1",
                }

        (in_dir / "afdb_ready_w71.json").write_text(json.dumps(afdb_list), encoding="utf-8")
        (in_dir / "esmfold_candidates_w71.json").write_text(json.dumps(ef_cands), encoding="utf-8")
        (in_dir / ".esmfold_qc_cache_w71.shard0.json").write_text(json.dumps(shard0_cache), encoding="utf-8")
        (in_dir / ".esmfold_qc_cache_w71.shard1.json").write_text(json.dumps(shard1_cache), encoding="utf-8")

        res = subprocess.run(
            [
                sys.executable,
                str(ROUND2_DIR / "esmfold_and_allocate_w71.py"),
                "--inputs-dir", str(in_dir),
                "--out-dir", str(out_dir),
                "--skip-esmfold",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"esmfold_and_allocate_w71.py --skip-esmfold failed:\n{res.stdout}\n{res.stderr}"

        # Merged main cache must contain all 30 shard entries
        merged_cache = json.loads((in_dir / ".esmfold_qc_cache_w71.json").read_text(encoding="utf-8"))
        assert len(merged_cache) == 30

        # Verify all 10 expected shard JSONs exist and sum to 40 AFDB + 24 valid ESMFold = 64
        expected_shards = [
            "struct_poet2_struct_w71_a.json",
            "struct_poet2_struct_w71_b.json",
            "struct_esm_if1_w71_a.json",
            "struct_esm_if1_w71_b.json",
            "struct_dplm2_invfold_w71_a.json",
            "struct_dplm2_invfold_w71_b.json",
            "struct_esm3_w71_a.json",
            "struct_esm3_w71_b.json",
            "struct_saprot_w71_a.json",
            "struct_proteinmpnn_w71_a.json",
        ]
        required_keys = {
            "aux_id", "acc", "stratum", "is_excised_domain", "span",
            "pdb_relpath", "pdb_src", "length", "mean_plddt", "native_seq", "nat_seq_sha256",
        }
        seen_ids = set()
        for fn in expected_shards:
            fp = out_dir / fn
            assert fp.is_file(), f"Missing shard file: {fn}"
            rows = json.loads(fp.read_text(encoding="utf-8"))
            assert len(rows) > 0, f"Empty shard file: {fn}"
            for r in rows:
                assert required_keys.issubset(r.keys()), f"Missing keys in {fn}: {required_keys - set(r.keys())}"
                assert (in_dir / r["pdb_relpath"]).is_file()
                # Confirm gen_matched_nat_w7 backbone parser reads every emitted PDB cleanly!
                parsed = g7._parse_pdb_backbone(in_dir / r["pdb_relpath"], expected_seq=r["native_seq"])
                assert parsed is not None and parsed[2] == r["native_seq"]
                seen_ids.add(r["aux_id"])
        assert len(seen_ids) == 64, f"Expected 64 total allocated entries, got {len(seen_ids)}"
        assert (out_dir / "w71_struct_allocation_summary.txt").is_file()
    print("[PASS] test_skip_esmfold_merge_resume_and_excised_domain")


def test_gen_matched_nat_w7_protmamba_tokens_and_generic_ids() -> None:
    sig = inspect.signature(g7.run_w7_protmamba)
    assert "max_new_tokens" in sig.parameters
    assert sig.parameters["max_new_tokens"].default == 520

    # Verify CLI --help exposes --protmamba-max-new-tokens
    res = subprocess.run(
        [sys.executable, str(ROUND2_DIR / "gen_matched_nat_w7.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "--protmamba-max-new-tokens" in res.stdout

    # Verify generic W71U50_* IDs work identically to AuxNatV26_* across checkpoint/FASTA/Foldseek helpers
    rng = random.Random(7103)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    s1 = "".join(rng.choice(aa) for _ in range(280))
    s2 = "".join(rng.choice(aa) for _ in range(475))
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "w71_pm.ckpt.tsv"
        out_fa = Path(td) / "w71_pm.fasta"
        g7.append_checkpoint(
            ckpt,
            [
                ("W71U50_00001", "aux_id=W71U50_00001 stratum=Pre2021_InDist cell=w71_protmamba_qlfix", s1),
                ("AuxNatV26_09999", "aux_id=AuxNatV26_09999 stratum=DarkMatter_Metagenomic cell=w71_protmamba_qlfix", s2),
            ],
        )
        acc, seen = g7.load_checkpoint(ckpt)
        assert set(acc.keys()) == {"W71U50_00001", "AuxNatV26_09999"}
        assert seen == {s1, s2}
        n_w = g7.write_final_fasta(out_fa, "ProtMamba", ["W71U50_00001", "AuxNatV26_09999"], acc)
        assert n_w == 2
        txt = out_fa.read_text(encoding="utf-8")
        assert "aux_id=W71U50_00001" in txt and "cell=w71_protmamba_qlfix" in txt
        assert "aux_id=AuxNatV26_09999" in txt

        f3di = Path(td) / "f3di.fa"
        f3di.write_text(">W71U50_00001.pdb_A\nDDPPQQ\n>AuxNatV26_09999.pdb\nAABBCC\n", encoding="utf-8")
        assert g7.parse_foldseek_3di_fasta(f3di) == {"W71U50_00001": "ddppqq", "AuxNatV26_09999": "aabbcc"}
    print("[PASS] test_gen_matched_nat_w7_protmamba_tokens_and_generic_ids")


def test_shell_and_cli_smoke() -> None:
    scripts = [
        ROUND2_DIR / "run_wave71_all.sh",
        REPO_ROOT / "vast" / "wave71_config.sh",
        REPO_ROOT / "vast" / "wave71_remote.sh",
        REPO_ROOT / "vast" / "wave71_run.sh",
        REPO_ROOT / "vast" / "wave71_teardown.sh",
    ]
    for sp in scripts:
        assert sp.is_file(), f"Missing script: {sp}"
        res = subprocess.run(["bash", "-n", str(sp)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed on {sp}: {res.stderr}"

    for py_sp in (
        ROUND2_DIR / "esmfold_and_allocate_w71.py",
        ROUND2_DIR / "gen_matched_nat_w7.py",
    ):
        res = subprocess.run([sys.executable, str(py_sp), "--help"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"--help failed on {py_sp}: {res.stderr}"
    print(f"[PASS] test_shell_and_cli_smoke ({len(scripts)} bash scripts + 2 CLI --help checks)")


def main() -> None:
    test_plddt_normalization_and_pure_pytorch_pdb_qc()
    test_weighted_6cell_stratified_allocation()
    test_skip_esmfold_merge_resume_and_excised_domain()
    test_gen_matched_nat_w7_protmamba_tokens_and_generic_ids()
    test_shell_and_cli_smoke()
    print("ALL WAVE 7.1 BACKFILL PIPELINE TESTS PASSED.")


if __name__ == "__main__":
    main()
