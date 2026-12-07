#!/usr/bin/env python3
"""Local pre-flight unit & invariant test suite for Wave 7.2 Targeted Generation."""
from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
V4_DIR = ROUND2_DIR / "v4_split"
W72_DIR = ROUND2_DIR / "inputs_cache" / "wave72"

for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from v4_split_loader import load_v4_dataset  # noqa: E402


def test_required_files_present() -> None:
    req = [
        W72_DIR / "afdb_ready_w71.json",
        W72_DIR / "afdb_ready_w72.json",
        W72_DIR / "esmfold_candidates_w71.json",
        W72_DIR / "esmfold_candidates_w72.json",
        W72_DIR / "w72_afdb_pdbs.tar.gz",
        W72_DIR / "w72_target_nats.fasta",
        W72_DIR / "w72_sibling_homologs_ref.fasta.gz",
        W72_DIR / "w72_v4_active_comps.fasta.gz",
        W72_DIR / "zymctrl_base_ecs_w72.json",
        W72_DIR / "zymctrl_fulldist_ecs_w72.json",
        W72_DIR / "v42_nat_ql_pmf.json",
        W72_DIR / "zymctrl_short_pmf_w72.json",
        W72_DIR / "w72_inputs_summary.json",
        W72_DIR / "README.md",
        ROUND2_DIR / "run_wave72_all.sh",
        REPO_ROOT / "vast" / "wave72_config.sh",
        REPO_ROOT / "vast" / "wave72_remote.sh",
        REPO_ROOT / "vast" / "wave72_run.sh",
        REPO_ROOT / "vast" / "wave72_teardown.sh",
    ]
    for p in req:
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty required Wave-7.2 file: {p}"


def test_track1_disjoint_unpaired_v42_and_balanced() -> None:
    ds = load_v4_dataset(V4_DIR, prepare_views=False)
    paired_nat = set(ds.syn_to_nat_idx.values())
    comp_sizes = Counter(int(c) for c in ds.component_ids.tolist())

    t1a = json.loads((W72_DIR / "afdb_ready_w71.json").read_text(encoding="utf-8"))
    t1b = json.loads((W72_DIR / "esmfold_candidates_w71.json").read_text(encoding="utf-8"))
    t1c = []
    for jp in sorted(W72_DIR.glob("clusters_*_w72_*.json")):
        t1c.extend(json.loads(jp.read_text(encoding="utf-8")))

    assert len(t1a) >= 1000, f"Expected >=1000 Track 1A AFDB PDBs, got {len(t1a)}"
    assert len(t1b) >= 1000, f"Expected >=1000 Track 1B ESMFold candidates, got {len(t1b)}"

    seen_aids = set()
    seen_v4i = set()
    for tag, items in (("track1a", t1a), ("track1b", t1b), ("track1c", t1c)):
        sh_cnt = Counter()
        for e in items:
            aid = str(e["aux_id"])
            v4i = int(e["v4_idx"])
            assert aid not in seen_aids, f"Duplicate aux_id across Track 1 ({tag}): {aid}"
            assert v4i not in seen_v4i, f"Duplicate v4_idx across Track 1 ({tag}): {v4i}"
            seen_aids.add(aid)
            seen_v4i.add(v4i)
            assert ds.roles[v4i] == "bg_nat", f"{aid} is not bg_nat!"
            assert v4i not in paired_nat, f"{aid} was already paired in v4.2!"
            assert ds.nat_strata[v4i] in ("Post2021_Temporal", "Excised_Domains")
            assert ds.all_seqs[v4i] == e["nat_seq"]
            assert comp_sizes[int(ds.component_ids[v4i])] <= 3
            sh_cnt[int(ds.shards[v4i])] += 1
        if len(items) >= 100:
            assert len(sh_cnt) == 10, f"{tag} missing shards: {sh_cnt}"
            assert min(sh_cnt.values()) / max(sh_cnt.values()) >= 0.70, f"{tag} shard skew: {sh_cnt}"

    # Verify all Track 1A PDBs exist in w72_afdb_pdbs.tar.gz
    with tarfile.open(W72_DIR / "w72_afdb_pdbs.tar.gz", "r:gz") as tf:
        members = {m.name for m in tf.getmembers() if m.isfile() and m.size > 200}
    for e in t1a:
        assert e["pdb_relpath"] in members, f"Missing PDB in tarball: {e['pdb_relpath']}"


def test_phase0_allocator_dryrun() -> None:
    with tempfile.TemporaryDirectory(prefix="w72_alloc_test_") as td_s:
        td = Path(td_s)
        subprocess.run(
            [
                sys.executable,
                str(ROUND2_DIR / "esmfold_and_allocate_w71.py"),
                "--inputs-dir", str(W72_DIR),
                "--out-dir", str(td),
                "--skip-esmfold",
                "--allow-missing-pdbs",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for fn in (
            "struct_poet2_struct_w71_a.json", "struct_poet2_struct_w71_b.json",
            "struct_esm_if1_w71_a.json", "struct_esm_if1_w71_b.json",
            "struct_dplm2_invfold_w71_a.json", "struct_dplm2_invfold_w71_b.json",
            "struct_esm3_w71_a.json", "struct_esm3_w71_b.json",
            "struct_saprot_w71_a.json", "struct_proteinmpnn_w71_a.json",
            "w71_struct_allocation_summary.txt",
        ):
            assert (td / fn).is_file() and (td / fn).stat().st_size > 10, f"Missing allocated shard {fn}"


def test_track2_zymctrl_and_pmfs() -> None:
    zb = json.loads((W72_DIR / "zymctrl_base_ecs_w72.json").read_text(encoding="utf-8"))
    zf = json.loads((W72_DIR / "zymctrl_fulldist_ecs_w72.json").read_text(encoding="utf-8"))
    assert len(zb) >= 400 and len({e["ec"] for e in zb}) == len(zb)
    assert len(zf) >= 150 and len({e["ec"] for e in zf}) == len(zf)
    assert sum(1 for e in zb if int(e.get("median_len", 250)) < 200) >= 180
    assert sum(1 for e in zf if int(e.get("median_len", 250)) < 200) >= 50

    for pmf_name in ("v42_nat_ql_pmf.json", "zymctrl_short_pmf_w72.json"):
        pmf = json.loads((W72_DIR / pmf_name).read_text(encoding="utf-8"))
        tot = sum(float(v) for v in pmf.values())
        assert abs(tot - 1.0) < 1e-6, f"{pmf_name} sums to {tot}"


def test_shell_scripts_syntax() -> None:
    scripts = [
        ROUND2_DIR / "run_wave72_all.sh",
        REPO_ROOT / "vast" / "wave72_config.sh",
        REPO_ROOT / "vast" / "wave72_remote.sh",
        REPO_ROOT / "vast" / "wave72_run.sh",
        REPO_ROOT / "vast" / "wave72_teardown.sh",
    ]
    subprocess.run(["bash", "-n", *[str(s) for s in scripts]], check=True)


def main() -> None:
    tests = [
        test_required_files_present,
        test_track1_disjoint_unpaired_v42_and_balanced,
        test_phase0_allocator_dryrun,
        test_track2_zymctrl_and_pmfs,
        test_shell_scripts_syntax,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)} Wave-7.2 pre-flight pipeline tests PASSED.", flush=True)


if __name__ == "__main__":
    main()
