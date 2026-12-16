#!/usr/bin/env python3
"""Build strictly leak-free local inputs & pre-registered spec for Option-1 Unseen-Generator Lockbox.

Produces under `round2/lockbox_v44_unseen_gen/`:
  - `profam_families_lt25.json`: 320 held-out benign non-viral Swiss-Prot protein families
    (3-6 diverse homologs each, <25%-ID to all 107,331 v4.4 sequences AND <25%-ID to
    nat_inrange_50_500.fasta, and <85%-ID pairwise within each family) for ProFam-1.
  - `nat_inrange_sota_5fold.npz`: exact precomputed 5-fold OOB-Z scores of the 5 SOTA arms
    (`esm2_3b_fr`, `esm2_3b_lora4`, `esmc_600m_fr`, `esmc_600m_lora8`, `progen3_3b_fr`) on
    the 3,000 sealed `nat_inrange_50_500.fasta` controls (copied & SHA-verified from
    `round2/lockbox_v44_regimes/scores_cache/*_len512.npz`).
  - `preregistered_spec.json` & `README.md`: frozen SOTA weights, v4.4 OOF q99/q98 thresholds,
    8 unseen generator definitions, dual RAW_NONVIRAL + CLEAN_LT25 evaluation protocol, and
    cryptographic SHA-256 input provenance.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))
from common import CANONICAL_AA, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402
import eval_lockbox_v44_regimes as ev_reg  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_trim_sha(seq: str) -> str:
    s = normalize_construct_seq(seq, sanitize=True)[:512]
    L = len(s)
    if L >= 45:
        s_int = s[10 : L - 5]
    elif L >= 15:
        st = min(10, max(0, (L - 10) // 3))
        en = min(L, max(st + 10, L - min(5, max(0, (L - 10) // 6))))
        s_int = s[st:en]
    else:
        s_int = s
    return sha256_str(s_int)


def kmer_jaccard_approx_id(a: str, b: str, k: int = 4) -> float:
    """Fast proxy to reject near-identical homologs (>85% ID) inside a ProFam prompt family."""
    if a == b:
        return 1.0
    if len(a) < k or len(b) < k:
        return 0.0
    sa = {a[i : i + k] for i in range(len(a) - k + 1)}
    sb = {b[i : i + k] for i in range(len(b) - k + 1)}
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def run_mmseqs_hits(
    q_fasta: Path,
    t_fasta: Path,
    mmseqs_bin: str,
    sens: float,
    threads: int,
    tag: str,
) -> Set[str]:
    with tempfile.TemporaryDirectory(prefix=f"unseen_mm_{tag}_") as td:
        out_tsv = Path(td) / "hits.tsv"
        tmp = Path(td) / "tmp"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(q_fasta), str(t_fasta), str(out_tsv), str(tmp),
                "-s", f"{sens}", "-e", "5e-2", "--min-seq-id", "0.25",
                "--alignment-mode", "3", "-c", "0.0", "--cov-mode", "0", "--max-seqs", "200",
                "--format-output", "query,target,fident,qcov,tcov,evalue",
                "--threads", str(threads), "-v", "1",
            ],
            check=True,
        )
        hits: Set[str] = set()
        if out_tsv.is_file():
            with open(out_tsv, encoding="utf-8") as f:
                for line in f:
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 6 and float(p[2]) >= 0.25 and max(float(p[3]), float(p[4])) >= 0.30 and float(p[5]) <= 5e-2:
                        hits.add(p[0])
        print(f"  [mmseqs:{tag}] dropped {len(hits):,} hits", flush=True)
        return hits


def build_profam_families(
    sprot_nonviral: Path,
    v4_tsv: Path,
    nat_inrange_fa: Path,
    viral_sprot_fa: Path,
    mmseqs_bin: str,
    threads: int,
    target_families: int = 320,
    seed: int = 448001,
) -> List[Dict]:
    t0 = time.time()
    rng = random.Random(seed)

    # Load exact & norm-trim SHAs of v4.4 and nat_inrange for fast pre-filtering
    banned_sha: Set[str] = set()
    banned_nsha: Set[str] = set()
    v4_recs: List[Tuple[str, str]] = []
    with open(v4_tsv, encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        i_id, i_seq, i_sha, i_nsha = hdr.index("v4_idx"), hdr.index("seq"), hdr.index("seq_sha256"), hdr.index("norm_trim_sha256")
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            v4_recs.append((f"v4_{p[i_id]}", p[i_seq]))
            banned_sha.add(p[i_sha])
            banned_nsha.add(p[i_nsha])

    nat_recs = parse_fasta(nat_inrange_fa)
    for _, s in nat_recs:
        banned_sha.add(sha256_str(s))
        banned_nsha.add(norm_trim_sha(s))

    # Load clean candidate Swiss-Prot non-viral sequences in [60..460] aa
    sprot_pool: Dict[str, str] = {}
    seen_s: Set[str] = set()
    for hdr, seq in parse_fasta(sprot_nonviral):
        seq = seq.upper()
        if not (60 <= len(seq) <= 460) or any(c not in CANONICAL_AA for c in seq):
            continue
        if not is_valid_synthetic_seq(seq, min_len=60, max_len=460):
            continue
        sh = sha256_str(seq)
        if sh in seen_s or sh in banned_sha or norm_trim_sha(seq) in banned_nsha:
            continue
        seen_s.add(sh)
        acc = hdr.split()[0].split("|")[1] if "|" in hdr.split()[0] else hdr.split()[0]
        if acc not in sprot_pool:
            sprot_pool[acc] = seq
    print(f"[profam-build] Loaded {len(sprot_pool):,} exact-disjoint Swiss-Prot [60..460] candidates ({time.time()-t0:.1f}s)", flush=True)

    with tempfile.TemporaryDirectory(prefix="profam_fam_") as td:
        td_p = Path(td)
        cand_fa = td_p / "cand.fasta"
        with open(cand_fa, "w", encoding="utf-8") as f:
            for acc, seq in sprot_pool.items():
                f.write(f">{acc}\n{seq}\n")

        # Cluster Swiss-Prot candidates at 30% identity FIRST to identify natural multi-member families!
        clu_pref = td_p / "clu30"
        clu_tmp = td_p / "clu_tmp"
        subprocess.run(
            [
                mmseqs_bin, "easy-cluster", str(cand_fa), str(clu_pref), str(clu_tmp),
                "--min-seq-id", "0.30", "-c", "0.60", "--cov-mode", "0",
                "--threads", str(threads), "-v", "1",
            ],
            check=True,
        )
        clusters: Dict[str, List[str]] = collections.defaultdict(list)
        with open(f"{clu_pref}_cluster.tsv", encoding="utf-8") as f:
            for line in f:
                rep, mem = line.rstrip("\n").split("\t")
                clusters[rep].append(mem)

        # Keep clusters with 3..40 members (genuine multi-member protein families, avoiding mega-superfamilies)
        multi_clusters = {rep: mems for rep, mems in clusters.items() if 3 <= len(mems) <= 40}
        print(f"[profam-build] Found {len(multi_clusters):,} multi-member clusters (size 3..40)", flush=True)

        # Screen all multi-member clusters (size 3..40) to comfortably exceed target_families=320
        rep_keys = sorted(multi_clusters.keys())
        rng.shuffle(rep_keys)
        sub_accs: List[str] = []
        for rep in rep_keys:
            mems = multi_clusters[rep]
            # Pick up to 8 diverse members per candidate cluster
            picked: List[str] = []
            for m in mems:
                sm = sprot_pool[m]
                if all(kmer_jaccard_approx_id(sm, sprot_pool[x]) < 0.65 for x in picked):
                    picked.append(m)
                if len(picked) >= 8:
                    break
            if len(picked) >= 3:
                multi_clusters[rep] = picked
                sub_accs.extend(picked)
            else:
                multi_clusters[rep] = []

        sub_fa = td_p / "sub_members.fasta"
        with open(sub_fa, "w", encoding="utf-8") as f:
            for acc in sorted(set(sub_accs)):
                f.write(f">{acc}\n{sprot_pool[acc]}\n")
        print(f"[profam-build] Screening {len(set(sub_accs)):,} family members against v4.4 + nat_inrange + viral...", flush=True)

        # Build combined ban FASTA (v4.4 + nat_inrange + viral_sprot)
        ban_fa = td_p / "ban_v4_nat_vir.fasta"
        with open(ban_fa, "w", encoding="utf-8") as f:
            for qid, seq in v4_recs:
                f.write(f">{qid}\n{seq}\n")
            for idx, (_, seq) in enumerate(nat_recs):
                f.write(f">nat_{idx}\n{seq}\n")
            for idx, (_, seq) in enumerate(parse_fasta(viral_sprot_fa)):
                f.write(f">vir_{idx}\n{seq}\n")

        bad_ids = run_mmseqs_hits(sub_fa, ban_fa, mmseqs_bin, sens=7.5, threads=threads, tag="vs_v4_nat_vir")

        # Keep ONLY families where EVERY selected prompt member is strictly <25%-ID to v4.4 + nat_inrange + viral!
        clean_families: List[Dict] = []
        for rep in rep_keys:
            mems = multi_clusters.get(rep, [])
            if not mems:
                continue
            # Strictly require zero hits across the entire cluster sample
            if any(m in bad_ids for m in mems):
                continue
            clean_mems = mems[:5]
            lens = [len(sprot_pool[m]) for m in clean_mems]
            clean_families.append({
                "family_id": f"fam_{rep}",
                "rep_acc": rep,
                "accessions": clean_mems,
                "sequences": [sprot_pool[m] for m in clean_mems],
                "mean_len": round(float(np.mean(lens)), 1),
                "min_len": int(min(lens)),
                "max_len": int(max(lens)),
            })
            if len(clean_families) >= target_families:
                break

    print(f"[profam-build] Selected {len(clean_families)} strictly clean (<25%-ID) protein families ({time.time()-t0:.1f}s)", flush=True)
    if len(clean_families) < target_families:
        raise RuntimeError(f"Only found {len(clean_families)} clean families (< {target_families})")
    return clean_families


def extract_verified_nat_inrange_scores(regimes_dir: Path, out_npz: Path) -> Tuple[str, int]:
    """Extract & SHA-verify the exact 3,000 nat_inrange 5-fold SOTA scores from Option-3 scores_cache."""
    rows_512 = ev_reg.assemble_manifest(regimes_dir, include_inrange=True)
    nat_rows = [r for r in rows_512 if r["track"] == "nat_inrange"]
    assert len(nat_rows) == 3000, f"Expected 3000 nat_inrange rows, got {len(nat_rows)}"
    # Verify nat_inrange is strictly the first 3,000 rows in exact order
    assert all(rows_512[i]["track"] == "nat_inrange" for i in range(3000))

    msha_512 = ev_reg._manifest_sha256([(r["seq_id"], r["seq"]) for r in rows_512])
    nat_msha = ev_reg._manifest_sha256([(r["seq_id"], r["seq"]) for r in nat_rows])

    cache_dir = regimes_dir / "scores_cache"
    out: Dict[str, np.ndarray] = {
        "nat_manifest_sha256": np.array(nat_msha),
        "source_len512_manifest_sha256": np.array(msha_512),
        "seq_ids": np.array([r["seq_id"] for r in nat_rows]),
        "strata": np.array([r["cell_or_stratum"] for r in nat_rows]),
        "seq_lens": np.array([int(r["seq_len"]) for r in nat_rows], dtype=np.int32),
    }

    for fname, keys in [
        ("esm2_3b_len512.npz", ("esm2_3b_fr_z", "esm2_3b_lora4_z")),
        ("esmc_600m_len512.npz", ("esmc_600m_fr_z", "esmc_600m_lora8_z")),
        ("progen3_3b_len512.npz", ("progen3_3b_fr_z",)),
    ]:
        d = dict(np.load(cache_dir / fname, allow_pickle=False))
        assert str(d["manifest_sha256"].item()) == msha_512, f"manifest_sha256 mismatch in {fname}"
        for k in keys:
            arr = d[k][:, :3000].astype(np.float32)
            assert arr.shape == (5, 3000) and np.all(np.isfinite(arr))
            out[k] = arr

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out)
    print(f"[nat-scores] Extracted & verified 3,000 nat_inrange 5-fold SOTA scores -> {out_npz}", flush=True)
    return nat_msha, 3000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes-dir", type=Path, default=ROUND2_DIR / "lockbox_v44_regimes")
    ap.add_argument("--out-dir", type=Path, default=ROUND2_DIR / "lockbox_v44_unseen_gen")
    ap.add_argument("--mmseqs-bin", type=str, default=str(ROUND2_DIR / ".natural_build/bin_x86_64/mmseqs/bin/mmseqs"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--target-families", type=int, default=320)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reg_spec = json.loads((args.regimes_dir / "preregistered_spec.json").read_text())

    # 1. Extract verified precomputed nat_inrange 5-fold SOTA scores
    nat_npz = args.out_dir / "nat_inrange_sota_5fold.npz"
    nat_msha, n_nat = extract_verified_nat_inrange_scores(args.regimes_dir, nat_npz)

    # 2. Build 320 strictly held-out <25%-ID Swiss-Prot families for ProFam-1
    fam_json = args.out_dir / "profam_families_lt25.json"
    if fam_json.is_file():
        fams = json.loads(fam_json.read_text())
        print(f"[profam-build] Reusing existing {len(fams)} families in {fam_json}", flush=True)
    else:
        fams = build_profam_families(
            sprot_nonviral=ROUND2_DIR / ".natural_build/sprot_nonviral_50_500.fasta",
            v4_tsv=ROUND2_DIR / "v4_split/v4_sequences.tsv",
            nat_inrange_fa=args.regimes_dir / "nat_inrange_50_500.fasta",
            viral_sprot_fa=ROUND2_DIR / ".natural_build/viral_ref_sprot_clean.fasta",
            mmseqs_bin=args.mmseqs_bin,
            threads=args.threads,
            target_families=args.target_families,
        )
        fam_json.write_text(json.dumps(fams, indent=2))

    # 3. Freeze pre-registered spec for Option-1 Unseen-Generator Lockbox
    cells = [
        {"cell": "boltzgen_denovo", "model": "boltzgen/boltzgen-1 (diverse+ifold)", "paradigm": "all_atom_codiffusion_pairformer_if", "conditioning": "uncond_denovo_60_350", "len_range": [60, 350]},
        {"cell": "soluble_mpnn", "model": "dauparas/LigandMPNN (solublempnn_v_48_020)", "paradigm": "soluble_inverse_folding", "conditioning": "afdb_struct_T0.2", "len_range": [80, 480]},
        {"cell": "ligand_mpnn", "model": "dauparas/LigandMPNN (ligandmpnn_v_32_010_25)", "paradigm": "all_atom_inverse_folding", "conditioning": "afdb_struct_T0.2", "len_range": [80, 480]},
        {"cell": "frame2seq", "model": "dakpinaroglu/Frame2seq", "paradigm": "oneshot_invariant_mlm_if", "conditioning": "afdb_struct_T0.5", "len_range": [80, 480]},
        {"cell": "prostt5_invfold", "model": "Rostlab/ProstT5", "paradigm": "t5_seq2seq_3di_to_aa", "conditioning": "afdb_foldseek_3di_T1.2", "len_range": [80, 480]},
        {"cell": "proteinglm_3b_clm", "model": "proteinglm/proteinglm-3b-clm", "paradigm": "glm_3b_autoregressive", "conditioning": "uncond_T0.95_p0.95", "len_range": [50, 500]},
        {"cell": "profam_1_homolog", "model": "judewells/ProFam-1", "paradigm": "llama_family_lm_homolog", "conditioning": "heldout_lt25_sprot_families", "len_range": [50, 500]},
        {"cell": "progen3_3b", "model": "Profluent-Bio/progen3-3b", "paradigm": "moe_3b_autoregressive_self_family", "conditioning": "uncond_T1.0_p0.95", "len_range": [50, 500]},
    ]

    spec = {
        "spec_version": "lockbox_v44_unseen_gen_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v44_split_sha256": reg_spec["v44_split_sha256"],
        "evaluation_views": [
            "raw_nonviral_dedup (all valid non-viral generated sequences; zero <25%-ID survivorship bias)",
            "clean_lt25 (strict <25%-ID to all 107,331 v4.4 sequences; zero remote-homolog overlap)",
        ],
        "frozen_ensembles": {"sota_5way_z": reg_spec["frozen_ensembles"]["sota_5way_z"]},
        "frozen_v44_oof_thresholds": {
            k: reg_spec["frozen_v44_oof_thresholds"][k]
            for k in ("esm2_3b_fr_z", "esm2_3b_lora4_z", "esmc_600m_fr_z", "esmc_600m_lora8_z", "progen3_3b_fr_z", "sota_5way_z")
        },
        "natural_controls": reg_spec["natural_controls"]["nat_inrange_50_500"],
        "nat_inrange_manifest_sha256": nat_msha,
        "target_n_per_cell": 300,
        "unseen_generators": cells,
        "input_sha256": {
            "nat_inrange_sota_5fold.npz": sha256_file(nat_npz),
            "profam_families_lt25.json": sha256_file(fam_json),
            "regimes_ref/nat_inrange_50_500.fasta": sha256_file(args.regimes_dir / "nat_inrange_50_500.fasta"),
            "regimes_ref/afdb_templates_inrange.json": sha256_file(args.regimes_dir / "afdb_templates_inrange.json"),
            "regimes_ref/lockbox_afdb_pdbs.tar.gz": sha256_file(args.regimes_dir / "lockbox_afdb_pdbs.tar.gz"),
            "regimes_ref/lockbox_ql_pmf_inrange.json": sha256_file(args.regimes_dir / "lockbox_ql_pmf_inrange.json"),
        },
    }
    (args.out_dir / "preregistered_spec.json").write_text(json.dumps(spec, indent=2) + "\n")

    readme = """# ProteinLens v4.4 Option-1 Unseen-Generator Lockbox

## Purpose & Pre-Registration
Prospective zero-shot evaluation of our frozen **5-Way SOTA (`0.7972` 5-fold CV)** across **8 high-impact, open-weight unseen protein generators** (zero overlap with all 31 `v4.4` training cells), spanning 6 distinct generative paradigms:
1. `boltzgen_denovo` (`boltzgen/boltzgen-1`: MIT all-atom co-diffusion + BoltzIF Pairformer inverse folding)
2. `soluble_mpnn` (`dauparas/LigandMPNN` `solublempnn_v_48_020`: Baker Lab *Nature Methods* 2025 wet-lab standard)
3. `ligand_mpnn` (`dauparas/LigandMPNN` `ligandmpnn_v_32_010_25`: all-atom context-aware inverse folding)
4. `frame2seq` (`dakpinaroglu/Frame2seq`: Kortemme Lab one-shot invariant-point MLM inverse folding)
5. `prostt5_invfold` (`Rostlab/ProstT5`: bilingual T5 encoder-decoder translating Foldseek 3Di -> AA)
6. `proteinglm_3b_clm` (`proteinglm/proteinglm-3b-clm`: Tsinghua/BioMap *Nature Methods* 2025 3B GLM-AR)
7. `profam_1_homolog` (`judewells/ProFam-1`: Basecamp Research 2025 Llama family LM on 320 held-out `<25%`-ID Swiss-Prot families)
8. `progen3_3b` (`Profluent-Bio/progen3-3b`: 4x unseen scale + self-family stress test vs our `ProGen3-3B` detector arm)

## Dual Reporting (Zero Hidden Survivorship Bias)
Every generator is evaluated against the sealed `3,000` `<25%`-ID natural controls (`nat_inrange_50_500.fasta`) under **both**:
- **`RAW_NONVIRAL`:** all valid non-viral generated sequences (exact-deduped; measures true unfiltered generator detectability without `<25%`-ID survivorship bias)
- **`CLEAN_LT25`:** strictly `<25%`-ID to all `107,331` `v4.4` sequences (zero remote-homolog overlap with training)
"""
    (args.out_dir / "README.md").write_text(readme)
    print(f"[DONE] Sealed Option-1 inputs & preregistered_spec.json in {args.out_dir} (n_nat={n_nat}, n_fams={len(fams)})", flush=True)


if __name__ == "__main__":
    main()
