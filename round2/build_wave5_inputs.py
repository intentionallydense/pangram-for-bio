#!/usr/bin/env python3
"""Build strictly disjoint Wave-5 conditioning input files in round2/inputs_cache/wave5/.

Ensures Wave-5 homolog-conditioned generators (PoET-2, Dayhoff-3B, ProtMamba)
and structure/EC-conditioned generators never reuse clusters, accessions,
backbones, or ECs from Waves 1-4 and have 0% (<25% sequence identity) homology
overlap with round2/natural_strata_9k.fasta.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
import random

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA, parse_fasta, sample_target_lengths

REPO_ROOT = Path(__file__).resolve().parent.parent
ROUND2_DIR = Path(__file__).resolve().parent
INPUTS_CACHE = ROUND2_DIR / "inputs_cache"
WAVE5_DIR = INPUTS_CACHE / "wave5"

SPROT_FASTA = INPUTS_CACHE / "sprot_nonviral_50_500.fasta"
CLUSTER_TSV = ROUND2_DIR / ".natural_build" / "mmseqs" / "sprot30_cluster.tsv"
NAT_STRATA_9K = ROUND2_DIR / "natural_strata_9k.fasta"
NAT_STRATA_COMBINED = ROUND2_DIR / "natural_strata_combined.fasta"
NAT_DISJOINT = INPUTS_CACHE / "Natural_SwissProt_Disjoint.fasta"
PROTMAMBA_JSON = INPUTS_CACHE / "protmamba_clusters.json"
MANIFEST_JSON = INPUTS_CACHE / "manifest.json"

WAVE_FASTA_DIRS = [
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4",
    ROUND2_DIR / "sequences_pilot",
]

WAVE5_SPECS = [
    ("poet2_w5", 202651, WAVE5_DIR / "clusters_poet2_w5.json"),
    ("dayhoff_w5", 202652, WAVE5_DIR / "clusters_dayhoff_w5.json"),
    ("protmamba_w5", 202653, WAVE5_DIR / "clusters_protmamba_w5.json"),
]

MIN_CLEAN_CLUSTERS = 4050
TARGET_PER_MODEL = 1300
MIN_PER_MODEL_FALLBACK = 1150
MAX_FIDENT = 0.25


def find_mmseqs_bin() -> str:
    """Locate the local MMseqs2 binary."""
    candidates = [
        ROUND2_DIR / ".natural_build" / "bin_x86_64" / "mmseqs" / "bin" / "mmseqs",
        INPUTS_CACHE / "bin" / "mmseqs" / "bin" / "mmseqs",
    ]
    for path in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return str(path)
    which_bin = shutil.which("mmseqs")
    if which_bin:
        return which_bin
    raise FileNotFoundError("Could not find mmseqs binary in expected local paths or PATH.")


def load_sprot_seqs(path: Path) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Load Swiss-Prot non-viral sequences and build sequence -> accessions index."""
    sprot_seqs: Dict[str, str] = {}
    seq_to_accs: Dict[str, List[str]] = defaultdict(list)
    for hdr, seq in parse_fasta(path):
        tok = hdr.split()[0]
        acc = tok.split("|")[1] if "|" in tok and len(tok.split("|")) >= 2 else tok
        sprot_seqs[acc] = seq
        seq_to_accs[seq].append(acc)
    return sprot_seqs, seq_to_accs


def load_clusters(tsv_path: Path) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Load <30%-ID clusters (rep -> [members]) and member -> rep map."""
    clusters: Dict[str, List[str]] = defaultdict(list)
    mem_to_rep: Dict[str, str] = {}
    with open(tsv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rep, mem = line.split("\t")[:2]
            clusters[rep].append(mem)
            mem_to_rep[mem] = rep
    return clusters, mem_to_rep


def extract_regex_tokens(fasta_path: Path, keys: Iterable[str]) -> Dict[str, List[str]]:
    """Extract all `key=<val>` token values from FASTA headers in a file."""
    found: Dict[str, List[str]] = {k: [] for k in keys}
    patterns = {k: re.compile(rf"(?:^|\s){re.escape(k)}=(\S+)") for k in keys}
    with open(fasta_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            hdr = line[1:].strip()
            for k, pat in patterns.items():
                for m in pat.findall(hdr):
                    found[k].append(m)
    return found


def collect_excluded_accessions(seq_to_accs: Dict[str, List[str]]) -> Set[str]:
    """Collect all excluded accessions across natural strata, manifests, and prior waves."""
    excluded: Set[str] = set()

    # 1. natural_strata_9k.fasta and natural_strata_combined.fasta: acc=<X> and |-delimited tokens
    for nat_path in (NAT_STRATA_9K, NAT_STRATA_COMBINED):
        with open(nat_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith(">"):
                    continue
                hdr = line[1:].strip()
                for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
                    excluded.add(m)
                for tok in hdr.split():
                    if "|" in tok:
                        for part in tok.split("|"):
                            if part:
                                excluded.add(part)

    # 2. Natural_SwissProt_Disjoint.fasta: acc=<X>
    for acc in extract_regex_tokens(NAT_DISJOINT, ["acc"])["acc"]:
        excluded.add(acc)

    # 3. protmamba_clusters.json: cluster_id and any homolog matching a seq in sprot_seqs
    with open(PROTMAMBA_JSON, "r", encoding="utf-8") as fh:
        pm_data = json.load(fh)
    for entry in pm_data:
        cid = entry.get("cluster_id")
        if cid:
            excluded.add(str(cid))
        for hom_seq in entry.get("homologs", []):
            for acc in seq_to_accs.get(hom_seq, []):
                excluded.add(acc)

    # 4. manifest.json: afdb_pools entry acc values
    with open(MANIFEST_JSON, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    for pool in manifest.get("afdb_pools", {}).values():
        for entry in pool:
            acc = entry.get("acc")
            if acc:
                excluded.add(str(acc))

    # 5. All *.fasta headers in waves 1-4 and pilot: ctx=<X>, pdb=AF-<X>, pdb=<X>, src=<X>
    for fdir in WAVE_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fasta_path in sorted(fdir.glob("*.fasta")):
            toks = extract_regex_tokens(fasta_path, ["ctx", "pdb", "src"])
            for val in toks["ctx"] + toks["src"]:
                excluded.add(val)
            for val in toks["pdb"]:
                excluded.add(val)
                if val.startswith("AF-"):
                    excluded.add(val[3:])

    return excluded


def select_diverse_homologs(
    member_accs: List[str],
    seqs: Dict[str, str],
    max_homologs: int = 10,
) -> List[str]:
    """Filter cluster members to diverse (<85% 5-mer Jaccard) canonical homologs."""
    valid = [
        seqs[a]
        for a in member_accs
        if a in seqs and all(c in CANONICAL_AA for c in seqs[a])
    ]
    valid.sort(key=len)
    chosen: List[str] = []
    chosen_kmers: List[Set[str]] = []
    for s in valid:
        ks = {s[i : i + 5] for i in range(len(s) - 4)}
        if not ks:
            continue
        too_close = False
        for prev_ks in chosen_kmers:
            inter = len(ks & prev_ks)
            union = len(ks | prev_ks)
            if union > 0 and inter / union > 0.85:
                too_close = True
                break
        if not too_close:
            chosen.append(s)
            chosen_kmers.append(ks)
            if len(chosen) >= max_homologs:
                break
    return chosen


def find_homolog_hits_against_natural(
    candidates: Dict[str, List[str]],
    mmseqs_bin: str,
    target_fasta: Path,
    tmp_root: Path,
    max_fident: float = MAX_FIDENT,
    threads: int = 16,
) -> Tuple[Set[str], Set[str]]:
    """Run MMseqs2 easy-search on all candidate homologs vs natural_strata_9k.fasta.

    Returns (clusters_with_ge_threshold_hit, clusters_with_any_e1e2_hit).
    """
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    query_fasta = tmp_root / "candidate_homologs.fasta"
    result_tsv = tmp_root / "hits.tsv"
    mmseqs_tmp = tmp_root / "mmseqs_scratch"
    mmseqs_tmp.mkdir(parents=True, exist_ok=True)

    qid_to_rep: Dict[str, str] = {}
    try:
        with open(query_fasta, "w", encoding="utf-8") as fh:
            idx = 0
            for rep, homs in candidates.items():
                for seq in homs:
                    idx += 1
                    qid = f"q{idx}"
                    qid_to_rep[qid] = rep
                    fh.write(f">{qid}\n{seq}\n")

        cmd = [
            mmseqs_bin,
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(result_tsv),
            str(mmseqs_tmp),
            "-s",
            "6.0",
            "-e",
            "1e-2",
            "--format-output",
            "query,target,fident",
            "--threads",
            str(threads),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        ge_thresh_reps: Set[str] = set()
        any_hit_reps: Set[str] = set()
        if result_tsv.exists():
            with open(result_tsv, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    qid, _, fident_str = parts[:3]
                    rep = qid_to_rep.get(qid)
                    if rep is None:
                        continue
                    any_hit_reps.add(rep)
                    val = float(fident_str)
                    fid = val / 100.0 if val > 1.0 else val
                    if fid >= max_fident:
                        ge_thresh_reps.add(rep)
        return ge_thresh_reps, any_hit_reps
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def allocate_disjoint_q_matched_pools(
    clean_clusters: Dict[str, List[str]],
    pmf: Dict[int, float],
    specs: List[Tuple[str, int, Path]],
    n_each: int,
) -> Dict[str, List[Dict[str, object]]]:
    """Allocate 3 strictly disjoint Q(L)-matched cluster lists using round-robin draws."""
    by_len: Dict[int, List[Tuple[str, List[str]]]] = defaultdict(list)
    for rep, diverse in clean_clusters.items():
        med_l = sorted(len(x) for x in diverse)[len(diverse) // 2]
        by_len[med_l].append((rep, diverse))

    rng_global = random.Random(202650)
    for bucket in by_len.values():
        rng_global.shuffle(bucket)

    target_lengths: Dict[str, List[int]] = {}
    rngs: Dict[str, random.Random] = {}
    allocated: Dict[str, List[Dict[str, object]]] = {}
    for name, seed, _ in specs:
        target_lengths[name] = sample_target_lengths(pmf, n_each, seed=seed)
        rngs[name] = random.Random(seed + 77)
        allocated[name] = []

    used_reps: Set[str] = set()
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1

    # Interleave slot-by-slot so all 3 models experience identical length-pool density.
    for i in range(n_each):
        for name, _, _ in specs:
            t_len = target_lengths[name][i]
            rng = rngs[name]
            picked: Optional[Tuple[str, List[str]]] = None
            for delta in range(0, max_delta):
                cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(cand_lens)
                for cl in cand_lens:
                    bucket = by_len.get(cl, [])
                    while bucket:
                        rep, homs = bucket[-1]
                        if rep in used_reps:
                            bucket.pop()
                            continue
                        picked = bucket.pop()
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is None:
                raise RuntimeError(f"[{name}] Exhausted clean clusters at index {i}/{n_each}.")
            rep, homs = picked
            used_reps.add(rep)
            allocated[name].append(
                {
                    "cluster_id": rep,
                    "target_len": t_len,
                    "homologs": homs,
                }
            )

    return allocated


def write_exclude_lists() -> Tuple[int, int]:
    """Write Wave-5 exclusion lists for PoET-2 struct accessions and ZymCTRL ECs."""
    poet2_struct_fasta = REPO_ROOT / "sequences_wave4" / "poet2_struct.fasta"
    poet2_pdbs = extract_regex_tokens(poet2_struct_fasta, ["pdb"])["pdb"]
    poet2_accs = sorted({p[3:] if p.startswith("AF-") else p for p in poet2_pdbs})
    poet2_out = WAVE5_DIR / "exclude_poet2_struct_accs.txt"
    poet2_out.write_text("\n".join(poet2_accs) + "\n", encoding="utf-8")

    ec_set: Set[str] = set()
    for fname in ("zymctrl_fulldist.fasta", "zymctrl_base.fasta"):
        ec_vals = extract_regex_tokens(REPO_ROOT / "sequences_wave3" / fname, ["EC"])["EC"]
        ec_set.update(ec_vals)
    ecs_sorted = sorted(ec_set)
    ec_out = WAVE5_DIR / "exclude_zymctrl_ecs.txt"
    ec_out.write_text("\n".join(ecs_sorted) + "\n", encoding="utf-8")

    return len(poet2_accs), len(ecs_sorted)


def main() -> None:
    WAVE5_DIR.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_bin()
    threads = min(16, os.cpu_count() or 8)
    print(f"[init] Using mmseqs binary: {mmseqs_bin} (threads={threads})")

    sprot_seqs, seq_to_accs = load_sprot_seqs(SPROT_FASTA)
    clusters, mem_to_rep = load_clusters(CLUSTER_TSV)
    print(
        f"[load] Loaded {len(sprot_seqs):,} Swiss-Prot seqs, "
        f"{len(clusters):,} <30%-ID clusters, {len(mem_to_rep):,} member mappings."
    )

    excluded_accs = collect_excluded_accessions(seq_to_accs)
    excluded_reps: Set[str] = set()
    for acc in excluded_accs:
        if acc in mem_to_rep:
            excluded_reps.add(mem_to_rep[acc])
    for rep, mems in clusters.items():
        if rep in excluded_accs or any(m in excluded_accs for m in mems):
            excluded_reps.add(rep)
    print(
        f"[exclude] Collected {len(excluded_accs):,} excluded accessions -> "
        f"{len(excluded_reps):,} excluded cluster reps."
    )

    candidate_clusters: Dict[str, List[str]] = {}
    for rep, mems in clusters.items():
        if rep in excluded_reps or len(mems) < 5 or rep not in sprot_seqs:
            continue
        diverse = select_diverse_homologs(mems, sprot_seqs, max_homologs=10)
        if len(diverse) >= 5:
            candidate_clusters[rep] = diverse
    print(f"[candidates] {len(candidate_clusters):,} unused clusters with >=5 diverse canonical homologs.")

    tmp_mmseqs = WAVE5_DIR / "_tmp_mmseqs"
    ge_thresh_reps, any_hit_reps = find_homolog_hits_against_natural(
        candidate_clusters,
        mmseqs_bin=mmseqs_bin,
        target_fasta=NAT_STRATA_9K,
        tmp_root=tmp_mmseqs,
        max_fident=MAX_FIDENT,
        threads=threads,
    )
    n_if_ge25 = len(candidate_clusters) - len(ge_thresh_reps)
    n_if_any = len(candidate_clusters) - len(any_hit_reps)
    print(
        f"[mmseqs] Hits vs natural_strata_9k.fasta: "
        f"{len(ge_thresh_reps):,} clusters at fident>={MAX_FIDENT} ({n_if_ge25:,} survive); "
        f"{len(any_hit_reps):,} clusters with any -e 1e-2 hit ({n_if_any:,} survive)."
    )

    drop_reps = ge_thresh_reps
    clean_clusters = {
        rep: homs for rep, homs in candidate_clusters.items() if rep not in drop_reps
    }
    print(f"[clean] {len(clean_clusters):,} clean clusters survive (<25% ID to natural_strata_9k.fasta).")
    if len(clean_clusters) < MIN_CLEAN_CLUSTERS:
        raise RuntimeError(
            f"Only {len(clean_clusters)} clean clusters survived; expected at least {MIN_CLEAN_CLUSTERS}."
        )

    with open(MANIFEST_JSON, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}

    n_each = TARGET_PER_MODEL if len(clean_clusters) >= 3 * TARGET_PER_MODEL else len(clean_clusters) // 3
    if n_each < MIN_PER_MODEL_FALLBACK:
        raise RuntimeError(f"Allocated per-model size {n_each} is below {MIN_PER_MODEL_FALLBACK}.")

    allocated = allocate_disjoint_q_matched_pools(clean_clusters, pmf, WAVE5_SPECS, n_each=n_each)

    # Verify zero overlap across the 3 Wave-5 pools and against protmamba_clusters.json
    with open(PROTMAMBA_JSON, "r", encoding="utf-8") as fh:
        pm_wave14_ids = {str(e["cluster_id"]) for e in json.load(fh)}

    seen_ids: Set[str] = set()
    for name, _, out_path in WAVE5_SPECS:
        entries = allocated[name]
        cids = [str(e["cluster_id"]) for e in entries]
        assert len(cids) == len(set(cids)) == n_each, f"Duplicate or wrong count in {name}"
        assert not (seen_ids & set(cids)), f"Overlap between Wave-5 pools in {name}"
        assert not (pm_wave14_ids & set(cids)), f"Overlap with protmamba_clusters.json in {name}"
        seen_ids.update(cids)
        out_path.write_text(json.dumps(entries), encoding="utf-8")
        med_tlen = statistics.median(int(e["target_len"]) for e in entries)
        print(f"[write] {out_path}: {len(entries):,} clusters, median target_len={med_tlen}")

    n_p2_accs, n_ecs = write_exclude_lists()
    print(f"[write] exclude_poet2_struct_accs.txt: {n_p2_accs:,} accessions")
    print(f"[write] exclude_zymctrl_ecs.txt: {n_ecs:,} ECs")

    assert not tmp_mmseqs.exists(), f"Temp directory was not cleaned up: {tmp_mmseqs}"
    print("[DONE] All Wave-5 input files built and verified.")


if __name__ == "__main__":
    main()
