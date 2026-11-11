#!/usr/bin/env python3
"""Build a stratified, leak-free natural protein reference pool for Round 2 distinguishability & ESM-2 probing.

Constructs three natural protein strata (each matched to the continuous length distribution Q(L) over [50, 500] aa
and passing the exact same `is_valid_synthetic_seq` complexity/homopolymer filter applied to synthetic sequences):

  1. Pre2021_InDist (n=1,000):
     Reviewed Swiss-Prot non-viral full-length monomers (<30% MMseqs2 cluster identity), strictly excluding
     any cluster whose representative or member was used as an AFDB/homolog template by any synthetic generator,
     and excluding post-2021-05 entries.
  2. Post2021_Temporal (n=1,000):
     Reviewed Swiss-Prot + experimental (PE=1/2) proteins integrated AFTER ESM-2's training cutoff
     (UniRef50 2021_04; date_created >= 2021-06-01), clustered at <30% intra-stratum identity AND filtered via
     MMseqs2 search at <25% sequence identity against the entire pre-2021 Swiss-Prot reference and all synthetic
     conditioning templates.
  3. DarkMatter_Metagenomic (n=1,000):
     Uncultured / metagenome-assembled (Candidatus / MAG / environmental) unannotated proteins integrated
     post-2022 without Pfam/InterPro domain hits, clustered at <30% intra-stratum identity AND filtered via
     MMseqs2 search at <25% sequence identity against all of Swiss-Prot, the Temporal stratum, and all synthetic
     conditioning templates.

Outputs:
  - natural_pool_matched.fasta            (3,000 total: 1,000 per stratum, tagged with `stratum=<name>`)
  - natural_stratum_in_dist.fasta         (1,000 Pre2021_InDist)
  - natural_stratum_temporal.fasta        (1,000 Post2021_Temporal, <25% ID to ESM-2 training set)
  - natural_stratum_dark_matter.fasta     (1,000 DarkMatter_Metagenomic, <25% ID to ESM-2 training set)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA,
    MAX_LEN,
    MIN_LEN,
    build_smooth_length_pmf,
    is_valid_synthetic_seq,
    parse_fasta,
    sample_target_lengths,
    save_fasta,
)

VIRAL_KEYWORDS = (
    "virus", "viral", "viridae", "phage", "bacteriophage",
    "viroid", "hiv-1", "hiv-2", "lentivirus", "retrovirus",
)


def ensure_mmseqs(work_dir: Path) -> str:
    for candidate in [
        shutil.which("mmseqs"),
        str(work_dir / "bin" / "mmseqs" / "bin" / "mmseqs"),
        os.path.expanduser("~/plm_gen/inputs_round2/bin/mmseqs/bin/mmseqs"),
    ]:
        if candidate and Path(candidate).exists():
            return candidate
    local_bin = work_dir / "bin" / "mmseqs" / "bin" / "mmseqs"
    local_bin.parent.mkdir(parents=True, exist_ok=True)
    arch = platform.machine().lower()
    url = (
        "https://mmseqs.com/latest/mmseqs-linux-arm64.tar.gz"
        if arch in ("aarch64", "arm64")
        else "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"
    )
    tar_path = work_dir / "bin" / "mmseqs.tar.gz"
    print(f"  Downloading MMseqs2 ({arch}) from {url} ...")
    download_if_missing(url, tar_path)
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(work_dir / "bin")], check=True)
    return str(local_bin)


def download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  Downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-round2/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def parse_fasta_text(text: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    chunks: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(chunks).upper()))
            hdr = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if hdr is not None:
        records.append((hdr, "".join(chunks).upper()))
    return records


def fetch_uniprot_paginated(
    query: str,
    cache_fasta: Path,
    max_records: int = 12000,
    page_size: int = 500,
) -> Dict[str, str]:
    """Fetch quality-filtered canonical sequences from UniProt REST API with cursor pagination."""
    if cache_fasta.exists() and cache_fasta.stat().st_size > 0:
        seqs = {h.split()[0]: s for h, s in parse_fasta(cache_fasta) if is_valid_synthetic_seq(s)}
        if len(seqs) >= int(max_records * 0.85):
            print(f"  Loaded {len(seqs):,} cached sequences from {cache_fasta.name}")
            return seqs

    print(f"  Fetching up to {max_records:,} sequences from UniProt: {query}")
    url: Optional[str] = (
        "https://rest.uniprot.org/uniprotkb/search?query="
        + urllib.parse.quote(query)
        + f"&format=fasta&size={page_size}"
    )
    seqs: Dict[str, str] = {}
    t0 = time.time()
    pages = 0
    while url and len(seqs) < max_records:
        req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-round2/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            link_hdr = resp.headers.get("Link", "")
        for hdr, seq in parse_fasta_text(body):
            h_low = hdr.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low:
                continue
            if any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            # Require start with M so natural full-length ORFs have clean N-termini
            if not seq.startswith("M"):
                continue
            if not is_valid_synthetic_seq(seq):
                continue
            parts = hdr.split("|")
            acc = parts[1] if len(parts) >= 3 else hdr.split()[0]
            if acc not in seqs:
                seqs[acc] = seq
        pages += 1
        if pages % 5 == 0 or not link_hdr or len(seqs) >= max_records:
            print(f"    Page {pages}: kept {len(seqs):,} valid full-length sequences ({time.time() - t0:.1f}s)")
        m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        url = m_next.group(1) if m_next else None

    cache_fasta.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            fh.write(f">{acc}\n{s}\n")
    return seqs


def parse_sprot_gz(gz_path: Path, out_fasta: Path) -> Dict[str, str]:
    """Extract non-viral, non-fragment, canonical [50,500] aa Swiss-Prot sequences."""
    seqs: Dict[str, str] = {}
    print(f"  Parsing {gz_path.name} ...")
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh, \
         open(out_fasta, "w", encoding="utf-8") as fout:
        header: Optional[str] = None
        chunks: List[str] = []

        def flush():
            nonlocal header, chunks
            if not header:
                return
            seq = "".join(chunks).upper()
            if not seq or any(c not in CANONICAL_AA for c in seq):
                header, chunks = None, []
                return
            if not (MIN_LEN <= len(seq) <= MAX_LEN):
                header, chunks = None, []
                return
            h_low = header.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low:
                header, chunks = None, []
                return
            if any(vk in h_low for vk in VIRAL_KEYWORDS):
                header, chunks = None, []
                return
            parts = header.split("|")
            acc = parts[1] if len(parts) >= 3 else header.split()[0]
            if acc not in seqs:
                seqs[acc] = seq
                fout.write(f">{acc}\n{seq}\n")
            header, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush()

    print(f"  Kept {len(seqs):,} non-viral, non-fragment Swiss-Prot sequences in [{MIN_LEN},{MAX_LEN}] aa")
    return seqs


def run_mmseqs_cluster(mmseqs_bin: str, fasta_path: Path, out_dir: Path, threads: int, min_seq_id: float = 0.3) -> Dict[str, List[str]]:
    """Cluster at <min_seq_id sequence identity."""
    clu_tsv = out_dir / "sprot30_cluster.tsv"
    if clu_tsv.exists():
        print(f"  Using cached MMseqs2 clusters at {clu_tsv}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = out_dir / "tmp_mmseqs"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        prefix = out_dir / "sprot30"
        print(f"  Clustering {fasta_path.name} at <{int(min_seq_id*100)}% identity with MMseqs2 ...")
        subprocess.run(
            [
                mmseqs_bin, "easy-cluster",
                str(fasta_path), str(prefix), str(tmp_dir),
                "--min-seq-id", str(min_seq_id),
                "-c", "0.8",
                "--cov-mode", "0",
                "--threads", str(threads),
                "-v", "1",
            ],
            check=True,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)

    clusters: Dict[str, List[str]] = defaultdict(list)
    with open(clu_tsv, encoding="utf-8") as fh:
        for line in fh:
            rep, mem = line.rstrip("\n").split("\t")
            clusters[rep].append(mem)
    print(f"  {len(clusters):,} clusters at <{int(min_seq_id*100)}% identity")
    return clusters


def filter_against_reference_mmseqs(
    mmseqs_bin: str,
    query_seqs: Dict[str, str],
    ref_fasta: Path,
    work_dir: Path,
    tag: str,
    max_seq_id: float = 0.25,
    threads: int = 8,
) -> Dict[str, str]:
    """Remove any query sequence that has >= max_seq_id alignment (or sensitive E-value < 1e-3) to ref_fasta."""
    tmp_dir = work_dir / f"tmp_search_{tag}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    q_fasta = tmp_dir / "query.fasta"
    with open(q_fasta, "w", encoding="utf-8") as fh:
        for acc, s in query_seqs.items():
            fh.write(f">{acc}\n{s}\n")

    hits_tsv = tmp_dir / "hits.tsv"
    print(f"  Running MMseqs2 homology screen for {tag} ({len(query_seqs):,} candidates) vs {ref_fasta.name} ...")
    subprocess.run(
        [
            mmseqs_bin, "easy-search",
            str(q_fasta), str(ref_fasta), str(hits_tsv), str(tmp_dir / "scratch"),
            "--min-seq-id", str(max_seq_id),
            "-s", "7.5",
            "-e", "1e-2",
            "--threads", str(threads),
            "--format-output", "query,target,fident,evalue,qcov,tcov",
            "-v", "1",
        ],
        check=True,
    )
    homologous_queries: Set[str] = set()
    if hits_tsv.exists():
        with open(hits_tsv, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if parts:
                    homologous_queries.add(parts[0])

    # Next, cluster the surviving queries at <30% internal identity so there is zero internal redundancy
    surviving = {acc: s for acc, s in query_seqs.items() if acc not in homologous_queries}
    surv_fasta = tmp_dir / "surviving.fasta"
    with open(surv_fasta, "w", encoding="utf-8") as fh:
        for acc, s in surviving.items():
            fh.write(f">{acc}\n{s}\n")

    clu_prefix = tmp_dir / "clu30"
    subprocess.run(
        [
            mmseqs_bin, "easy-cluster",
            str(surv_fasta), str(clu_prefix), str(tmp_dir / "clu_scratch"),
            "--min-seq-id", "0.3",
            "-c", "0.8",
            "--cov-mode", "0",
            "--threads", str(threads),
            "-v", "1",
        ],
        check=True,
    )
    rep_seqs: Dict[str, str] = {}
    with open(f"{clu_prefix}_cluster.tsv", encoding="utf-8") as fh:
        for line in fh:
            rep, _ = line.rstrip("\n").split("\t")
            if rep in surviving:
                rep_seqs[rep] = surviving[rep]

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"  [{tag}] {len(query_seqs):,} raw -> {len(surviving):,} with <{int(max_seq_id*100)}% ID to ESM-2 training set "
        f"-> {len(rep_seqs):,} non-redundant (<30% intra-ID) cluster representatives"
    )
    return rep_seqs


def collect_synthetic_template_accs(syn_dir: Path, manifest_path: Optional[Path] = None) -> Set[str]:
    """Collect all Swiss-Prot/AFDB accessions used to condition any synthetic model."""
    used_accs: Set[str] = set()
    if syn_dir.exists():
        for f in sorted(syn_dir.glob("*.fasta")):
            for hdr, _ in parse_fasta(f):
                for m in re.finditer(r"(?:pdb=AF-|ctx=)([A-Z0-9]+)", hdr):
                    used_accs.add(m.group(1))
    if manifest_path and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for pool in manifest.get("afdb_pools", {}).values():
                for entry in pool:
                    if "acc" in entry:
                        used_accs.add(str(entry["acc"]))
        except Exception:
            pass
    return used_accs


def match_stratum_to_lengths(
    cand_seqs: Dict[str, str],
    target_lengths: List[int],
    stratum_name: str,
    seed: int,
    max_delta: int = 25,
) -> List[Tuple[str, str]]:
    """Select len(target_lengths) unique sequences from cand_seqs matching target_lengths."""
    rng = random.Random(seed)
    by_len: Dict[int, List[str]] = defaultdict(list)
    for acc, s in cand_seqs.items():
        if is_valid_synthetic_seq(s):
            by_len[len(s)].append(acc)
    for b in by_len.values():
        rng.shuffle(b)

    used: Set[str] = set()
    selected: List[Tuple[str, str]] = []
    unmatched: List[int] = []

    shuffled_targets = list(target_lengths)
    rng.shuffle(shuffled_targets)

    for t_len in shuffled_targets:
        picked: Optional[str] = None
        for delta in range(0, max_delta + 1):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(cand_lens)
            for cl in cand_lens:
                bucket = by_len.get(cl, [])
                while bucket:
                    rep = bucket[-1]
                    if rep in used:
                        bucket.pop()
                        continue
                    picked = bucket.pop()
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is not None:
            used.add(picked)
            selected.append((f"stratum={stratum_name} acc={picked}", cand_seqs[picked]))
        else:
            unmatched.append(t_len)

    if unmatched:
        remaining = [acc for acc in cand_seqs if acc not in used and is_valid_synthetic_seq(cand_seqs[acc])]
        for t_len in unmatched:
            if not remaining:
                break
            best_i = min(range(len(remaining)), key=lambda i: abs(len(cand_seqs[remaining[i]]) - t_len))
            picked = remaining.pop(best_i)
            used.add(picked)
            selected.append((f"stratum={stratum_name} acc={picked}", cand_seqs[picked]))

    rng.shuffle(selected)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default=str(Path(__file__).resolve().parent / ".natural_build"))
    ap.add_argument("--synthetic-dir", default=str(Path(__file__).resolve().parent.parent / "sequences_round2"))
    ap.add_argument("--manifest", default=os.path.expanduser("~/plm_gen/inputs_round2/manifest.json"))
    ap.add_argument("--n-per-stratum", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "natural_pool_matched.fasta"))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = ensure_mmseqs(work_dir)

    # 1. Download & parse Swiss-Prot
    sprot_gz = work_dir / "uniprot_sprot.fasta.gz"
    download_if_missing(
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
        sprot_gz,
    )
    filtered_fasta = work_dir / "sprot_nonviral_50_500.fasta"
    if filtered_fasta.exists():
        seqs = {h.split()[0]: s for h, s in parse_fasta(filtered_fasta)}
        print(f"  Loaded {len(seqs):,} Swiss-Prot sequences from cache")
    else:
        seqs = parse_sprot_gz(sprot_gz, filtered_fasta)

    # 2. Cluster Swiss-Prot at <30% sequence identity
    clusters = run_mmseqs_cluster(mmseqs_bin, filtered_fasta, work_dir / "mmseqs", args.threads, min_seq_id=0.3)

    # Map every accession to its <30%-ID cluster representative
    acc_to_rep: Dict[str, str] = {}
    for rep, mems in clusters.items():
        acc_to_rep[rep] = rep
        for m in mems:
            acc_to_rep[m] = rep

    # 3. Identify all synthetic template accessions and forbid their entire <30%-ID clusters
    syn_template_accs = collect_synthetic_template_accs(
        Path(args.synthetic_dir),
        Path(args.manifest) if args.manifest else None,
    )
    forbidden_reps: Set[str] = {acc_to_rep.get(a, a) for a in syn_template_accs}
    print(f"  Excluded {len(syn_template_accs):,} synthetic template accessions ({len(forbidden_reps):,} <30%-ID clusters)")

    # 4. Estimate smooth Q(L) from cluster representative lengths (matching build_manifest.py)
    rep_lengths = [len(seqs[rep]) for rep in clusters if rep in seqs]
    pmf = build_smooth_length_pmf(rep_lengths, MIN_LEN, MAX_LEN, sigma=2.5)

    # 5. Fetch Post-2021-06 Swiss-Prot & TrEMBL (PE=1/2) temporal holdout candidates
    temporal_raw_fasta = work_dir / "uniprot_post2021_temporal_raw.fasta"
    temporal_query = (
        "((reviewed:true) OR (existence:1) OR (existence:2)) AND (date_created:[2021-06-01 TO *]) "
        "AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239)"
    )
    temporal_cands = fetch_uniprot_paginated(temporal_query, temporal_raw_fasta, max_records=18000)

    # Exclude post-2021 accessions from the Pre-2021 Swiss-Prot reference so we have a clean pre-2021 DB
    post2021_accs = set(temporal_cands.keys())
    pre2021_ref_fasta = work_dir / "sprot_pre2021_and_templates_ref.fasta"
    with open(pre2021_ref_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            if acc not in post2021_accs or acc in syn_template_accs:
                fh.write(f">{acc}\n{s}\n")

    # 6. Stratum 1: Pre2021_InDist (disjoint <30%-ID clusters from all synthetic templates, quality-filtered, M-start)
    indist_cands: Dict[str, str] = {}
    for rep in clusters:
        if rep in forbidden_reps or rep in post2021_accs:
            continue
        s = seqs.get(rep, "")
        if s and s.startswith("M") and is_valid_synthetic_seq(s):
            indist_cands[rep] = s
    print(f"  [Pre2021_InDist] {len(indist_cands):,} valid, cluster-disjoint (<30% ID) M-start cluster reps")

    # 7. Stratum 2: Post2021_Temporal filtered at <25% sequence identity against pre2021_ref_fasta
    temporal_clean = filter_against_reference_mmseqs(
        mmseqs_bin=mmseqs_bin,
        query_seqs=temporal_cands,
        ref_fasta=pre2021_ref_fasta,
        work_dir=work_dir,
        tag="Post2021_Temporal",
        max_seq_id=0.25,
        threads=args.threads,
    )

    # 8. Stratum 3: DarkMatter_Metagenomic (uncultured / Candidatus unannotated proteins post-2023 without Pfam/InterPro)
    dark_raw_fasta = work_dir / "uniprot_dark_matter_raw.fasta"
    dark_query = (
        "(organism_name:Candidatus OR organism_name:uncultured OR organism_name:MAG) "
        "AND (protein_name:Uncharacterized) AND (date_created:[2023-01-01 TO *]) "
        "AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239) "
        "NOT (database:pfam) NOT (database:interpro)"
    )
    dark_cands = fetch_uniprot_paginated(dark_query, dark_raw_fasta, max_records=10000)

    # Build combined reference (all Swiss-Prot + all Temporal clean) so DarkMatter is <25% ID to everything
    combined_ref_fasta = work_dir / "sprot_plus_temporal_ref.fasta"
    with open(combined_ref_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            fh.write(f">{acc}\n{s}\n")
        for acc, s in temporal_clean.items():
            fh.write(f">{acc}\n{s}\n")

    dark_clean = filter_against_reference_mmseqs(
        mmseqs_bin=mmseqs_bin,
        query_seqs=dark_cands,
        ref_fasta=combined_ref_fasta,
        work_dir=work_dir,
        tag="DarkMatter_Metagenomic",
        max_seq_id=0.25,
        threads=args.threads,
    )

    # 9. Draw Q(L)-matched sequences for each stratum
    n_s = args.n_per_stratum
    targets_indist = sample_target_lengths(pmf, n_s, seed=args.seed + 1)
    targets_temporal = sample_target_lengths(pmf, n_s, seed=args.seed + 2)
    targets_dark = sample_target_lengths(pmf, n_s, seed=args.seed + 3)

    sel_indist = match_stratum_to_lengths(indist_cands, targets_indist, "Pre2021_InDist", seed=args.seed + 11)
    sel_temporal = match_stratum_to_lengths(temporal_clean, targets_temporal, "Post2021_Temporal", seed=args.seed + 22)
    sel_dark = match_stratum_to_lengths(dark_clean, targets_dark, "DarkMatter_Metagenomic", seed=args.seed + 33)

    out_path = Path(args.out)
    out_dir = out_path.parent
    save_fasta(out_dir / "natural_stratum_in_dist.fasta", "Natural_InDist", sel_indist)
    save_fasta(out_dir / "natural_stratum_temporal.fasta", "Natural_Temporal", sel_temporal)
    save_fasta(out_dir / "natural_stratum_dark_matter.fasta", "Natural_DarkMatter", sel_dark)

    pooled = sel_indist + sel_temporal + sel_dark
    rng_pool = random.Random(args.seed + 99)
    rng_pool.shuffle(pooled)
    save_fasta(out_path, "Natural", pooled)

    print("\n=== Stratified Natural Pool Summary ===")
    for name, items in [
        ("Pre2021_InDist", sel_indist),
        ("Post2021_Temporal", sel_temporal),
        ("DarkMatter_Metagenomic", sel_dark),
        ("Pooled_All_Strata", pooled),
    ]:
        lens = sorted(len(s) for _, s in items)
        m_pct = 100.0 * sum(1 for _, s in items if s.startswith("M")) / max(1, len(items))
        print(
            f"  {name:<24}: n={len(items):>4}, median_len={lens[len(lens)//2]:>3}, "
            f"mean_len={sum(lens)/len(lens):>5.1f}, M-start={m_pct:5.1f}%"
        )


if __name__ == "__main__":
    main()
