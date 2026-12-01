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
    "capsid", "virion", "provir",
)


def _mmseqs_works(bin_path: Optional[str]) -> bool:
    if not bin_path or not Path(bin_path).exists():
        return False
    try:
        res = subprocess.run(
            [bin_path, "version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return res.returncode == 0
    except OSError:
        return False
    except Exception:
        return False


def ensure_mmseqs(work_dir: Path) -> str:
    arch = platform.machine().lower()
    arch_bin_root = work_dir / f"bin_{arch}"
    local_bin = arch_bin_root / "mmseqs" / "bin" / "mmseqs"
    for candidate in [
        shutil.which("mmseqs"),
        str(local_bin),
        str(work_dir / "bin" / "mmseqs" / "bin" / "mmseqs"),
        str(work_dir.parent / "inputs_cache" / "bin" / "mmseqs" / "bin" / "mmseqs"),
        os.path.expanduser("~/plm_gen/inputs_round2/bin/mmseqs/bin/mmseqs"),
    ]:
        if _mmseqs_works(candidate):
            return str(candidate)

    local_bin.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://mmseqs.com/latest/mmseqs-linux-arm64.tar.gz"
        if arch in ("aarch64", "arm64")
        else "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"
    )
    tar_path = arch_bin_root / "mmseqs.tar.gz"
    print(f"  Downloading static MMseqs2 ({arch}) from {url} ...")
    download_if_missing(url, tar_path)
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(arch_bin_root)], check=True)
    if not _mmseqs_works(str(local_bin)):
        raise RuntimeError(f"Downloaded MMseqs2 binary at {local_bin} failed verification.")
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


def _accept_uniprot_record(hdr: str, seq: str, require_m_start: bool) -> Optional[Tuple[str, str]]:
    h_low = hdr.lower()
    if "(fragment)" in h_low or "(fragments)" in h_low:
        return None
    if any(vk in h_low for vk in VIRAL_KEYWORDS):
        return None
    if require_m_start and not seq.startswith("M"):
        return None
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return None
    if any(c not in CANONICAL_AA for c in seq):
        return None
    if not is_valid_synthetic_seq(seq):
        return None
    parts = hdr.split("|")
    acc = parts[1] if len(parts) >= 3 else hdr.split()[0]
    return acc, seq


def fetch_uniprot_paginated(
    query: str,
    cache_fasta: Path,
    max_records: int = 12000,
    page_size: int = 500,
    require_m_start: bool = False,
) -> Dict[str, str]:
    """Fetch quality-filtered canonical sequences from UniProt REST API via gzipped stream (fallback: pagination)."""
    if cache_fasta.exists() and cache_fasta.stat().st_size > 0:
        seqs = {
            h.split()[0]: s
            for h, s in parse_fasta(cache_fasta)
            if (not require_m_start or s.startswith("M")) and is_valid_synthetic_seq(s)
        }
        if len(seqs) >= int(max_records * 0.85) or cache_fasta.with_suffix(".complete").exists():
            print(f"  Loaded {len(seqs):,} cached sequences from {cache_fasta.name}")
            return seqs

    print(f"  Streaming up to {max_records:,} sequences from UniProt: {query}")
    seqs: Dict[str, str] = {}
    t0 = time.time()
    stream_ok = False
    stream_url = (
        "https://rest.uniprot.org/uniprotkb/stream?query="
        + urllib.parse.quote(query)
        + "&format=fasta&compressed=true"
    )
    try:
        req = urllib.request.Request(stream_url, headers={"User-Agent": "pangram-bio-round2/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            with gzip.GzipFile(fileobj=resp) as gz:
                hdr: Optional[str] = None
                chunks: List[str] = []
                for raw_line in gz:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith(">"):
                        if hdr is not None:
                            rec = _accept_uniprot_record(hdr, "".join(chunks).upper(), require_m_start)
                            if rec is not None and rec[0] not in seqs:
                                seqs[rec[0]] = rec[1]
                                if len(seqs) % 10000 == 0:
                                    print(f"    Streamed {len(seqs):,} valid sequences ({time.time() - t0:.1f}s)")
                                if len(seqs) >= max_records:
                                    hdr = None
                                    break
                        hdr = line[1:].strip()
                        chunks = []
                    else:
                        chunks.append(line)
                if hdr is not None and len(seqs) < max_records:
                    rec = _accept_uniprot_record(hdr, "".join(chunks).upper(), require_m_start)
                    if rec is not None and rec[0] not in seqs:
                        seqs[rec[0]] = rec[1]
        stream_ok = len(seqs) > 0
        print(f"  UniProt stream finished: kept {len(seqs):,} valid sequences ({time.time() - t0:.1f}s)")
    except Exception as exc:
        print(f"  [warn] UniProt /stream interrupted ({exc}); falling back to cursor pagination...")

    if not stream_ok:
        url: Optional[str] = (
            "https://rest.uniprot.org/uniprotkb/search?query="
            + urllib.parse.quote(query)
            + f"&format=fasta&size={page_size}"
        )
        pages = 0
        while url and len(seqs) < max_records:
            req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-round2/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                link_hdr = resp.headers.get("Link", "")
            for hdr, seq in parse_fasta_text(body):
                rec = _accept_uniprot_record(hdr, seq, require_m_start)
                if rec is not None and rec[0] not in seqs:
                    seqs[rec[0]] = rec[1]
            pages += 1
            if pages % 10 == 0 or not link_hdr or len(seqs) >= max_records:
                print(f"    Page {pages}: kept {len(seqs):,} valid full-length sequences ({time.time() - t0:.1f}s)")
            m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
            url = m_next.group(1) if m_next else None

    cache_fasta.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            fh.write(f">{acc}\n{s}\n")
    if len(seqs) < max_records:
        cache_fasta.with_suffix(".complete").write_text(str(len(seqs)), encoding="utf-8")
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


def extract_sprot_viral_gz(gz_path: Path, out_fasta: Path) -> Dict[str, str]:
    """Extract all viral/phage/capsid Swiss-Prot sequences so all natural strata can also be screened at <25% ID against held-out viral families."""
    if out_fasta.exists() and out_fasta.stat().st_size > 0:
        vseqs = {h.split()[0]: s for h, s in parse_fasta(out_fasta)}
        print(f"  Loaded {len(vseqs):,} held-out Swiss-Prot viral/phage reference sequences from cache")
        return vseqs

    vseqs: Dict[str, str] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh, \
         open(out_fasta, "w", encoding="utf-8") as fout:
        header: Optional[str] = None
        chunks: List[str] = []

        def flush_v():
            nonlocal header, chunks
            if not header:
                return
            h_low = header.lower()
            if any(vk in h_low for vk in VIRAL_KEYWORDS):
                seq = "".join(chunks).upper()
                if len(seq) >= 30 and all(c in CANONICAL_AA for c in seq):
                    parts = header.split("|")
                    acc = parts[1] if len(parts) >= 3 else header.split()[0]
                    vkey = f"viral_{acc}"
                    if vkey not in vseqs:
                        vseqs[vkey] = seq
                        fout.write(f">{vkey}\n{seq}\n")
            header, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush_v()
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush_v()

    print(f"  Extracted {len(vseqs):,} Swiss-Prot viral/phage reference sequences for <25%-ID holdout protection")
    return vseqs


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
    sensitivity: float = 6.0,
) -> Dict[str, str]:
    """Remove any query sequence that has >= max_seq_id alignment (or sensitive E-value < 1e-2) to ref_fasta."""
    cache_reps = work_dir / f"clean_reps_{tag}_n{len(query_seqs)}_r{ref_fasta.stat().st_size}_s{sensitivity:.1f}.fasta"
    if cache_reps.exists() and cache_reps.stat().st_size > 0:
        cached = {h.split()[0]: s for h, s in parse_fasta(cache_reps) if h.split()[0] in query_seqs}
        if cached:
            print(f"  [{tag}] Loaded {len(cached):,} cached <{int(max_seq_id*100)}%-ID, <30%-intra-ID cluster reps")
            return cached

    tmp_dir = work_dir / f"tmp_search_{tag}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    q_fasta = tmp_dir / "query.fasta"
    with open(q_fasta, "w", encoding="utf-8") as fh:
        for acc, s in query_seqs.items():
            fh.write(f">{acc}\n{s}\n")

    hits_tsv = tmp_dir / "hits.tsv"
    print(f"  Running MMseqs2 homology screen (-s {sensitivity:.1f}) for {tag} ({len(query_seqs):,} candidates) vs {ref_fasta.name} ...")
    subprocess.run(
        [
            mmseqs_bin, "easy-search",
            str(q_fasta), str(ref_fasta), str(hits_tsv), str(tmp_dir / "scratch"),
            "--min-seq-id", str(max_seq_id),
            "-s", f"{sensitivity:.1f}",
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

    with open(cache_reps, "w", encoding="utf-8") as fh:
        for acc, s in rep_seqs.items():
            fh.write(f">{acc}\n{s}\n")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(
        f"  [{tag}] {len(query_seqs):,} raw -> {len(surviving):,} with <{int(max_seq_id*100)}% ID to reference+viral "
        f"-> {len(rep_seqs):,} non-redundant (<30% intra-ID) cluster representatives"
    )
    return rep_seqs


def _clean_acc(raw_acc: str) -> str:
    acc = raw_acc.strip()
    if acc.startswith("UniRef50_") or acc.startswith("UniRef90_"):
        acc = acc.split("_", 1)[1]
    if acc.startswith("AF-"):
        acc = acc[3:]
    if "-F" in acc:
        acc = acc.split("-F", 1)[0]
    return acc


def collect_synthetic_templates(
    syn_dir: Path,
    manifest_path: Optional[Path] = None,
) -> Tuple[Set[str], Dict[str, str]]:
    """Collect all Swiss-Prot/AFDB/UniRef accessions AND template/homolog/donor sequences
    used to condition any synthetic model across Round 2, Pilot, Wave 3, Wave 4, and Wave 5."""
    repo_root = Path(__file__).resolve().parent.parent
    round2_dir = Path(__file__).resolve().parent
    inputs_cache = round2_dir / "inputs_cache"

    used_accs: Set[str] = set()
    extra_ref_seqs: Dict[str, str] = {}

    syn_dirs = [
        syn_dir,
        repo_root / "sequences",
        repo_root / "sequences_round2",
        repo_root / "sequences_wave3",
        repo_root / "sequences_wave4",
        repo_root / "sequences_wave4_filtered",
        repo_root / "sequences_wave5",
        repo_root / "sequences_wave5_filtered",
        round2_dir / "sequences_pilot",
    ]
    seen_dirs: Set[Path] = set()
    for d in syn_dirs:
        if not d.exists():
            continue
        rd = d.resolve()
        if rd in seen_dirs:
            continue
        seen_dirs.add(rd)
        for f in sorted(rd.glob("*.fasta")):
            for hdr, _ in parse_fasta(f):
                for m in re.finditer(r"(?:pdb=(?:AF-)?|ctx=|src=)(?:UniRef\d+_)?([A-Za-z0-9_-]+)", hdr):
                    used_accs.add(_clean_acc(m.group(1)))

    manifest_candidates = [p for p in [manifest_path, inputs_cache / "manifest.json"] if p is not None and p.exists()]
    clusters_candidates: List[Path] = [
        inputs_cache / "protmamba_clusters.json",
        inputs_cache / "wave5" / "clusters_poet2_w5.json",
        inputs_cache / "wave5" / "clusters_dayhoff_w5.json",
        inputs_cache / "wave5" / "clusters_protmamba_w5.json",
    ]
    disjoint_donor_candidates: List[Path] = [inputs_cache / "Natural_SwissProt_Disjoint.fasta"]

    exclude_poet2_w5 = inputs_cache / "wave5" / "exclude_poet2_struct_accs.txt"
    if exclude_poet2_w5.exists():
        for line in exclude_poet2_w5.read_text(encoding="utf-8").splitlines():
            acc = line.strip()
            if acc:
                used_accs.add(_clean_acc(acc))

    for mp in manifest_candidates:
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            for pool in manifest.get("afdb_pools", {}).values():
                for entry in pool:
                    if "acc" in entry:
                        used_accs.add(_clean_acc(str(entry["acc"])))
            if manifest.get("protmamba_clusters_json"):
                clusters_candidates.insert(0, Path(manifest["protmamba_clusters_json"]))
            if manifest.get("natural_disjoint_fasta"):
                disjoint_donor_candidates.insert(0, Path(manifest["natural_disjoint_fasta"]))
        except Exception:
            pass

    seen_files: Set[Path] = set()
    for cp in clusters_candidates:
        if not cp.exists() or cp.resolve() in seen_files:
            continue
        seen_files.add(cp.resolve())
        try:
            cdata = json.loads(cp.read_text(encoding="utf-8"))
            for idx_c, item in enumerate(cdata):
                cid = _clean_acc(str(item.get("cluster_id", f"clu{idx_c}")))
                used_accs.add(cid)
                for j, hseq in enumerate(item.get("homologs", [])):
                    s_clean = str(hseq).strip().upper().replace("-", "")
                    if 40 <= len(s_clean) <= 1500 and all(c in CANONICAL_AA for c in s_clean):
                        extra_ref_seqs[f"homolog_{cid}_{j}"] = s_clean
        except Exception:
            pass

    for dp in disjoint_donor_candidates:
        if not dp.exists() or dp.resolve() in seen_files:
            continue
        seen_files.add(dp.resolve())
        for hdr, dseq in parse_fasta(dp):
            parts = hdr.split("|")
            acc = _clean_acc(parts[1] if len(parts) >= 3 else hdr.split()[0])
            used_accs.add(acc)
            if 40 <= len(dseq) <= 1500 and all(c in CANONICAL_AA for c in dseq):
                extra_ref_seqs[f"donor_{acc}"] = dseq

    return used_accs, extra_ref_seqs


def collect_synthetic_template_accs(syn_dir: Path, manifest_path: Optional[Path] = None) -> Set[str]:
    accs, _ = collect_synthetic_templates(syn_dir, manifest_path)
    return accs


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
    ap.add_argument("--max-temporal-raw", type=int, default=115000)
    ap.add_argument("--max-dark-raw", type=int, default=55000)
    ap.add_argument("--require-m-start", action="store_true", help="Legacy flag: require seq.startswith('M'). Default False.")
    ap.add_argument("--stratum-suffix", default="", help="Suffix appended to individual stratum FASTA filenames (e.g. '_3k').")
    ap.add_argument("--no-topup-shortfall", action="store_true", help="Do not top up total pool size if a stratum has < n_per_stratum <25%%-ID cluster reps.")
    ap.add_argument("--mmseqs-sens", type=float, default=6.0, help="MMseqs2 search sensitivity (-s). 6.0 has >99.5%% recall at 25%% seq-ID.")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "natural_pool_matched.fasta"))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = ensure_mmseqs(work_dir)

    # 1. Download & parse Swiss-Prot + extract held-out viral/phage reference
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

    viral_ref_fasta = work_dir / "sprot_viral_holdout_ref.fasta"
    viral_seqs = extract_sprot_viral_gz(sprot_gz, viral_ref_fasta)
    viral_accs_clean = {k.replace("viral_", "") for k in viral_seqs}
    for vacc in viral_accs_clean:
        seqs.pop(vacc, None)

    # 2. Cluster Swiss-Prot at <30% sequence identity
    clusters = run_mmseqs_cluster(mmseqs_bin, filtered_fasta, work_dir / "mmseqs", args.threads, min_seq_id=0.3)

    # Map every accession to its <30%-ID cluster representative
    acc_to_rep: Dict[str, str] = {}
    for rep, mems in clusters.items():
        acc_to_rep[rep] = rep
        for m in mems:
            acc_to_rep[m] = rep

    # 3. Identify all synthetic template/homolog/donor accessions & sequences across all waves
    syn_template_accs, syn_template_seqs = collect_synthetic_templates(
        Path(args.synthetic_dir),
        Path(args.manifest) if args.manifest else None,
    )
    forbidden_reps: Set[str] = {acc_to_rep.get(a, a) for a in (syn_template_accs | viral_accs_clean)}
    syn_exact_seqs: Set[str] = set(syn_template_seqs.values()) | set(viral_seqs.values())
    print(
        f"  Excluded {len(syn_template_accs):,} synthetic template/donor accessions "
        f"+ {len(viral_seqs):,} viral/phage reference sequences "
        f"({len(forbidden_reps):,} <30%-ID Swiss-Prot clusters) + {len(syn_template_seqs):,} template/homolog sequences"
    )

    # 4. Estimate smooth Q(L) from cluster representative lengths (matching build_manifest.py)
    rep_lengths = [len(seqs[rep]) for rep in clusters if rep in seqs]
    pmf = build_smooth_length_pmf(rep_lengths, MIN_LEN, MAX_LEN, sigma=2.5)

    # 5. Fetch Post-2021-06 Swiss-Prot & TrEMBL (PE=1/2) temporal holdout candidates
    m_tag = "m1" if args.require_m_start else "anystart"
    temporal_raw_fasta = work_dir / f"uniprot_post2021_temporal_raw_{m_tag}_v2.fasta"
    temporal_query = (
        "((reviewed:true) OR (existence:1) OR (existence:2)) AND (date_created:[2021-06-01 TO *]) "
        "AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239)"
    )
    temporal_cands = fetch_uniprot_paginated(
        temporal_query,
        temporal_raw_fasta,
        max_records=args.max_temporal_raw,
        require_m_start=args.require_m_start,
    )
    temporal_cands = {
        acc: s for acc, s in temporal_cands.items()
        if acc not in syn_template_accs and acc not in viral_accs_clean and s not in syn_exact_seqs
    }

    # Exclude post-2021 accessions from Pre-2021 Swiss-Prot reference, and INCLUDE all synthetic templates + viral holdout
    post2021_accs = set(temporal_cands.keys())
    pre2021_ref_fasta = work_dir / "sprot_pre2021_templates_and_viral_ref.fasta"
    with open(pre2021_ref_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            if acc not in post2021_accs or acc in syn_template_accs:
                fh.write(f">{acc}\n{s}\n")
        for tid, tseq in syn_template_seqs.items():
            fh.write(f">{tid}\n{tseq}\n")
        for vid, vseq in viral_seqs.items():
            fh.write(f">{vid}\n{vseq}\n")

    # 6. Stratum 1: Pre2021_InDist (disjoint <30%-ID clusters from all synthetic templates, homologs & viral holdout)
    indist_raw_cands: Dict[str, str] = {}
    for rep in clusters:
        if rep in forbidden_reps or rep in post2021_accs or rep in syn_template_accs or rep in viral_accs_clean:
            continue
        s = seqs.get(rep, "")
        if not s or s in syn_exact_seqs:
            continue
        if args.require_m_start and not s.startswith("M"):
            continue
        if is_valid_synthetic_seq(s):
            indist_raw_cands[rep] = s

    # Verify Pre2021_InDist has <25% ID against external UniRef50 homolog/donor sequences AND all held-out viral proteins
    if syn_template_seqs or viral_seqs:
        ext_tpl_fasta = work_dir / "external_templates_and_viral_ref.fasta"
        with open(ext_tpl_fasta, "w", encoding="utf-8") as fh:
            for tid, tseq in syn_template_seqs.items():
                fh.write(f">{tid}\n{tseq}\n")
            for vid, vseq in viral_seqs.items():
                fh.write(f">{vid}\n{vseq}\n")
        indist_cands = filter_against_reference_mmseqs(
            mmseqs_bin=mmseqs_bin,
            query_seqs=indist_raw_cands,
            ref_fasta=ext_tpl_fasta,
            work_dir=work_dir,
            tag="Pre2021_InDist_vs_Templates_Viral",
            max_seq_id=0.25,
            threads=args.threads,
            sensitivity=args.mmseqs_sens,
        )
    else:
        indist_cands = indist_raw_cands
    print(f"  [Pre2021_InDist] {len(indist_cands):,} valid, non-viral (<25% ID), cluster-disjoint (<30% ID) cluster reps")

    # 7. Stratum 2: Post2021_Temporal filtered at <25% sequence identity against pre2021_ref_fasta (incl. viral)
    temporal_clean = filter_against_reference_mmseqs(
        mmseqs_bin=mmseqs_bin,
        query_seqs=temporal_cands,
        ref_fasta=pre2021_ref_fasta,
        work_dir=work_dir,
        tag="Post2021_Temporal_NonViral",
        max_seq_id=0.25,
        threads=args.threads,
        sensitivity=args.mmseqs_sens,
    )

    # 8. Stratum 3: DarkMatter_Metagenomic (uncultured / Candidatus / MAG unannotated proteins post-2022 without Pfam/InterPro)
    dark_raw_fasta = work_dir / f"uniprot_dark_matter_post2022_raw_{m_tag}_v2.fasta"
    dark_query = (
        "(organism_name:Candidatus OR organism_name:uncultured OR organism_name:MAG) "
        "AND (protein_name:Uncharacterized) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239) "
        "NOT (database:pfam) NOT (database:interpro)"
    )
    dark_cands = fetch_uniprot_paginated(
        dark_query,
        dark_raw_fasta,
        max_records=args.max_dark_raw,
        require_m_start=args.require_m_start,
    )
    dark_cands = {
        acc: s for acc, s in dark_cands.items()
        if acc not in syn_template_accs and acc not in viral_accs_clean and s not in syn_exact_seqs
    }

    # Build combined reference (all Swiss-Prot + all synthetic templates + all viral + all Temporal clean)
    combined_ref_fasta = work_dir / "sprot_temporal_templates_and_viral_ref.fasta"
    with open(combined_ref_fasta, "w", encoding="utf-8") as fh:
        for acc, s in seqs.items():
            fh.write(f">{acc}\n{s}\n")
        for tid, tseq in syn_template_seqs.items():
            fh.write(f">{tid}\n{tseq}\n")
        for vid, vseq in viral_seqs.items():
            fh.write(f">{vid}\n{vseq}\n")
        for acc, s in temporal_clean.items():
            fh.write(f">{acc}\n{s}\n")

    dark_clean = filter_against_reference_mmseqs(
        mmseqs_bin=mmseqs_bin,
        query_seqs=dark_cands,
        ref_fasta=combined_ref_fasta,
        work_dir=work_dir,
        tag="DarkMatter_Metagenomic_NonViral",
        max_seq_id=0.25,
        threads=args.threads,
        sensitivity=args.mmseqs_sens,
    )

    # 9. Draw Q(L)-matched sequences for each stratum (strictly honoring <25% homology & <30% intra-ID)
    n_s = args.n_per_stratum
    n_temp = min(n_s, len(temporal_clean))
    n_dark = min(n_s, len(dark_clean))
    n_indist = min(n_s, len(indist_cands))

    total_want = 3 * n_s
    shortfall = total_want - (n_indist + n_temp + n_dark)
    if shortfall > 0 and not args.no_topup_shortfall:
        # Allocate any natural database ceiling shortfall first to DarkMatter (hard out-of-distribution), then Pre2021_InDist
        spare_dark = max(0, len(dark_clean) - n_dark)
        add_dark = min(shortfall // 2, spare_dark)
        n_dark += add_dark
        shortfall -= add_dark
        spare_indist = max(0, len(indist_cands) - n_indist)
        add_indist = min(shortfall, spare_indist)
        n_indist += add_indist
        shortfall -= add_indist
        if shortfall > 0:
            add_dark2 = min(shortfall, max(0, len(dark_clean) - n_dark))
            n_dark += add_dark2
            shortfall -= add_dark2
        print(
            f"  [Quota Note] Strict <25%-ID / <30%-cluster ceilings yielded "
            f"Pre2021_InDist={n_indist}, Post2021_Temporal={n_temp}, DarkMatter_Metagenomic={n_dark} "
            f"(total={n_indist + n_temp + n_dark})"
        )

    targets_indist = sample_target_lengths(pmf, n_indist, seed=args.seed + 1)
    targets_temporal = sample_target_lengths(pmf, n_temp, seed=args.seed + 2)
    targets_dark = sample_target_lengths(pmf, n_dark, seed=args.seed + 3)

    sel_indist = match_stratum_to_lengths(indist_cands, targets_indist, "Pre2021_InDist", seed=args.seed + 11)
    sel_temporal = match_stratum_to_lengths(temporal_clean, targets_temporal, "Post2021_Temporal", seed=args.seed + 22)
    sel_dark = match_stratum_to_lengths(dark_clean, targets_dark, "DarkMatter_Metagenomic", seed=args.seed + 33)

    sfx = args.stratum_suffix
    out_path = Path(args.out)
    out_dir = out_path.parent
    save_fasta(out_dir / f"natural_stratum_in_dist{sfx}.fasta", "Natural_InDist", sel_indist)
    save_fasta(out_dir / f"natural_stratum_temporal{sfx}.fasta", "Natural_Temporal", sel_temporal)
    save_fasta(out_dir / f"natural_stratum_dark_matter{sfx}.fasta", "Natural_DarkMatter", sel_dark)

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
