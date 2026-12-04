#!/usr/bin/env python3
"""Build a clean, comprehensive natural viral protein reference for symmetric lockbox scrubbing.

Combines three taxonomy-grounded natural viral sources (zero cellular-host keyword false positives):
  1. Clean Swiss-Prot viral + prophage/ERV (`uniprot_sprot.fasta.gz` & `sprot_viral_holdout_ref.fasta`):
     - Keeps all `true_viral` entries (17,284 + 10 missed alphasatellites) and mobile-element
       `cellular_prophage` (290) + `cellular_erv_retrotransposon` (111).
     - Strictly removes the 247 `cellular_host_false_positive` entries (e.g. host antiviral /
       macrophage / baculoviral-IAP host proteins).
  2. PDB viral protein chains (`pdb_seqres.txt.gz` + `pdb_chain_uniprot.tsv.gz`):
     - Keeps `mol:protein` PDB chains mapped via SIFTS to clean Swiss-Prot viral/prophage/ERV accessions.
  3. NCBI RefSeq Viral (`https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/viral.1.protein.faa.gz`):
     - Curated RefSeq viral proteome across DNA viruses, RNA viruses, retroviruses, and phages.

Outputs in `round2/.natural_build/`:
  - `refseq_viral_1.protein.faa.gz`    (cached raw NCBI RefSeq Viral download)
  - `viral_ref_sprot_true_only.fasta`  (clean Swiss-Prot true-viral only)
  - `viral_ref_sprot_clean.fasta`      (clean Swiss-Prot true-viral + prophage/ERV)
  - `viral_ref_pdb_chains.fasta`       (SIFTS-verified PDB viral protein chains)
  - `viral_ref_large_nr90.fasta`       (combined SProt + PDB + RefSeq Viral, 90%-ID linclust NR)
  - `viral_ref_large_summary.json`     (counts, source breakdown, length stats)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

from audit_viral_holdout_validity import (  # noqa: E402
    ERV_HINTS,
    OS_RE,
    PROPHAGE_HINTS,
    VIRAL_ENTRY_PREFIXES,
    VIRAL_OS_TOKENS,
    classify_viral_group,
)
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from build_natural_pool import VIRAL_KEYWORDS  # noqa: E402
from common import CANONICAL_AA, parse_fasta  # noqa: E402

NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
SPROT_GZ = NAT_BUILD_DIR / "uniprot_sprot.fasta.gz"
ORIG_VIRAL_REF = NAT_BUILD_DIR / "sprot_viral_holdout_ref.fasta"
PDB_SEQRES_GZ = NAT_BUILD_DIR / "pdb_seqres.txt.gz"
PDB_UNIPROT_GZ = NAT_BUILD_DIR / "pdb_chain_uniprot.tsv.gz"
REFSEQ_URL = "https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/viral.1.protein.faa.gz"
REFSEQ_GZ = NAT_BUILD_DIR / "refseq_viral_1.protein.faa.gz"

OUT_SPROT_TRUE = NAT_BUILD_DIR / "viral_ref_sprot_true_only.fasta"
OUT_SPROT_CLEAN = NAT_BUILD_DIR / "viral_ref_sprot_clean.fasta"
OUT_PDB_VIRAL = NAT_BUILD_DIR / "viral_ref_pdb_chains.fasta"
OUT_LARGE_NR90 = NAT_BUILD_DIR / "viral_ref_large_nr90.fasta"
OUT_SUMMARY = NAT_BUILD_DIR / "viral_ref_large_summary.json"

ALLOWED_AA_SET = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")
CANON_AA_SET = set(CANONICAL_AA)
MIN_REF_LEN = 30


def download_refseq_viral(dest: Path, force: bool = False) -> Path:
    if dest.is_file() and dest.stat().st_size > 10_000_000 and not force:
        print(f"[RefSeq] Using cached {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".gz.part")
    print(f"[RefSeq] Downloading {REFSEQ_URL} -> {dest} ...", flush=True)
    t0 = time.time()
    req = urllib.request.Request(REFSEQ_URL, headers={"User-Agent": "pangram-bio/1.0"})
    with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    os.replace(tmp, dest)
    print(f"[RefSeq] Downloaded {dest.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)
    return dest


def clean_seq_for_mmseqs(seq: str, min_len: int = MIN_REF_LEN) -> Optional[str]:
    s = seq.strip().upper().replace("*", "").replace(" ", "")
    if len(s) < min_len:
        return None
    # Replace rare non-canonical IUPAC letters with X if rare (<=5%), else drop
    n_noncanon = sum(1 for c in s if c not in CANON_AA_SET)
    if n_noncanon > 0:
        if n_noncanon / len(s) > 0.05:
            return None
        s = "".join(c if c in CANON_AA_SET else "X" for c in s)
    return s


def extract_clean_sprot_viral() -> Tuple[Dict[str, Tuple[str, str]], Dict[str, str], Counter]:
    """Return `(acc -> (category, seq), acc -> header_desc, counts)` for clean Swiss-Prot viral."""
    orig_keys: Set[str] = {h.split()[0] for h, _ in parse_fasta(ORIG_VIRAL_REF)}
    records: Dict[str, Tuple[str, str]] = {}
    descs: Dict[str, str] = {}
    counts: Counter = Counter()

    with gzip.open(SPROT_GZ, "rt", encoding="utf-8", errors="replace") as fh:
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush() -> None:
            nonlocal hdr, chunks
            if hdr is None:
                return
            seq_raw = "".join(chunks).upper()
            parts = hdr.split("|")
            acc = parts[1] if len(parts) >= 3 else hdr.split()[0]
            entry = parts[2].split()[0] if len(parts) >= 3 else ""
            org_code = entry.split("_")[-1] if "_" in entry else ""
            m = OS_RE.search(hdr)
            os_str = m.group(1) if m else ""
            desc = hdr.split(" OS=")[0]
            h_low = hdr.lower()
            os_low = os_str.lower()
            desc_low = desc.lower()
            vkey = f"viral_{acc}"
            os_is_vir = any(tok in os_low for tok in VIRAL_OS_TOKENS)

            cat: Optional[str] = None
            if vkey in orig_keys:
                if os_is_vir:
                    cat = "sprot_true_viral"
                elif any(ph in desc_low for ph in PROPHAGE_HINTS):
                    cat = "sprot_prophage"
                elif any(eh in desc_low for eh in ERV_HINTS):
                    cat = "sprot_erv"
                else:
                    counts["sprot_excluded_host_fp"] += 1
                    hdr, chunks = None, []
                    return
            elif (os_is_vir or org_code.startswith(VIRAL_ENTRY_PREFIXES)) and not any(
                vk in h_low for vk in VIRAL_KEYWORDS
            ):
                cat = "sprot_true_viral_recovered"

            if cat is not None:
                seq = clean_seq_for_mmseqs(seq_raw, min_len=MIN_REF_LEN)
                if seq is None:
                    counts[f"{cat}_too_short_or_invalid"] += 1
                else:
                    grp = classify_viral_group(os_str, desc) if "true_viral" in cat else cat
                    records[acc] = (cat, seq)
                    descs[acc] = f"cat={cat} grp={grp} OS={os_str[:60]}"
                    counts[cat] += 1
            hdr, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush()

    return records, descs, counts


def extract_pdb_viral_chains(viral_sprot_accs: Set[str]) -> Tuple[List[Tuple[str, str]], Counter]:
    """Extract `mol:protein` PDB chains mapped via SIFTS to clean Swiss-Prot viral/prophage/ERV."""
    pdb_chain_to_acc: Dict[str, str] = {}
    with gzip.open(PDB_UNIPROT_GZ, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            pdb_id = parts[0].strip().lower()
            chain = parts[1].strip()
            sp_acc = parts[2].strip()
            if sp_acc in viral_sprot_accs:
                pdb_chain_to_acc[f"{pdb_id}_{chain}"] = sp_acc

    counts: Counter = Counter()
    counts["sifts_viral_chains_indexed"] = len(pdb_chain_to_acc)
    out: List[Tuple[str, str]] = []
    seen_seqs: Set[str] = set()

    with gzip.open(PDB_SEQRES_GZ, "rt", encoding="utf-8", errors="replace") as fh:
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush() -> None:
            nonlocal hdr, chunks
            if hdr is None:
                return
            if "mol:protein" in hdr:
                tok = hdr.split()[0]
                if tok in pdb_chain_to_acc:
                    seq = clean_seq_for_mmseqs("".join(chunks), min_len=MIN_REF_LEN)
                    if seq is not None:
                        if seq not in seen_seqs:
                            seen_seqs.add(seq)
                            out.append((f"pdbvir_{tok} sp={pdb_chain_to_acc[tok]}", seq))
                            counts["pdb_viral_unique_seqs"] += 1
                        else:
                            counts["pdb_viral_exact_dup"] += 1
                    else:
                        counts["pdb_viral_too_short_or_invalid"] += 1
            hdr, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush()

    return out, counts


def extract_refseq_viral(gz_path: Path) -> Tuple[List[Tuple[str, str]], Counter]:
    counts: Counter = Counter()
    out: List[Tuple[str, str]] = []
    seen_shas: Set[str] = set()

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush() -> None:
            nonlocal hdr, chunks
            if hdr is None:
                return
            counts["refseq_raw_total"] += 1
            acc = hdr.split()[0]
            # Extract organism in trailing [ ... ]
            m_org = re.findall(r"\[([^\]]+)\]", hdr)
            org = m_org[-1][:60] if m_org else ""
            seq = clean_seq_for_mmseqs("".join(chunks), min_len=MIN_REF_LEN)
            if seq is None:
                counts["refseq_too_short_or_invalid"] += 1
            else:
                sh = hashlib.sha256(seq.encode("ascii")).hexdigest()
                if sh not in seen_shas:
                    seen_shas.add(sh)
                    out.append((f"refseq_{acc} OS={org}", seq))
                    counts["refseq_unique_clean"] += 1
                else:
                    counts["refseq_exact_dup"] += 1
            hdr, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush()

    return out, counts


def write_fasta(path: Path, recs: List[Tuple[str, str]]) -> None:
    tmp = path.with_suffix(".fasta.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for h, s in recs:
            fh.write(f">{h}\n{s}\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean large natural viral scrub reference.")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    mmseqs_bin = find_mmseqs_binary()

    # 1. Clean Swiss-Prot viral
    print("=== [1/4] Extracting clean Swiss-Prot viral + prophage/ERV ===", flush=True)
    sp_recs, sp_descs, sp_counts = extract_clean_sprot_viral()
    sprot_true_list = [
        (f"sprot_{acc} {sp_descs[acc]}", seq)
        for acc, (cat, seq) in sorted(sp_recs.items())
        if "true_viral" in cat
    ]
    sprot_clean_list = [
        (f"sprot_{acc} {sp_descs[acc]}", seq)
        for acc, (_cat, seq) in sorted(sp_recs.items())
    ]
    write_fasta(OUT_SPROT_TRUE, sprot_true_list)
    write_fasta(OUT_SPROT_CLEAN, sprot_clean_list)
    print(f"  Swiss-Prot counts: {dict(sp_counts)}", flush=True)
    print(f"  Wrote {OUT_SPROT_TRUE.name} ({len(sprot_true_list):,}) and {OUT_SPROT_CLEAN.name} ({len(sprot_clean_list):,})", flush=True)

    # 2. PDB viral chains
    print("\n=== [2/4] Extracting SIFTS-verified PDB viral protein chains ===", flush=True)
    pdb_list, pdb_counts = extract_pdb_viral_chains(set(sp_recs.keys()))
    write_fasta(OUT_PDB_VIRAL, pdb_list)
    print(f"  PDB viral counts: {dict(pdb_counts)}", flush=True)
    print(f"  Wrote {OUT_PDB_VIRAL.name} ({len(pdb_list):,})", flush=True)

    # 3. NCBI RefSeq Viral
    print("\n=== [3/4] Downloading & parsing NCBI RefSeq Viral proteome ===", flush=True)
    download_refseq_viral(REFSEQ_GZ, force=args.force_download)
    refseq_list, rs_counts = extract_refseq_viral(REFSEQ_GZ)
    print(f"  RefSeq Viral counts: {dict(rs_counts)}", flush=True)

    # 4. Combine, exact-dedup (priority: sprot -> pdb -> refseq), and linclust at 90%-ID
    print("\n=== [4/4] Deduplicating & clustering combined viral reference (MMseqs2 linclust 90%-ID) ===", flush=True)
    combined_by_sha: Dict[str, Tuple[str, str, str]] = {}
    src_counts_dedup: Counter = Counter()
    for src_tag, items in (
        ("sprot_clean", sprot_clean_list),
        ("pdb_viral", pdb_list),
        ("refseq_viral", refseq_list),
    ):
        for hdr, seq in items:
            sh = hashlib.sha256(seq.encode("ascii")).hexdigest()
            if sh not in combined_by_sha:
                combined_by_sha[sh] = (hdr, seq, src_tag)
                src_counts_dedup[src_tag] += 1

    print(f"  Combined exact-unique viral sequences: {len(combined_by_sha):,} ({dict(src_counts_dedup)})", flush=True)

    with tempfile.TemporaryDirectory(prefix="viral_nr90_") as td_s:
        td = Path(td_s)
        in_fa = td / "combined.fasta"
        id_to_meta: Dict[str, Tuple[str, str, str]] = {}
        with in_fa.open("w", encoding="utf-8") as fh:
            for idx, (hdr, seq, src_tag) in enumerate(combined_by_sha.values()):
                k = f"v{idx}"
                id_to_meta[k] = (hdr, seq, src_tag)
                fh.write(f">{k}\n{seq}\n")

        pref = td / "nr90"
        t_clu = time.time()
        subprocess.run(
            [
                str(mmseqs_bin),
                "easy-linclust",
                str(in_fa),
                str(pref),
                str(td / "tmp"),
                "--min-seq-id", "0.90",
                "-c", "0.80",
                "--cov-mode", "0",
                "--threads", str(args.threads),
                "-v", "0",
            ],
            check=True,
        )
        print(f"  MMseqs2 easy-linclust (90%-ID, c=0.80) finished in {time.time() - t_clu:.1f}s", flush=True)

        # Read cluster representatives (always keep ALL sprot_clean & pdb_viral representatives if a cluster
        # has a RefSeq rep, by picking highest-priority member per cluster!)
        prio = {"sprot_clean": 0, "pdb_viral": 1, "refseq_viral": 2}
        clu_members: Dict[str, List[str]] = {}
        with (td / "nr90_cluster.tsv").open("r", encoding="utf-8") as fh:
            for line in fh:
                rep, mem = line.rstrip("\n").split("\t")[:2]
                clu_members.setdefault(rep, []).append(mem)

        nr90_recs: List[Tuple[str, str]] = []
        nr90_src_counts: Counter = Counter()
        for rep, mems in clu_members.items():
            # Pick best representative: prioritize sprot_clean > pdb_viral > refseq_viral, then longest
            best = min(mems, key=lambda m: (prio[id_to_meta[m][2]], -len(id_to_meta[m][1]), m))
            hdr, seq, src_tag = id_to_meta[best]
            nr90_recs.append((f"{hdr} clu_sz={len(mems)}", seq))
            nr90_src_counts[src_tag] += 1

    write_fasta(OUT_LARGE_NR90, nr90_recs)
    lens = np.array([len(s) for _, s in nr90_recs], dtype=np.int32)
    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "refseq_url": REFSEQ_URL,
        "sprot_counts": dict(sp_counts),
        "pdb_counts": dict(pdb_counts),
        "refseq_counts": dict(rs_counts),
        "combined_exact_unique": len(combined_by_sha),
        "combined_exact_unique_by_src": dict(src_counts_dedup),
        "nr90_total": len(nr90_recs),
        "nr90_by_src": dict(nr90_src_counts),
        "nr90_len_stats": {
            "min": int(lens.min()),
            "p10": float(np.percentile(lens, 10)),
            "median": float(np.median(lens)),
            "p90": float(np.percentile(lens, 90)),
            "max": int(lens.max()),
            "in_50_500": int(np.sum((lens >= 50) & (lens <= 500))),
        },
        "outputs": {
            "sprot_true_only": str(OUT_SPROT_TRUE),
            "sprot_clean": str(OUT_SPROT_CLEAN),
            "pdb_viral": str(OUT_PDB_VIRAL),
            "large_nr90": str(OUT_LARGE_NR90),
        },
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)
    print(f"  Wrote {OUT_LARGE_NR90} ({len(nr90_recs):,} NR90 clusters: {dict(nr90_src_counts)})", flush=True)
    print(f"  Length stats: med={summary['nr90_len_stats']['median']:.0f}, in [50,500]={summary['nr90_len_stats']['in_50_500']:,}", flush=True)


if __name__ == "__main__":
    main()
