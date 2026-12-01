#!/usr/bin/env python3
"""Build 3,000 Q(L)-matched natural excised protein domains (zero-leakage) and combine with natural_strata_9k.fasta.

Constructs the `Excised_Domains` stratum (n=3,000, [50, 500] aa) balanced ~50/50 across:
  A. PDB_Crystal (target 1,500):
     Wild-type-verified PDB SEQRES chains mapped via Swiss-Prot `xref_pdb` (non-viral, non-fragment),
     tag-stripped via `construct_normalizer.normalize_construct_seq` (+ up to <=6 aa residual cloning-scar
     trim to locate the 100% exact wild-type substring in the parent Swiss-Prot ORF), with genuine
     domain excision (`len(core) <= len(parent) - 25` and `start_1idx >= 12`).
  B. UniProt_Domain (target 1,500):
     Curated `FT DOMAIN` slices (`50 <= len <= 500`, `start >= 15`) from natural non-viral
     multidomain Swiss-Prot proteins with `len(parent) > 500` aa.

Zero-leakage & quality gates:
  - Every candidate contains only canonical AAs, passes `common.is_valid_synthetic_seq`, and remains
    >= 50 aa and valid after `construct_normalizer.normalize_construct_seq`.
  - Excludes all accessions & <30%-ID Swiss-Prot clusters of Waves 1-5 synthetic templates/homologs/donors,
    viral holdout sequences, and existing `natural_strata_9k.fasta` / `natural_strata_combined.fasta`.
  - MMseqs2 `easy-search` (`--min-seq-id 0.25 -s 6.0 -e 1e-2`) drops any candidate with a hit against
    the combined reference FASTA (9k naturals + all Waves 1-5 templates/AFDB/homologs/donors + viral holdout).
  - MMseqs2 `easy-cluster` (`--min-seq-id 0.3 -c 0.8 --cov-mode 0`) across all surviving candidates together
    enforces <30% intra-stratum sequence identity and <=1 representative per parent UniProt accession.
  - Drawn to match Q(L) (`build_smooth_length_pmf` on `sprot30_cluster.tsv` reps).

Outputs:
  - round2/natural_stratum_excised_domains_3k.fasta (3,000 excised domain sequences)
  - round2/natural_strata_12k.fasta (12,000 = 9,000 from natural_strata_9k.fasta + 3,000 Excised_Domains)
"""
from __future__ import annotations

import argparse
import gzip
import random
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))

from build_natural_pool import (
    VIRAL_KEYWORDS,
    _clean_acc,
    collect_synthetic_templates,
    download_if_missing,
    ensure_mmseqs,
    extract_sprot_viral_gz,
)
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

PDB_SEQRES_URL = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
SIFTS_PDB_UNIPROT_URL = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz"
SPROT_GT500_FT_DOMAIN_URL = (
    "https://rest.uniprot.org/uniprotkb/stream?query="
    + urllib.parse.quote(
        "(reviewed:true) AND (length:[501 TO 5000]) AND (fragment:false) "
        "NOT (taxonomy_id:10239) AND (ft_domain:*)"
    )
    + "&fields=accession,ft_domain&format=tsv&compressed=true"
)


@dataclass(frozen=True)
class CandidateDomain:
    cand_id: str
    source: str  # "PDB_Crystal" or "UniProt_Domain"
    acc: str
    seq: str
    span_start: int
    span_end: int
    parent_len: int
    pdb_chain: Optional[str] = None

    def to_meta(self) -> str:
        parts = [f"stratum=Excised_Domains", f"source={self.source}", f"acc={self.acc}"]
        if self.pdb_chain:
            parts.append(f"pdb={self.pdb_chain}")
        parts.append(f"span={self.span_start}..{self.span_end}")
        parts.append(f"parent_len={self.parent_len}")
        return " ".join(parts)


def parse_sprot_for_exclusion_and_refs(
    sprot_gz: Path,
    needed_accs: Set[str],
) -> Tuple[Set[str], Dict[str, str], Dict[str, int], Dict[str, str]]:
    """Scan uniprot_sprot.fasta.gz once to:
    1. Identify any accession whose header matches VIRAL_KEYWORDS or (fragment)/(fragments).
    2. Extract full Swiss-Prot sequences for `needed_accs` (e.g. AFDB/template accessions).
    3. Record lengths and canonical wild-type sequences of all non-viral, non-fragment Swiss-Prot entries.
    """
    excluded_accs: Set[str] = set()
    needed_seqs: Dict[str, str] = {}
    sprot_lengths: Dict[str, int] = {}
    sprot_wt_seqs: Dict[str, str] = {}

    with gzip.open(sprot_gz, "rt", encoding="utf-8", errors="replace") as fh:
        header: Optional[str] = None
        chunks: List[str] = []

        def flush() -> None:
            nonlocal header, chunks
            if not header:
                return
            parts = header.split("|")
            acc = _clean_acc(parts[1] if len(parts) >= 3 else header.split()[0])
            h_low = header.lower()
            seq = "".join(chunks).upper()
            if "(fragment)" in h_low or "(fragments)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                excluded_accs.add(acc)
            else:
                if seq and all(c in CANONICAL_AA for c in seq):
                    sprot_lengths[acc] = len(seq)
                    sprot_wt_seqs[acc] = seq
            if acc in needed_accs and seq and all(c in CANONICAL_AA for c in seq):
                needed_seqs[acc] = seq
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

    return excluded_accs, needed_seqs, sprot_lengths, sprot_wt_seqs


def load_sprot30_clusters(clu_tsv: Path) -> Dict[str, str]:
    """Map accession -> <30%-ID Swiss-Prot cluster representative if sprot30_cluster.tsv exists."""
    acc_to_rep: Dict[str, str] = {}
    if not clu_tsv.exists():
        return acc_to_rep
    with open(clu_tsv, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rep, mem = parts[0], parts[1]
                acc_to_rep[rep] = rep
                acc_to_rep[mem] = rep
    return acc_to_rep


def collect_existing_naturals(
    paths: List[Path],
) -> Tuple[Set[str], List[Tuple[str, str]]]:
    """Load accessions and (id, seq) pairs from existing natural_strata_9k.fasta and natural_strata_combined.fasta."""
    accs: Set[str] = set()
    ref_seqs: List[Tuple[str, str]] = []
    seen_seqs: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for idx, (hdr, seq) in enumerate(parse_fasta(p), 1):
            m = re.search(r"\bacc=([A-Za-z0-9_-]+)", hdr)
            if m:
                accs.add(_clean_acc(m.group(1)))
            if seq not in seen_seqs:
                seen_seqs.add(seq)
                ref_seqs.append((f"existing_{p.stem}_{idx}", seq))
    return accs, ref_seqs


def passes_quality_and_strip_gate(seq: str, normalize_fn) -> bool:
    """Verify canonical AAs, [50, 500] length, is_valid_synthetic_seq, and exact strip-invariance."""
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return False
    if any(c not in CANONICAL_AA for c in seq):
        return False
    if not is_valid_synthetic_seq(seq):
        return False
    stripped = normalize_fn(seq)
    if stripped != seq:
        return False
    return True


def find_exact_wt_match(
    stripped_seq: str,
    parent_seq: str,
    max_scar_trim: int = 6,
) -> Optional[Tuple[str, int, int]]:
    """Locate 100% exact wild-type substring in parent_seq, allowing <= max_scar_trim terminal scar residues."""
    n = len(stripped_seq)
    if n < MIN_LEN:
        return None
    # Fast path: exact match without extra scar trimming
    if MIN_LEN <= n <= MAX_LEN:
        idx = parent_seq.find(stripped_seq)
        if idx != -1:
            return stripped_seq, idx + 1, idx + n

    # Try trimming up to max_scar_trim residual cloning-scar residues (preferring smallest total trim)
    for total_trim in range(1, max_scar_trim + 1):
        if n - total_trim < MIN_LEN:
            break
        for n_trim in range(total_trim + 1):
            c_trim = total_trim - n_trim
            cand = stripped_seq[n_trim : n - c_trim if c_trim else n]
            if not (MIN_LEN <= len(cand) <= MAX_LEN):
                continue
            idx = parent_seq.find(cand)
            if idx != -1:
                return cand, idx + 1, idx + len(cand)
    return None


def gather_candidates_from_sifts_and_ft_domains(
    sifts_tsv_gz: Path,
    ft_dom_tsv_gz: Path,
    pdb_seqres_gz: Path,
    sprot_wt_seqs: Dict[str, str],
    forbidden_accs: Set[str],
    forbidden_reps: Set[str],
    acc_to_rep: Dict[str, str],
    normalize_fn,
    seed: int,
) -> Tuple[Dict[str, CandidateDomain], Dict[str, CandidateDomain], Dict[str, int]]:
    """Extract PDB_Crystal (via SIFTS + pdb_seqres) and UniProt_Domain (>500aa FT DOMAIN) candidates."""
    rng = random.Random(seed)
    chain_to_accs: Dict[str, List[str]] = defaultdict(list)
    uniprot_dom_cands: Dict[str, CandidateDomain] = {}
    funnel: Dict[str, int] = Counter()

    forbidden_pdb4 = {
        a[:4].lower()
        for a in forbidden_accs
        if len(a) >= 4 and a[:4].isalnum() and a[0].isdigit()
    }
    print(f"  Parsing {sifts_tsv_gz.name} ...")
    with gzip.open(sifts_tsv_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("PDB\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            pdb_id = parts[0].strip().lower()
            chain = parts[1].strip()
            acc = _clean_acc(parts[2])
            funnel["sifts_rows"] += 1
            if acc not in sprot_wt_seqs:
                continue
            if pdb_id in forbidden_pdb4 or acc in forbidden_accs or acc_to_rep.get(acc, acc) in forbidden_reps:
                funnel["sifts_excluded_forbidden"] += 1
                continue
            key = f"{pdb_id}_{chain}"
            if acc not in chain_to_accs[key]:
                chain_to_accs[key].append(acc)

    print(f"  Parsing {ft_dom_tsv_gz.name} ...")
    uniprot_dom_list: List[CandidateDomain] = []
    with gzip.open(ft_dom_tsv_gz, "rt", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline().rstrip("\n").split("\t")
        col_idx = {name: i for i, name in enumerate(header_line)}
        i_acc = col_idx.get("Entry", 0)
        i_dom = col_idx.get("Domain [FT]", 1)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(i_acc, i_dom):
                continue
            funnel["ft_dom_rows"] += 1
            acc = _clean_acc(parts[i_acc])
            if acc in forbidden_accs or acc_to_rep.get(acc, acc) in forbidden_reps:
                funnel["ft_dom_excluded_forbidden"] += 1
                continue
            seq = sprot_wt_seqs.get(acc, "")
            if len(seq) <= 500:
                continue
            parent_len = len(seq)
            ft_dom = parts[i_dom].strip()
            raw_spans: List[Tuple[int, int]] = []
            for m in re.finditer(r"DOMAIN\s+(\d+)\.\.(\d+)", ft_dom):
                st, en = int(m.group(1)), int(m.group(2))
                if st >= 15 and en <= parent_len and st < en:
                    raw_spans.append((st, en))
            raw_spans.sort()

            # Allow single FT DOMAIN slices plus consecutive multi-domain FT cassettes (st_i..en_j)
            # within [50, 500] aa and <= parent_len - 25 so [350, 500] aa matches Q(L).
            cand_spans: Set[Tuple[int, int]] = set()
            for i_s in range(len(raw_spans)):
                for j_s in range(i_s, len(raw_spans)):
                    st, en = raw_spans[i_s][0], raw_spans[j_s][1]
                    slen = en - st + 1
                    if slen > MAX_LEN or slen > parent_len - 25:
                        break
                    if slen >= MIN_LEN:
                        cand_spans.add((st, en))

            short_slices: List[CandidateDomain] = []
            long_slices: List[CandidateDomain] = []
            for st, en in sorted(cand_spans):
                dom_seq = seq[st - 1 : en]
                if not passes_quality_and_strip_gate(dom_seq, normalize_fn):
                    continue
                cd_obj = CandidateDomain(
                    cand_id=f"updom__{acc}__{st}_{en}",
                    source="UniProt_Domain",
                    acc=acc,
                    seq=dom_seq,
                    span_start=st,
                    span_end=en,
                    parent_len=parent_len,
                )
                if len(dom_seq) >= 320:
                    long_slices.append(cd_obj)
                else:
                    short_slices.append(cd_obj)

            if short_slices or long_slices:
                funnel["uniprot_domain_raw_accs"] += 1
                if long_slices:
                    pick_l = rng.choice(long_slices)
                    uniprot_dom_cands[pick_l.cand_id] = pick_l
                    uniprot_dom_list.append(pick_l)
                if short_slices:
                    pick_s = rng.choice(short_slices)
                    uniprot_dom_cands[pick_s.cand_id] = pick_s
                    uniprot_dom_list.append(pick_s)

    print(
        f"  Indexed {len(chain_to_accs):,} SIFTS PDB chains -> eligible Swiss-Prot ORFs; "
        f"found {len(uniprot_dom_cands):,} UniProt_Domain (>500aa) candidates"
    )

    # Scan pdb_seqres.txt.gz for Sub-source A (PDB_Crystal), enforcing <=1 chain per 4-char PDB entry
    pdb_cands: Dict[str, CandidateDomain] = {}
    used_pdb_entries: Set[str] = set()
    print(f"  Scanning {pdb_seqres_gz.name} for WT-verified excised crystal constructs ...")
    with gzip.open(pdb_seqres_gz, "rt", encoding="utf-8", errors="replace") as fh:
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush_pdb() -> None:
            nonlocal hdr, chunks
            if not hdr:
                return
            if "mol:protein" not in hdr:
                hdr, chunks = None, []
                return
            raw_chain_id = hdr.split()[0]
            parts_c = raw_chain_id.split("_", 1)
            pdb4 = parts_c[0].lower()
            if pdb4 in used_pdb_entries:
                hdr, chunks = None, []
                return
            norm_key = f"{pdb4}_{parts_c[1]}" if len(parts_c) == 2 else pdb4
            accs = chain_to_accs.get(norm_key)
            if not accs:
                hdr, chunks = None, []
                return
            funnel["pdb_chains_mapped_to_sprot"] += 1
            raw_seq = "".join(chunks).upper()
            if len(raw_seq) < MIN_LEN or len(raw_seq) > 700:
                hdr, chunks = None, []
                return
            stripped = normalize_fn(raw_seq)
            if len(stripped) < MIN_LEN:
                hdr, chunks = None, []
                return

            for acc in accs:
                if acc in pdb_cands:
                    continue
                pseq = sprot_wt_seqs[acc]
                matched = find_exact_wt_match(stripped, pseq, max_scar_trim=6)
                if matched is None:
                    continue
                core_seq, st, en = matched
                if not (MIN_LEN <= len(core_seq) <= MAX_LEN):
                    continue
                if len(core_seq) > len(pseq) - 25:
                    continue
                if st < 12:
                    continue
                if not passes_quality_and_strip_gate(core_seq, normalize_fn):
                    continue
                pdb_cands[acc] = CandidateDomain(
                    cand_id=f"pdbcrys__{acc}__{raw_chain_id}",
                    source="PDB_Crystal",
                    acc=acc,
                    seq=core_seq,
                    span_start=st,
                    span_end=en,
                    parent_len=len(pseq),
                    pdb_chain=raw_chain_id,
                )
                used_pdb_entries.add(pdb4)
                funnel["pdb_crystal_raw_accs"] += 1
                break
            hdr, chunks = None, []

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush_pdb()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush_pdb()

    print(
        f"  [Raw Candidates] PDB_Crystal={len(pdb_cands):,} accs, "
        f"UniProt_Domain={len(uniprot_dom_cands):,} accs"
    )
    return pdb_cands, uniprot_dom_cands, dict(funnel)


def run_zero_leakage_mmseqs(
    mmseqs_bin: str,
    candidates: List[CandidateDomain],
    ref_fasta: Path,
    nat_only_ref_fasta: Path,
    work_dir: Path,
    threads: int = 8,
    sensitivity: float = 6.0,
) -> Tuple[List[CandidateDomain], Dict[str, int]]:
    """Filter all candidates at <25% ID against BOTH combined ref_fasta and existing naturals
    (avoiding E-value target-DB-size dilution), then cluster + verify strict <30% pairwise
    domain-level non-redundancy via self-vs-self easy-search."""
    stats: Dict[str, int] = {"candidates_in": len(candidates)}
    tmp_dir = work_dir / "tmp_excised_mmseqs"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    by_id: Dict[str, CandidateDomain] = {c.cand_id: c for c in candidates}
    q_fasta = tmp_dir / "query_all.fasta"
    with open(q_fasta, "w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(f">{c.cand_id}\n{c.seq}\n")

    hit_ids: Set[str] = set()
    for tag_r, r_path in (("combined", ref_fasta), ("nat9k", nat_only_ref_fasta)):
        hits_tsv = tmp_dir / f"hits_{tag_r}.tsv"
        print(
            f"  Running MMseqs2 easy-search (-s {sensitivity:.1f}, --min-seq-id 0.25, -e 1e-2) "
            f"for {len(candidates):,} candidates vs {r_path.name} ..."
        )
        subprocess.run(
            [
                mmseqs_bin, "easy-search",
                str(q_fasta), str(r_path), str(hits_tsv), str(tmp_dir / f"search_{tag_r}"),
                "--min-seq-id", "0.25",
                "-s", f"{sensitivity:.1f}",
                "-e", "1e-2",
                "--threads", str(threads),
                "--format-output", "query,target,fident,evalue,qcov,tcov",
                "-v", "1",
            ],
            check=True,
        )
        if hits_tsv.exists():
            with open(hits_tsv, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if parts and parts[0]:
                        assert parts[0] in by_id, f"MMseqs2 mangled query ID {parts[0]!r}"
                        hit_ids.add(parts[0])

    surviving = [c for c in candidates if c.cand_id not in hit_ids]
    stats["after_25pct_ref_filter"] = len(surviving)
    print(f"  [MMseqs2 <25% ID] {len(candidates):,} -> {len(surviving):,} surviving candidates")

    surv_fasta = tmp_dir / "surviving.fasta"
    with open(surv_fasta, "w", encoding="utf-8") as fh:
        for c in surviving:
            fh.write(f">{c.cand_id}\n{c.seq}\n")

    clu_prefix = tmp_dir / "clu30"
    print(f"  Clustering {len(surviving):,} surviving candidates at <30% intra-stratum ID ...")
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

    clusters: Dict[str, List[str]] = defaultdict(list)
    with open(f"{clu_prefix}_cluster.tsv", encoding="utf-8") as fh:
        for line in fh:
            rep, mem = line.rstrip("\n").split("\t")
            assert rep in by_id and mem in by_id, f"MMseqs2 mangled cluster ID: {rep!r}, {mem!r}"
            clusters[rep].append(mem)

    # Allow both a short (<320) and long (>=320) UniProt_Domain slice per parent acc into the candidate pool
    # so [350, 500] aa Q(L) targets are well covered; final selection strictly enforces <=1 per parent acc.
    prelim_reps: List[CandidateDomain] = []
    seen_acc_bucket: Set[Tuple[str, str]] = set()
    for rep_id, mem_ids in clusters.items():
        cand_list = [by_id[rep_id]] + [by_id[m] for m in mem_ids if m != rep_id]
        pdb_first = [c for c in cand_list if c.source == "PDB_Crystal" and (c.acc, "any") not in seen_acc_bucket]
        if pdb_first:
            chosen = pdb_first[0]
            seen_acc_bucket.add((chosen.acc, "any"))
            seen_acc_bucket.add((chosen.acc, "short"))
            seen_acc_bucket.add((chosen.acc, "long"))
            prelim_reps.append(chosen)
        else:
            for c in cand_list:
                bkt = "long" if len(c.seq) >= 320 else "short"
                if (c.acc, "any") not in seen_acc_bucket or (c.acc, bkt) not in seen_acc_bucket:
                    seen_acc_bucket.add((c.acc, bkt))
                    prelim_reps.append(c)
                    break

    # Strict pairwise self-vs-self easy-search (-s 6.0, --min-seq-id 0.30, -e 1e-3, alnlen>=30)
    # to eliminate greedy-cluster / rep-swap and partial-domain >=30% ID pairs!
    prelim_fasta = tmp_dir / "prelim_reps.fasta"
    with open(prelim_fasta, "w", encoding="utf-8") as fh:
        for c in prelim_reps:
            fh.write(f">{c.cand_id}\n{c.seq}\n")
    self_hits_tsv = tmp_dir / "self_hits.tsv"
    print(f"  Running strict self-vs-self <30% ID verification on {len(prelim_reps):,} cluster reps ...")
    subprocess.run(
        [
            mmseqs_bin, "easy-search",
            str(prelim_fasta), str(prelim_fasta), str(self_hits_tsv), str(tmp_dir / "self_scratch"),
            "--min-seq-id", "0.30",
            "-s", f"{sensitivity:.1f}",
            "-e", "1e-3",
            "--threads", str(threads),
            "--format-output", "query,target,fident,alnlen,evalue",
            "-v", "1",
        ],
        check=True,
    )
    adj_30: Dict[str, Set[str]] = defaultdict(set)
    if self_hits_tsv.exists():
        with open(self_hits_tsv, encoding="utf-8") as fh:
            for line in fh:
                q, t, fid, aln, _ev = line.rstrip("\n").split("\t")
                if q != t and float(fid) >= 0.30 and int(aln) >= 30:
                    adj_30[q].add(t)
                    adj_30[t].add(q)

    # Order: PDB_Crystal first (preserving crystal construct supply), then >=320aa UniProt_Domain
    # (preserving the rarer [320, 500] aa tail), then <320aa UniProt_Domain.
    ordered_prelim = sorted(
        prelim_reps,
        key=lambda c: (0 if c.source == "PDB_Crystal" else (1 if len(c.seq) >= 320 else 2), c.cand_id),
    )
    # Single-pass greedy independent set (same-acc short/long alternatives don't block each other here;
    # match_candidates_to_lengths enforces <=1 per parent acc, while any different-acc >=30% homolog is blocked).
    reps: List[CandidateDomain] = []
    kept_ids: Set[str] = set()
    for c in ordered_prelim:
        if any((nb in kept_ids and by_id[nb].acc != c.acc) for nb in adj_30.get(c.cand_id, ())):
            continue
        kept_ids.add(c.cand_id)
        reps.append(c)

    stats["after_30pct_intra_cluster"] = len(reps)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return reps, stats


def match_candidates_to_lengths(
    cands: List[CandidateDomain],
    target_lengths: List[int],
    seed: int,
    max_delta: int = 25,
    used_accs_shared: Optional[Set[str]] = None,
) -> List[CandidateDomain]:
    """Select len(target_lengths) unique CandidateDomain objects matching target_lengths (<=1 per parent acc)."""
    rng = random.Random(seed)
    shuffled_cands = list(cands)
    rng.shuffle(shuffled_cands)

    by_len: Dict[int, List[CandidateDomain]] = defaultdict(list)
    for c in shuffled_cands:
        by_len[len(c.seq)].append(c)

    used_ids: Set[str] = set()
    used_accs: Set[str] = used_accs_shared if used_accs_shared is not None else set()
    selected: List[CandidateDomain] = []
    unmatched: List[int] = []

    # Match longer targets (>=320 aa) first so rarer multidomain spans aren't consumed by nearby shorter draws
    hi_targets = [t for t in target_lengths if t >= 320]
    lo_targets = [t for t in target_lengths if t < 320]
    rng.shuffle(hi_targets)
    rng.shuffle(lo_targets)
    ordered_targets = hi_targets + lo_targets

    for t_len in ordered_targets:
        picked: Optional[CandidateDomain] = None
        for delta in range(0, max_delta + 1):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(cand_lens)
            for cl in cand_lens:
                bucket = by_len.get(cl, [])
                while bucket:
                    cand = bucket.pop()
                    if cand.cand_id in used_ids or cand.acc in used_accs:
                        continue
                    picked = cand
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is not None:
            used_ids.add(picked.cand_id)
            used_accs.add(picked.acc)
            selected.append(picked)
        else:
            unmatched.append(t_len)

    if unmatched:
        remaining = [c for c in shuffled_cands if c.cand_id not in used_ids and c.acc not in used_accs]
        for t_len in unmatched:
            remaining = [c for c in remaining if c.acc not in used_accs]
            if not remaining:
                break
            best_i = min(range(len(remaining)), key=lambda i: abs(len(remaining[i].seq) - t_len))
            picked = remaining.pop(best_i)
            used_ids.add(picked.cand_id)
            used_accs.add(picked.acc)
            selected.append(picked)

    rng.shuffle(selected)
    return selected


def strip_natural_prefix_and_len(header: str) -> str:
    """Strip leading `Natural_\\d+\\s+` and trailing `\\s+len=\\d+$` for clean re-saving via save_fasta."""
    h = re.sub(r"^Natural_\d+\s+", "", header.strip())
    h = re.sub(r"\s+len=\d+$", "", h)
    return h


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--work-dir", default=str(ROUND2_DIR / ".natural_build"))
    ap.add_argument("--synthetic-dir", default=str(ROUND2_DIR.parent / "sequences_round2"))
    ap.add_argument("--natural-9k", default=str(ROUND2_DIR / "natural_strata_9k.fasta"))
    ap.add_argument("--natural-combined", default=str(ROUND2_DIR / "natural_strata_combined.fasta"))
    ap.add_argument("--n-total", type=int, default=3000)
    ap.add_argument("--mmseqs-sens", type=float, default=6.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument(
        "--out-3k",
        default=str(ROUND2_DIR / "natural_stratum_excised_domains_3k.fasta"),
    )
    ap.add_argument(
        "--out-12k",
        default=str(ROUND2_DIR / "natural_strata_12k.fasta"),
    )
    args = ap.parse_args()

    from construct_normalizer import normalize_construct_seq

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = ensure_mmseqs(work_dir)

    # 1. Ensure required inputs/caches exist
    sprot_gz = work_dir / "uniprot_sprot.fasta.gz"
    download_if_missing(
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
        sprot_gz,
    )
    viral_ref_fasta = work_dir / "sprot_viral_holdout_ref.fasta"
    viral_seqs = extract_sprot_viral_gz(sprot_gz, viral_ref_fasta)
    viral_accs_clean = {_clean_acc(k.replace("viral_", "")) for k in viral_seqs}

    pdb_seqres_gz = work_dir / "pdb_seqres.txt.gz"
    download_if_missing(PDB_SEQRES_URL, pdb_seqres_gz)

    sifts_tsv_gz = work_dir / "pdb_chain_uniprot.tsv.gz"
    download_if_missing(SIFTS_PDB_UNIPROT_URL, sifts_tsv_gz)

    ft_dom_tsv_gz = work_dir / "sprot_gt500_ft_domain.tsv.gz"
    download_if_missing(SPROT_GT500_FT_DOMAIN_URL, ft_dom_tsv_gz)

    # 2. Collect ALL forbidden accessions & sequences across Waves 1-5, viral holdout, and 9k/combined naturals
    syn_template_accs, syn_template_seqs = collect_synthetic_templates(Path(args.synthetic_dir))
    nat9k_path = Path(args.natural_9k)
    nat_comb_path = Path(args.natural_combined)
    existing_nat_accs, existing_nat_seqs = collect_existing_naturals([nat9k_path, nat_comb_path])

    print("  Scanning uniprot_sprot.fasta.gz for viral/fragment exclusions, WT ORFs & template sequences ...")
    sprot_excluded_accs, template_full_sprot_seqs, sprot_lengths, sprot_wt_seqs = parse_sprot_for_exclusion_and_refs(
        sprot_gz, syn_template_accs
    )

    acc_to_rep = load_sprot30_clusters(work_dir / "mmseqs" / "sprot30_cluster.tsv")
    forbidden_accs = syn_template_accs | viral_accs_clean | existing_nat_accs | sprot_excluded_accs
    forbidden_reps = {acc_to_rep.get(a, a) for a in forbidden_accs}
    print(
        f"  Forbidden accessions: {len(syn_template_accs):,} synthetic templates/AFDB/donors, "
        f"{len(viral_accs_clean):,} viral, {len(existing_nat_accs):,} existing naturals, "
        f"{len(sprot_excluded_accs):,} sprot viral/fragment "
        f"({len(forbidden_reps):,} <30%-ID clusters)"
    )

    # 3. Gather PDB_Crystal and UniProt_Domain candidates
    pdb_cands, uniprot_dom_cands, funnel = gather_candidates_from_sifts_and_ft_domains(
        sifts_tsv_gz=sifts_tsv_gz,
        ft_dom_tsv_gz=ft_dom_tsv_gz,
        pdb_seqres_gz=pdb_seqres_gz,
        sprot_wt_seqs=sprot_wt_seqs,
        forbidden_accs=forbidden_accs,
        forbidden_reps=forbidden_reps,
        acc_to_rep=acc_to_rep,
        normalize_fn=normalize_construct_seq,
        seed=args.seed + 7,
    )

    # Merge candidates; if an accession appears in PDB_Crystal, drop any UniProt_Domain candidate for that accession.
    all_cands: List[CandidateDomain] = list(pdb_cands.values())
    for c in uniprot_dom_cands.values():
        if c.acc not in pdb_cands:
            all_cands.append(c)
    print(f"  Combined raw candidates: {len(all_cands):,}")

    # 4. Build combined reference FASTA + standalone existing-naturals FASTA for <25% ID MMseqs2 screens
    combined_ref_fasta = work_dir / "excised_domains_combined_ref.fasta"
    with open(combined_ref_fasta, "w", encoding="utf-8") as fh:
        for tid, tseq in syn_template_seqs.items():
            fh.write(f">{tid}\n{tseq}\n")
        for acc, sseq in template_full_sprot_seqs.items():
            fh.write(f">sprot_tpl_{acc}\n{sseq}\n")
        for vid, vseq in viral_seqs.items():
            fh.write(f">{vid}\n{vseq}\n")
        for eid, eseq in existing_nat_seqs:
            fh.write(f">{eid}\n{eseq}\n")
    nat_only_ref_fasta = work_dir / "excised_domains_nat9k_only_ref.fasta"
    with open(nat_only_ref_fasta, "w", encoding="utf-8") as fh:
        for eid, eseq in existing_nat_seqs:
            fh.write(f">{eid}\n{eseq}\n")
    print(
        f"  Built combined reference FASTA {combined_ref_fasta.name}: "
        f"{len(syn_template_seqs):,} templates/homologs + {len(template_full_sprot_seqs):,} template ORFs + "
        f"{len(viral_seqs):,} viral + {len(existing_nat_seqs):,} existing naturals"
    )

    # 5. Run MMseqs2 <25% ID screen & strict <30% intra-stratum clustering/dedup
    clean_reps, mmseqs_stats = run_zero_leakage_mmseqs(
        mmseqs_bin=mmseqs_bin,
        candidates=all_cands,
        ref_fasta=combined_ref_fasta,
        nat_only_ref_fasta=nat_only_ref_fasta,
        work_dir=work_dir,
        threads=args.threads,
        sensitivity=args.mmseqs_sens,
    )

    clean_pdb = [c for c in clean_reps if c.source == "PDB_Crystal"]
    clean_dom = [c for c in clean_reps if c.source == "UniProt_Domain"]
    clean_dom_accs = {c.acc for c in clean_dom}
    print(
        f"  [Clean <25% Ref & Strict <30% Intra Reps] PDB_Crystal={len(clean_pdb):,}, "
        f"UniProt_Domain={len(clean_dom):,} ({len(clean_dom_accs):,} unique accs), Total={len(clean_reps):,}"
    )

    # 6. Estimate Q(L) from sprot30_cluster.tsv reps (matching build_natural_pool.py)
    if acc_to_rep:
        rep_ids = set(acc_to_rep.values())
        rep_lengths = [sprot_lengths[r] for r in rep_ids if r in sprot_lengths and MIN_LEN <= sprot_lengths[r] <= MAX_LEN]
    else:
        rep_lengths = [L for L in sprot_lengths.values() if MIN_LEN <= L <= MAX_LEN]
    pmf = build_smooth_length_pmf(rep_lengths, MIN_LEN, MAX_LEN, sigma=2.5)

    n_half = args.n_total // 2
    n_pdb = min(n_half, len(clean_pdb))
    n_dom = min(args.n_total - n_half, len(clean_dom_accs))
    shortfall = args.n_total - (n_pdb + n_dom)
    if shortfall > 0:
        add_pdb = min(shortfall, max(0, len(clean_pdb) - n_pdb))
        n_pdb += add_pdb
        shortfall -= add_pdb
        add_dom = min(shortfall, max(0, len(clean_dom_accs) - n_dom))
        n_dom += add_dom
        shortfall -= add_dom
    if n_pdb + n_dom < args.n_total:
        raise RuntimeError(
            f"Insufficient clean excised domain reps ({n_pdb + n_dom} < {args.n_total}): "
            f"PDB_Crystal={len(clean_pdb)}, UniProt_Domain_accs={len(clean_dom_accs)}"
        )

    shared_used_accs: Set[str] = set()
    targets_pdb = sample_target_lengths(pmf, n_pdb, seed=args.seed + 101)
    targets_dom = sample_target_lengths(pmf, n_dom, seed=args.seed + 102)
    sel_pdb = match_candidates_to_lengths(clean_pdb, targets_pdb, seed=args.seed + 111, used_accs_shared=shared_used_accs)
    sel_dom = match_candidates_to_lengths(clean_dom, targets_dom, seed=args.seed + 112, used_accs_shared=shared_used_accs)

    selected_3k = sel_pdb + sel_dom
    rng_3k = random.Random(args.seed + 119)
    rng_3k.shuffle(selected_3k)

    records_3k = [(c.to_meta(), c.seq) for c in selected_3k]
    out_3k_path = Path(args.out_3k)
    save_fasta(out_3k_path, "Natural_Excised", records_3k)
    print(f"  Saved {len(records_3k):,} excised domains to {out_3k_path}")

    # 7. Combine with natural_strata_9k.fasta -> natural_strata_12k.fasta
    nat9k_raw = parse_fasta(nat9k_path)
    nat9k_clean = [(strip_natural_prefix_and_len(hdr), seq) for hdr, seq in nat9k_raw]
    combined_12k = nat9k_clean + records_3k
    rng_12k = random.Random(202699 + 120)
    rng_12k.shuffle(combined_12k)
    out_12k_path = Path(args.out_12k)
    save_fasta(out_12k_path, "Natural", combined_12k)
    print(f"  Saved {len(combined_12k):,} combined natural sequences to {out_12k_path}")

    # 8. Summary stats
    print("\n=== Excised Domains & 12k Natural Pool Summary ===")
    print(f"  Funnel: {funnel} | MMseqs2: {mmseqs_stats}")
    for label, subset in [
        ("PDB_Crystal", sel_pdb),
        ("UniProt_Domain", sel_dom),
        ("Excised_Domains_3k", selected_3k),
    ]:
        if not subset:
            print(f"  {label:<22}: n=   0")
            continue
        lens = sorted(len(c.seq) for c in subset)
        m_pct = 100.0 * sum(1 for c in subset if c.seq.startswith("M")) / max(1, len(subset))
        print(
            f"  {label:<22}: n={len(subset):>4}, median_len={lens[len(lens)//2]:>3}, "
            f"mean_len={sum(lens)/len(lens):>5.1f}, M-start={m_pct:5.1f}%"
        )


if __name__ == "__main__":
    main()
