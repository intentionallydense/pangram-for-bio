#!/usr/bin/env python3
"""Build strictly eval-disjoint (<25%-ID) Wave-7 conditioning inputs targeting 0:1 unpaired AuxNatV26 naturals.

Purpose
-------
In v2.7/v3, ~19k of the 24,466 active training naturals in `round2/natural_aux_hardmine_v26.fasta`
have ZERO `>=25%-ID` synthetic counterparts in Waves 1-6 (including 98.4% of `DarkMatter_Metagenomic`,
80.9% of `Post2021_Temporal`, 57.4% of `Pre2021_InDist`, and 42.3% of `Excised_Domains`).

This script pulls QC-validated AFDB v4/v6 structures across ALL 4 strata (Foldcomp S3 for Swiss-Prot
`Pre2021_InDist` & `Excised_Domains`, plus gzipped AlphaFold DB REST for `DarkMatter_Metagenomic`,
`Post2021_Temporal`, and `TrEMBL_Domain`) and recruits clean homolog clusters from `round2/.natural_build/`
(plus targeted UniRef50 ortholog enrichment for 0-sibling sequence-conditioned targets), allocating
each natural to one of the **9 genuine Waves 1-6 conditioned cells**:

  Structure inverse folding (6 cells; prioritized up to `--max-struct-share 0.70` per stratum):
    - `w7_proteinmpnn`         (ProteinMPNN v_48_020 Message-Passing GNN; 2 shards)
    - `w7_saprot`              (SaProt-650M 3Di-ESM via Foldseek, base 1-pass; 2 shards)
    - `w7_esm_if1`             (ESM-IF1 142M GVP-Transformer; 2 shards)
    - `w7_esm3`                (ESM-3 Open 1.4B Multimodal Transformer, cosine 64-step; 4 shards)
    - `w7_dplm2_invfold`       (DPLM-2 650M Multimodal Discrete Diffusion, 300-step; 4 shards)
    - `w7_poet2_struct`        (PoET-2 182M Structure-Conditioned Transformer; 4 shards)

  Homolog conditioning (3 cells; >=30% per stratum + all non-PDB spillover):
    - `w7_protmamba_qlfix`     (ProtMamba 107M Mamba SSM; 2 shards)
    - `w7_dayhoff_3b_homolog`  (Dayhoff-3B-GR-HM-c Hybrid Jamba/Mamba; 4 shards)
    - `w7_poet2_homolog`       (PoET-2 182M Retrieval Transformer; 4 shards)

Zero-Leakage Guarantees (independently post-verified before exiting)
--------------------------------------------------------------------
Every target `AuxNatV26_*` natural, every recruited sibling homolog, and every extracted/sliced PDB
backbone is verified strictly `<25%-ID` (bidirectional `mmseqs easy-search -s 7.5 -e 1e-2 --max-seqs 5000`,
0 hits with `fident >= 0.25`) against ALL four holdout/eval surfaces:
  1. `round2/natural_strata_12k.fasta`
  2. `round2/.natural_build/sprot_viral_holdout_ref.fasta`
  3. `round2/w55_holdout_clean_lt25.fasta`
  4. All Part-B benchmark synthetics (`sequences_round2`, `sequences_wave3`,
     `sequences_wave4_filtered`, `sequences_wave5_filtered`, plus `sequences/` if present).

Any `AuxNatV26_*` natural that ALREADY hits Waves 5.5-train, Wave 6, or `natural_matched_family_v3.fasta`
(or `v27`) at `>=25%-ID` (`cov >= 0.50`) is also skipped so Wave 7 strictly fills 0:1 unpaired naturals.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import http.client
import json
import multiprocessing
import os
import random
import re
import shutil
import ssl
import statistics
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
INPUTS_CACHE_DIR = ROUND2_DIR / "inputs_cache"
WAVE7_DIR = INPUTS_CACHE_DIR / "wave7"
FOLDCOMP_DB_DIR = NAT_BUILD_DIR / "foldcomp_db"
FOLDCOMP_S3_HOST = "steineggerlab.s3.amazonaws.com"
AFDB_REST_HOST = "alphafold.ebi.ac.uk"
RCSB_HOST = "files.rcsb.org"

sys.path.insert(0, str(ROUND2_DIR))
from common import CANONICAL_AA, MAX_LEN, MIN_LEN, is_valid_synthetic_seq, parse_fasta  # noqa: E402

NAT12K_FASTA = ROUND2_DIR / "natural_strata_12k.fasta"
AUX26_FASTA = ROUND2_DIR / "natural_aux_hardmine_v26.fasta"
AUX26_EXCL_TSV = ROUND2_DIR / "aux_v26_strict_exclusions.tsv"
VIRAL_REF_FASTA = NAT_BUILD_DIR / "sprot_viral_holdout_ref.fasta"
W55_HOLDOUT_FASTA = ROUND2_DIR / "w55_holdout_clean_lt25.fasta"
MATCHED_V27_FASTA = ROUND2_DIR / "natural_matched_family_v27.fasta"
MATCHED_V3_FASTA = ROUND2_DIR / "natural_matched_family_v3.fasta"

STRATA_ORDER = (
    "DarkMatter_Metagenomic",
    "Post2021_Temporal",
    "Excised_Domains",
    "Pre2021_InDist",
)

STRUCT_GENS = ("proteinmpnn", "saprot", "esm_if1", "esm3", "dplm2_invfold", "poet2_struct")
HOMOLOG_GENS = ("protmamba", "dayhoff_homolog", "poet2_homolog")
SEQ_COND_GENS = HOMOLOG_GENS
ALL_GENS = STRUCT_GENS + HOMOLOG_GENS

# Default per-stratum quota shares:
# Prioritizes structure-conditioned models up to 70% of each stratum (split evenly across all 6
# Waves 1-6 structure models = 70%/6 each), with the remaining >=30% (+ any unfilled structure
# quota in structure-scarce strata) split evenly across all 3 Waves 1-6 homolog models (10% each).
DEFAULT_MAX_STRUCT_SHARE: float = 0.70
DEFAULT_CELL_SHARES: Dict[str, float] = {
    "proteinmpnn": 0.70 / 6.0,
    "saprot": 0.70 / 6.0,
    "esm_if1": 0.70 / 6.0,
    "esm3": 0.70 / 6.0,
    "dplm2_invfold": 0.70 / 6.0,
    "poet2_struct": 0.70 / 6.0,
    "protmamba": 0.10,
    "dayhoff_homolog": 0.10,
    "poet2_homolog": 0.10,
}

PART_B_SYN_DIRS = (
    REPO_ROOT / "sequences",
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4_filtered",
    REPO_ROOT / "sequences_wave5_filtered",
)

TRAIN_ONLY_SYN_DIRS = (
    REPO_ROOT / "sequences_wave55_filtered",
    REPO_ROOT / "sequences_wave6_filtered",
)

VIRAL_KEYWORDS = (
    "virus",
    "viral",
    "viridae",
    "phage",
    "bacteriophage",
    "viroid",
    "hiv-1",
    "hiv-2",
    "lentivirus",
    "retrovirus",
    "capsid",
    "virion",
    "provir",
)

THREE_TO_ONE = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

_HTTP_TLS = threading.local()

for _ca_cand in ("/etc/ssl/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt"):
    if os.path.isfile(_ca_cand):
        os.environ.setdefault("SSL_CERT_FILE", _ca_cand)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", _ca_cand)
        break


def _make_ssl_context() -> ssl.SSLContext:
    cafile = os.environ.get("SSL_CERT_FILE")
    if cafile and os.path.isfile(cafile):
        return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


_SSL_CTX = _make_ssl_context()


@dataclass
class AuxTarget:
    aux_id: str
    stratum: str
    acc: str
    seq: str
    seq_sha256: str
    header: str
    source: str = ""
    pdb_code: str = ""
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    parent_len: Optional[int] = None

    @property
    def is_excised_domain(self) -> bool:
        return self.stratum == "Excised_Domains" and self.span_start is not None and self.span_end is not None

    @property
    def span_str(self) -> str:
        if self.span_start is not None and self.span_end is not None:
            return f"{self.span_start}..{self.span_end}"
        return ""


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def find_mmseqs_binary() -> Path:
    cands = [
        NAT_BUILD_DIR / "bin_x86_64" / "mmseqs" / "bin" / "mmseqs",
        NAT_BUILD_DIR / "mmseqs" / "bin" / "mmseqs",
        INPUTS_CACHE_DIR / "bin" / "mmseqs" / "bin" / "mmseqs",
        Path("/usr/local/bin/mmseqs"),
    ]
    env_mm = os.environ.get("MMSEQS_BIN")
    if env_mm:
        cands.insert(0, Path(env_mm))
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    which_mm = shutil.which("mmseqs")
    if which_mm:
        return Path(which_mm)
    raise FileNotFoundError(f"mmseqs binary not found in {cands}")


def write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> int:
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for hdr, seq in records:
            fh.write(f">{hdr}\n{seq}\n")
            n += 1
    return n


def run_mmseqs_search(
    mmseqs_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    min_seq_id: float = 0.25,
    sensitivity: float = 7.5,
    evalue: float = 1e-2,
    max_seqs: int = 5000,
    min_cov: float = 0.0,
    cov_mode: int = 0,
    threads: int = 16,
    key_by_target: bool = False,
) -> Dict[str, Tuple[float, str]]:
    """Return `key_id -> (max_fident, best_partner_id)` for hits with `fident >= min_seq_id`."""
    best: Dict[str, Tuple[float, str]] = {}
    with tempfile.TemporaryDirectory(prefix="w7_mmseqs_") as td_s:
        td = Path(td_s)
        out_tsv = td / "hits.tsv"
        tmp_d = td / "tmp"
        tmp_d.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(mmseqs_bin),
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(out_tsv),
            str(tmp_d),
            "-s",
            f"{sensitivity:.1f}",
            "-e",
            f"{evalue:g}",
            "--min-seq-id",
            f"{min_seq_id:.3f}",
            "--max-seqs",
            str(int(max_seqs)),
            "--format-output",
            "query,target,fident,qcov,tcov",
            "--threads",
            str(max(1, int(threads))),
            "-v",
            "0",
        ]
        if min_cov > 0.0:
            cmd.extend(["-c", f"{min_cov:.3f}", "--cov-mode", str(int(cov_mode))])
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"mmseqs easy-search failed (rc={res.returncode}): {res.stderr.decode(errors='ignore')[:500]}"
            )
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    q_id, t_id = parts[0], parts[1]
                    fid = float(parts[2])
                    if fid > 1.0:
                        fid /= 100.0
                    if fid < min_seq_id:
                        continue
                    k_id, p_id = (t_id, q_id) if key_by_target else (q_id, t_id)
                    prev = best.get(k_id)
                    if prev is None or fid > prev[0] or (fid == prev[0] and p_id < prev[1]):
                        best[k_id] = (fid, p_id)
    return best


def _fasta_residue_count(path: Path) -> int:
    total = 0
    if path.is_file():
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line and line[0] != ">":
                    total += len(line.strip())
    return max(1, total)


def run_mmseqs_bidirectional_max(
    mmseqs_bin: Path,
    query_fasta: Path,
    ref_fasta: Path,
    min_seq_id: float = 0.25,
    evalue: float = 1e-2,
    max_seqs: int = 5000,
    min_cov: float = 0.0,
    cov_mode: int = 0,
    threads: int = 16,
) -> Dict[str, Tuple[float, str]]:
    fwd = run_mmseqs_search(
        mmseqs_bin,
        query_fasta,
        ref_fasta,
        min_seq_id=min_seq_id,
        evalue=evalue,
        max_seqs=max_seqs,
        min_cov=min_cov,
        cov_mode=cov_mode,
        threads=threads,
        key_by_target=False,
    )
    # Normalize reverse E-value by (z_q / z_ref) so Karlin-Altschul bitscore thresholds
    # are strictly batch-size invariant regardless of whether query_fasta is smaller or larger than ref_fasta.
    z_q = _fasta_residue_count(query_fasta)
    z_ref = _fasta_residue_count(ref_fasta)
    rev_evalue = evalue * (float(z_q) / float(z_ref))
    rev = run_mmseqs_search(
        mmseqs_bin,
        ref_fasta,
        query_fasta,
        min_seq_id=min_seq_id,
        evalue=rev_evalue,
        max_seqs=max_seqs,
        min_cov=min_cov,
        cov_mode=cov_mode,
        threads=threads,
        key_by_target=True,
    )
    merged: Dict[str, Tuple[float, str]] = dict(fwd)
    for q_id, (fid, ref_id) in rev.items():
        prev = merged.get(q_id)
        if prev is None or fid > prev[0] or (fid == prev[0] and ref_id < prev[1]):
            merged[q_id] = (fid, ref_id)
    return merged


def load_aux_v26_targets(
    aux_fasta: Path,
    excl_tsv: Optional[Path] = None,
) -> List[AuxTarget]:
    excluded: Set[str] = set()
    if excl_tsv is not None and excl_tsv.is_file():
        with excl_tsv.open("r", encoding="utf-8") as fh:
            rd = csv.DictReader(fh, delimiter="\t")
            for row in rd:
                aid = (row.get("aux26_id") or row.get("aux_id") or next(iter(row.values()), "")).strip()
                if aid:
                    excluded.add(aid)

    targets: List[AuxTarget] = []
    seen_seqs: Set[str] = set()
    for hdr, raw_seq in parse_fasta(aux_fasta):
        seq = raw_seq.strip().upper()
        aid = hdr.split()[0]
        if aid in excluded:
            continue
        if not (MIN_LEN <= len(seq) <= MAX_LEN) or not is_valid_synthetic_seq(seq):
            continue
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        m_st = re.search(r"(?:^|\s)stratum=(\S+)", hdr)
        stratum = m_st.group(1) if m_st else "Unknown"
        m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
        acc = m_acc.group(1).split("-")[0] if m_acc else aid
        m_src = re.search(r"(?:^|\s)source=(\S+)", hdr)
        source = m_src.group(1) if m_src else ""
        m_pdb = re.search(r"(?:^|\s)pdb=(\S+)", hdr)
        pdb_code = m_pdb.group(1) if m_pdb else ""
        m_sp = re.search(r"(?:^|\s)span=(\d+)\.\.(\d+)", hdr)
        sp_s = int(m_sp.group(1)) if m_sp else None
        sp_e = int(m_sp.group(2)) if m_sp else None
        m_pl = re.search(r"(?:^|\s)parent_len=(\d+)", hdr)
        parent_len = int(m_pl.group(1)) if m_pl else None
        targets.append(
            AuxTarget(
                aux_id=aid,
                stratum=stratum,
                acc=acc,
                seq=seq,
                seq_sha256=seq_sha256(seq),
                header=hdr,
                source=source,
                pdb_code=pdb_code,
                span_start=sp_s,
                span_end=sp_e,
                parent_len=parent_len,
            )
        )
    return targets


def collect_unique_seqs_from_dirs(dirs: Sequence[Path]) -> List[Tuple[str, str]]:
    seen: Set[str] = set()
    out: List[Tuple[str, str]] = []
    idx = 0
    for d in dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.fasta")):
            for _, seq in parse_fasta(fp):
                s = seq.strip().upper()
                if len(s) >= 20 and s not in seen:
                    seen.add(s)
                    idx += 1
                    out.append((f"S{idx}_{fp.stem}", s))
    return out


def load_foldcomp_index_readonly() -> Dict[str, Tuple[int, int]]:
    lookup_p = FOLDCOMP_DB_DIR / "afdb_swissprot_v4.lookup"
    index_p = FOLDCOMP_DB_DIR / "afdb_swissprot_v4.index"
    if not lookup_p.is_file() or not index_p.is_file():
        return {}
    id_to_acc: Dict[int, str] = {}
    with lookup_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("AF-") and "-F1-" in parts[1]:
                acc = parts[1][3:].split("-")[0]
                id_to_acc[int(parts[0])] = acc
    spans: Dict[str, Tuple[int, int]] = {}
    with index_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                acc = id_to_acc.get(int(parts[0]))
                if acc is not None:
                    spans[acc] = (int(parts[1]), int(parts[2]))
    return spans


def _get_https_conn(attr_name: str, host: str) -> http.client.HTTPSConnection:
    conn = getattr(_HTTP_TLS, attr_name, None)
    if conn is None:
        conn = http.client.HTTPSConnection(host, timeout=20, context=_SSL_CTX)
        setattr(_HTTP_TLS, attr_name, conn)
    return conn


def _reset_https_conn(attr_name: str) -> None:
    conn = getattr(_HTTP_TLS, attr_name, None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    setattr(_HTTP_TLS, attr_name, None)


def slice_and_validate_pdb_text(
    pdb_text: str,
    expected_seq: str,
    span_start: Optional[int] = None,
    span_end: Optional[int] = None,
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
    plddt_term_bypass: float = 80.0,
) -> Tuple[Optional[str], Dict[str, object]]:
    """Validate an AFDB PDB (full-length or domain-sliced `span_start..span_end`) and emit clean
    1-indexed chain-A PDB text containing all heavy atoms for the target sequence.

    Checks:
      - Exact contiguous residue sequence match against `expected_seq`
      - N, CA, C, O backbone atoms present for every residue (required by ProteinMPNN, ESM-IF1, ESM-3, DPLM-2, PoET-2)
      - `mean_plddt >= min_mean_plddt`
      - Terminal 10-residue low-pLDDT (<50) fraction `<= max_term_disorder`, bypassed when
        `mean_plddt >= plddt_term_bypass` (avoids rejecting well-folded Swiss-Prot proteins that
        simply have a 10-20aa N-terminal signal peptide)
    """
    L = len(expected_seq)
    if span_start is not None and span_end is not None:
        want_start, want_end = int(span_start), int(span_end)
        if want_end - want_start + 1 != L:
            return None, {"valid": False, "reason": "span_len_mismatch"}
    else:
        want_start, want_end = 1, L

    res_atoms: Dict[int, List[str]] = defaultdict(list)
    res_aa: Dict[int, str] = {}
    res_plddt: Dict[int, float] = {}
    res_bb: Dict[int, Set[str]] = defaultdict(set)

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 66:
            continue
        chain = line[21]
        if chain != "A":
            continue
        alt_loc = line[16]
        if alt_loc not in (" ", "A"):
            continue
        try:
            resnum = int(line[22:26].strip())
        except ValueError:
            continue
        if resnum < want_start or resnum > want_end:
            continue
        resname = line[17:20].strip()
        aa = THREE_TO_ONE.get(resname)
        if aa is None:
            return None, {"valid": False, "reason": "noncanonical_res"}
        atom_name = line[12:16].strip()
        if atom_name in ("N", "CA", "C", "O"):
            res_bb[resnum].add(atom_name)
        if atom_name == "CA":
            try:
                plddt = float(line[60:66].strip())
            except ValueError:
                return None, {"valid": False, "reason": "plddt_parse_err"}
            res_aa[resnum] = aa
            res_plddt[resnum] = plddt
        res_atoms[resnum].append(line)

    expected_nums = list(range(want_start, want_end + 1))
    if len(res_aa) != L:
        return None, {"valid": False, "reason": "missing_residues"}
    extracted_seq = "".join(res_aa.get(rn, "?") for rn in expected_nums)
    if extracted_seq != expected_seq:
        return None, {"valid": False, "reason": "seq_mismatch"}
    for rn in expected_nums:
        if not {"N", "CA", "C", "O"}.issubset(res_bb[rn]):
            return None, {"valid": False, "reason": "missing_backbone_atom"}

    plddts = [res_plddt[rn] for rn in expected_nums]
    mean_plddt = float(sum(plddts) / L)
    if mean_plddt < min_mean_plddt:
        return None, {"valid": False, "reason": "low_plddt", "mean_plddt": round(mean_plddt, 2)}

    term_n = min(10, L // 4) if L >= 20 else min(5, L)
    if term_n > 0:
        n_dis = sum(1 for p in plddts[:term_n] if p < 50.0) / term_n
        c_dis = sum(1 for p in plddts[-term_n:] if p < 50.0) / term_n
        term_dis = max(n_dis, c_dis)
        if term_dis > max_term_disorder and mean_plddt < plddt_term_bypass:
            return None, {
                "valid": False,
                "reason": "terminal_disorder",
                "mean_plddt": round(mean_plddt, 2),
                "term_dis": round(term_dis, 3),
            }
    else:
        term_dis = 0.0

    # Emit clean renumbered 1..L chain-A PDB
    out_lines: List[str] = []
    atom_serial = 1
    for new_resnum, old_resnum in enumerate(expected_nums, start=1):
        for raw_line in res_atoms[old_resnum]:
            rebuilt = (
                f"ATOM  {atom_serial:5d}{raw_line[11:16]} {raw_line[17:21]}A"
                f"{new_resnum:4d} {raw_line[27:]}"
            )
            out_lines.append(rebuilt)
            atom_serial += 1
    out_lines.append("END")
    return "\n".join(out_lines) + "\n", {
        "valid": True,
        "mean_plddt": round(mean_plddt, 2),
        "term_dis": round(term_dis, 3),
        "length": L,
    }


def slice_and_validate_rcsb_pdb_text(
    pdb_text: str,
    chain_id: str,
    expected_seq: str,
    max_ca_dist: float = 4.5,
) -> Tuple[Optional[str], Dict[str, object]]:
    """Optional RCSB crystal PDB extractor (kept disabled by default via `--enable-rcsb-fallback`
    so structure conditioning uses 100% AFDB coordinates & real per-residue pLDDTs matching Waves 1-6).
    """
    L = len(expected_seq)
    res_atoms: Dict[str, List[str]] = defaultdict(list)
    res_order: List[str] = []
    res_seen: Set[str] = set()
    res_aa: Dict[str, str] = {}
    res_bb: Dict[str, Set[str]] = defaultdict(set)
    res_ca_xyz: Dict[str, Tuple[float, float, float]] = {}

    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        if line[21] != chain_id:
            continue
        if line[16] not in (" ", "A"):
            continue
        resname = line[17:20].strip()
        aa = THREE_TO_ONE.get(resname)
        if aa is None:
            continue
        rkey = line[22:27]
        if rkey not in res_seen:
            res_seen.add(rkey)
            res_order.append(rkey)
            res_aa[rkey] = aa
        atom_name = line[12:16].strip()
        if atom_name in ("N", "CA", "C", "O"):
            res_bb[rkey].add(atom_name)
        if atom_name == "CA" and rkey not in res_ca_xyz:
            try:
                res_ca_xyz[rkey] = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
        res_atoms[rkey].append(line)

    if len(res_order) < L:
        return None, {"valid": False, "reason": "rcsb_too_short"}

    chain_seq = "".join(res_aa[k] for k in res_order)
    search_from = 0
    matched_keys: Optional[List[str]] = None
    max_ca_dist_sq = max_ca_dist * max_ca_dist
    while True:
        idx = chain_seq.find(expected_seq, search_from)
        if idx < 0:
            break
        cand_keys = res_order[idx : idx + L]
        ok = True
        for i_k, rk in enumerate(cand_keys):
            if not {"N", "CA", "C", "O"}.issubset(res_bb[rk]) or rk not in res_ca_xyz:
                ok = False
                break
            if i_k > 0:
                x0, y0, z0 = res_ca_xyz[cand_keys[i_k - 1]]
                x1, y1, z1 = res_ca_xyz[rk]
                d2 = (x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2
                if d2 > max_ca_dist_sq:
                    ok = False
                    break
        if ok:
            matched_keys = cand_keys
            break
        search_from = idx + 1

    if matched_keys is None:
        return None, {"valid": False, "reason": "rcsb_seq_or_break_mismatch"}

    out_lines: List[str] = []
    atom_serial = 1
    for new_resnum, rkey in enumerate(matched_keys, start=1):
        for raw_line in res_atoms[rkey]:
            padded = raw_line.ljust(66)
            rebuilt = (
                f"ATOM  {atom_serial:5d}{padded[11:16]} {padded[17:21]}A"
                f"{new_resnum:4d} {padded[27:60]}{95.00:6.2f}{padded[66:].rstrip()}"
            )
            out_lines.append(rebuilt)
            atom_serial += 1
    out_lines.append("END")
    return "\n".join(out_lines) + "\n", {
        "valid": True,
        "mean_plddt": 95.0,
        "term_dis": 0.0,
        "length": L,
    }


def fetch_and_extract_rcsb_pdb(
    target: AuxTarget,
    out_pdb_path: Path,
) -> Optional[Dict[str, object]]:
    if not target.pdb_code or "_" not in target.pdb_code:
        return {"valid": False, "reason": "no_pdb_code", "pdb_src": "rcsb"}
    pdb_id, chain_id = target.pdb_code.split("_", 1)
    pdb_id = pdb_id.strip().upper()
    chain_id = chain_id.strip()
    if len(pdb_id) != 4 or len(chain_id) != 1:
        return {"valid": False, "reason": "bad_pdb_code", "pdb_src": "rcsb"}

    pdb_text: Optional[str] = None
    not_found = False
    path_url = f"/download/{pdb_id}.pdb.gz"
    for attempt in range(3):
        try:
            conn = _get_https_conn("rcsb_conn", RCSB_HOST)
            conn.request(
                "GET",
                path_url,
                headers={
                    "Connection": "keep-alive",
                    "User-Agent": "pangram-bio-w7/1.0",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            status = resp.status
            if resp.will_close:
                _reset_https_conn("rcsb_conn")
            if status == 200 and body:
                if body[:2] == b"\x1f\x8b":
                    body = gzip.decompress(body)
                pdb_text = body.decode("utf-8", errors="replace")
                break
            if status == 404:
                not_found = True
                break
            _reset_https_conn("rcsb_conn")
            time.sleep(0.4 * (2 ** attempt))
        except Exception:
            _reset_https_conn("rcsb_conn")
            time.sleep(0.4 * (2 ** attempt))

    if pdb_text is None:
        if not_found:
            return {"valid": False, "reason": "not_in_rcsb", "pdb_src": "rcsb"}
        return None

    clean_pdb, meta = slice_and_validate_rcsb_pdb_text(
        pdb_text, chain_id=chain_id, expected_seq=target.seq
    )
    meta["pdb_src"] = f"rcsb_{pdb_id}_{chain_id}"
    if clean_pdb is not None and meta.get("valid"):
        out_pdb_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_pdb_path.with_suffix(f".pdb.{os.getpid()}.tmp")
        tmp_p.write_text(clean_pdb, encoding="utf-8")
        tmp_p.replace(out_pdb_path)
    return meta


def fetch_and_extract_foldcomp_pdb(
    target: AuxTarget,
    fc_span: Tuple[int, int],
    out_pdb_path: Path,
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
    plddt_term_bypass: float = 80.0,
    s3_key: str = "/foldcomp/afdb_swissprot_v4",
    src_tag: str = "foldcomp",
) -> Optional[Dict[str, object]]:
    """Fetch `.fcz` slice from Foldcomp S3 (`afdb_swissprot_v4` or `afdb_uniprot_v6`), slice/QC, and save PDB."""
    import foldcomp  # type: ignore

    off, length = fc_span
    raw_fcz: Optional[bytes] = None
    for attempt in range(4):
        try:
            conn = _get_https_conn("s3_conn", FOLDCOMP_S3_HOST)
            conn.request(
                "GET",
                s3_key,
                headers={
                    "Range": f"bytes={off}-{off + length - 1}",
                    "Connection": "keep-alive",
                    "User-Agent": "pangram-bio-w7/1.0",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.will_close:
                _reset_https_conn("s3_conn")
            if resp.status in (200, 206) and body:
                raw_fcz = body[:-1] if body.endswith(b"\x00") else body
                break
            _reset_https_conn("s3_conn")
            time.sleep(0.3 * (2 ** attempt))
        except Exception:
            _reset_https_conn("s3_conn")
            time.sleep(0.3 * (2 ** attempt))

    if raw_fcz is None:
        return None
    try:
        _, pdb_text = foldcomp.decompress(raw_fcz)
    except Exception:
        return {"valid": False, "reason": "fcz_decompress_err", "pdb_src": src_tag}

    clean_pdb, meta = slice_and_validate_pdb_text(
        pdb_text,
        expected_seq=target.seq,
        span_start=target.span_start if target.is_excised_domain else None,
        span_end=target.span_end if target.is_excised_domain else None,
        min_mean_plddt=min_mean_plddt,
        max_term_disorder=max_term_disorder,
        plddt_term_bypass=plddt_term_bypass,
    )
    meta["pdb_src"] = src_tag
    if clean_pdb is not None and meta.get("valid"):
        out_pdb_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_pdb_path.with_suffix(f".pdb.{os.getpid()}.tmp")
        tmp_p.write_text(clean_pdb, encoding="utf-8")
        tmp_p.replace(out_pdb_path)
    return meta


_V6_WANTED_COL1: Dict[bytes, str] = {}
_V6_WANTED_INT_IDS: Set[int] = set()


def _iter_lines_in_byte_slice(data_fetcher, s_k: int, e_k: int, total_size: int) -> Iterable[bytes]:
    """Yield every complete line whose starting byte offset lies in `[s_k, e_k)`.

    `data_fetcher(pos, req_end)` yields raw byte chunks starting at `pos` up to `req_end` inclusive.
    """
    if s_k >= e_k or s_k >= total_size:
        return
    req_start = 0 if s_k == 0 else s_k - 1
    req_end = min(total_size - 1, e_k + 511)
    pos = req_start
    skip_first_partial = s_k > 0
    skipped_bytes = 0
    cur_line_start = 0 if s_k == 0 else -1
    buf = b""
    done = False

    while pos <= req_end and not done:
        for chunk in data_fetcher(pos, req_end):
            if not chunk:
                break
            pos += len(chunk)
            buf += chunk
            if skip_first_partial:
                nl0 = buf.find(b"\n")
                if nl0 < 0:
                    skipped_bytes += len(buf)
                    buf = b""
                    continue
                cur_line_start = req_start + skipped_bytes + nl0 + 1
                buf = buf[nl0 + 1 :]
                skip_first_partial = False
            idx = 0
            while cur_line_start < e_k:
                nl = buf.find(b"\n", idx)
                if nl < 0:
                    break
                yield buf[idx:nl]
                cur_line_start += (nl - idx) + 1
                idx = nl + 1
            if idx > 0:
                buf = buf[idx:]
            if cur_line_start >= e_k:
                done = True
                break
    if not done and not skip_first_partial and buf and 0 <= cur_line_start < e_k:
        yield buf


def _s3_range_chunk_generator(s3_key: str, start_pos: int, req_end: int) -> Iterable[bytes]:
    cur = start_pos
    for attempt in range(5):
        if cur > req_end:
            return
        try:
            req = urllib.request.Request(
                f"https://{FOLDCOMP_S3_HOST}{s3_key}",
                headers={
                    "Range": f"bytes={cur}-{req_end}",
                    "User-Agent": "pangram-bio-w7/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=45, context=_SSL_CTX) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    cur += len(chunk)
                    yield chunk
            if cur > req_end:
                return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.5 * (2 ** attempt))


def _scan_v6_lookup_chunk(args_t: Tuple[int, int, int]) -> Dict[int, str]:
    s_k, e_k, total_size = args_t
    wanted = _V6_WANTED_COL1
    found: Dict[int, str] = {}
    for line in _iter_lines_in_byte_slice(
        lambda p, re_end: _s3_range_chunk_generator("/foldcomp/afdb_uniprot_v6.lookup", p, re_end),
        s_k,
        e_k,
        total_size,
    ):
        t1 = line.find(b"\t")
        if t1 <= 0:
            continue
        t2 = line.find(b"\t", t1 + 1)
        col1 = line[t1 + 1 : t2] if t2 > t1 else line[t1 + 1 :]
        acc = wanted.get(col1)
        if acc is not None:
            try:
                found[int(line[:t1])] = acc
            except ValueError:
                pass
    return found


def _scan_v6_index_chunk(args_t: Tuple[int, int, int]) -> Dict[int, Tuple[int, int]]:
    s_k, e_k, total_size = args_t
    wanted_ids = _V6_WANTED_INT_IDS
    found: Dict[int, Tuple[int, int]] = {}
    for line in _iter_lines_in_byte_slice(
        lambda p, re_end: _s3_range_chunk_generator("/foldcomp/afdb_uniprot_v6.index", p, re_end),
        s_k,
        e_k,
        total_size,
    ):
        t1 = line.find(b"\t")
        if t1 <= 0:
            continue
        try:
            iid = int(line[:t1])
        except ValueError:
            continue
        if iid in wanted_ids:
            parts = line[t1 + 1 :].split(b"\t")
            if len(parts) >= 2:
                found[iid] = (int(parts[0]), int(parts[1]))
    return found


def _s3_head_size(s3_key: str) -> int:
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"https://{FOLDCOMP_S3_HOST}{s3_key}",
                method="HEAD",
                headers={"User-Agent": "pangram-bio-w7/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
                return int(resp.headers["Content-Length"])
        except Exception:
            if attempt == 3:
                raise
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"Failed HEAD on {s3_key}")


def resolve_afdb_uniprot_v6_s3_spans(
    wanted_accs: Set[str],
    cache_path: Path,
    workers: int = 16,
) -> Tuple[Dict[str, Tuple[int, int]], Set[str]]:
    """Stream-scan SteineggerLab's `foldcomp/afdb_uniprot_v6.{lookup,index}` on AWS S3 (zero disk bloat,
    zero EBI HTTP 429 rate limits) for `wanted_accs`, caching `{queried_accs, spans}` in `cache_path`.
    """
    global _V6_WANTED_COL1, _V6_WANTED_INT_IDS

    queried_done: Set[str] = set()
    spans_out: Dict[str, Tuple[int, int]] = {}
    if cache_path.is_file():
        try:
            c_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            queried_done = set(c_obj.get("queried_accs", []))
            for k, v in c_obj.get("spans", {}).items():
                if isinstance(v, list) and len(v) == 2:
                    spans_out[k] = (int(v[0]), int(v[1]))
        except Exception:
            queried_done = set()
            spans_out = {}

    missing_accs = {a for a in wanted_accs if a and a not in queried_done}
    if not missing_accs:
        return spans_out, queried_done

    t_s3 = time.time()
    lookup_sz = _s3_head_size("/foldcomp/afdb_uniprot_v6.lookup")
    n_chunks = max(16, int(workers) * 2)
    step_l = (lookup_sz + n_chunks - 1) // n_chunks
    l_tasks = [(i * step_l, min(lookup_sz, (i + 1) * step_l), lookup_sz) for i in range(n_chunks) if i * step_l < lookup_sz]

    _V6_WANTED_COL1 = {f"AF-{acc}-F1-model_v6".encode("ascii"): acc for acc in missing_accs}
    print(
        f"[foldcomp-v6-s3] Streaming afdb_uniprot_v6.lookup ({lookup_sz / 1e9:.2f} GB across {len(l_tasks)} S3 chunks, "
        f"workers={workers}) for {len(missing_accs):,} TrEMBL/fallback accessions..."
    )
    id_to_acc: Dict[int, str] = {}
    mp_ctx = multiprocessing.get_context("fork")
    with mp_ctx.Pool(processes=max(1, int(workers))) as pool:
        for part_map in pool.imap_unordered(_scan_v6_lookup_chunk, l_tasks):
            id_to_acc.update(part_map)
    _V6_WANTED_COL1 = {}
    print(f"  [foldcomp-v6-s3] Matched {len(id_to_acc):,}/{len(missing_accs):,} accessions in lookup ({time.time() - t_s3:.1f}s).")

    if id_to_acc:
        idx_sz = _s3_head_size("/foldcomp/afdb_uniprot_v6.index")
        step_i = (idx_sz + n_chunks - 1) // n_chunks
        i_tasks = [(i * step_i, min(idx_sz, (i + 1) * step_i), idx_sz) for i in range(n_chunks) if i * step_i < idx_sz]
        _V6_WANTED_INT_IDS = set(id_to_acc.keys())
        print(f"[foldcomp-v6-s3] Streaming afdb_uniprot_v6.index ({idx_sz / 1e9:.2f} GB) for {len(id_to_acc):,} matched IDs...")
        with mp_ctx.Pool(processes=max(1, int(workers))) as pool:
            for part_idx in pool.imap_unordered(_scan_v6_index_chunk, i_tasks):
                for iid, sp_pair in part_idx.items():
                    acc_m = id_to_acc.get(iid)
                    if acc_m is not None:
                        spans_out[acc_m] = sp_pair
        _V6_WANTED_INT_IDS = set()
        print(f"  [foldcomp-v6-s3] Resolved {len(spans_out):,} total AFDB v6 byte spans ({time.time() - t_s3:.1f}s).")

    queried_done.update(missing_accs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cp = cache_path.with_suffix(".json.tmp")
    tmp_cp.write_text(
        json.dumps(
            {
                "queried_accs": sorted(queried_done),
                "spans": {k: [v[0], v[1]] for k, v in sorted(spans_out.items())},
            }
        ),
        encoding="utf-8",
    )
    tmp_cp.replace(cache_path)
    return spans_out, queried_done


def fetch_and_extract_afdb_rest_pdb(
    target: AuxTarget,
    out_pdb_path: Path,
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
    plddt_term_bypass: float = 80.0,
) -> Optional[Dict[str, object]]:
    """Fetch AFDB v6/v4 PDB via AlphaFold DB REST (`Accept-Encoding: gzip`), slice/QC, and save PDB."""
    pdb_text: Optional[str] = None
    hit_ver = ""
    not_found_all = True
    for ver in ("v6", "v4"):
        path_url = f"/files/AF-{target.acc}-F1-model_{ver}.pdb"
        for attempt in range(3):
            try:
                conn = _get_https_conn("afdb_conn", AFDB_REST_HOST)
                conn.request(
                    "GET",
                    path_url,
                    headers={
                        "Connection": "keep-alive",
                        "Accept-Encoding": "gzip",
                        "User-Agent": "pangram-bio-w7/1.0",
                    },
                )
                resp = conn.getresponse()
                body = resp.read()
                enc = (resp.getheader("Content-Encoding") or "").lower()
                status = resp.status
                if resp.will_close:
                    _reset_https_conn("afdb_conn")
                if status == 200 and body:
                    if enc == "gzip" or body[:2] == b"\x1f\x8b":
                        body = gzip.decompress(body)
                    pdb_text = body.decode("utf-8", errors="replace")
                    hit_ver = ver
                    not_found_all = False
                    break
                if status == 404:
                    break
                not_found_all = False
                _reset_https_conn("afdb_conn")
                time.sleep(0.4 * (2 ** attempt))
            except Exception:
                not_found_all = False
                _reset_https_conn("afdb_conn")
                time.sleep(0.4 * (2 ** attempt))
        if pdb_text is not None:
            break

    if pdb_text is None:
        if not_found_all:
            return {"valid": False, "reason": "not_in_afdb", "pdb_src": "afdb_rest"}
        return None  # transient network failure -> do not permanently cache as missing

    clean_pdb, meta = slice_and_validate_pdb_text(
        pdb_text,
        expected_seq=target.seq,
        span_start=target.span_start if target.is_excised_domain else None,
        span_end=target.span_end if target.is_excised_domain else None,
        min_mean_plddt=min_mean_plddt,
        max_term_disorder=max_term_disorder,
        plddt_term_bypass=plddt_term_bypass,
    )
    meta["pdb_src"] = f"afdb_rest_{hit_ver}"
    if clean_pdb is not None and meta.get("valid"):
        out_pdb_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_pdb_path.with_suffix(f".pdb.{os.getpid()}.tmp")
        tmp_p.write_text(clean_pdb, encoding="utf-8")
        tmp_p.replace(out_pdb_path)
    return meta


def select_diverse_siblings(
    target_seq: str,
    candidates: Sequence[Tuple[float, str]],
    max_siblings: int = 9,
) -> List[str]:
    """Select up to `max_siblings` diverse homologs (`0.30 <= fident < 0.95`, `<85%` 5-mer Jaccard,
    matching Waves 4-6 `select_diverse_homologs` diversity gate, sorted by length).
    """
    if not candidates:
        return []
    target_ks = {target_seq[i : i + 5] for i in range(len(target_seq) - 4)} if len(target_seq) >= 5 else set()
    chosen_kmers: List[Set[str]] = [target_ks] if target_ks else []
    uniq: List[Tuple[float, str]] = []
    seen = {target_seq}
    for fid, seq in sorted(candidates, key=lambda x: (-x[0], x[1])):
        if seq in seen:
            continue
        if not (MIN_LEN <= len(seq) <= MAX_LEN) or not is_valid_synthetic_seq(seq):
            continue
        ks = {seq[i : i + 5] for i in range(len(seq) - 4)}
        if not ks:
            continue
        too_close = False
        for prev_ks in chosen_kmers:
            inter = len(ks & prev_ks)
            union = len(ks | prev_ks)
            if union > 0 and inter / union > 0.85:
                too_close = True
                break
        if too_close:
            continue
        seen.add(seq)
        chosen_kmers.append(ks)
        uniq.append((fid, seq))

    if len(uniq) > max_siblings:
        step = (len(uniq) - 1) / max(1, max_siblings - 1)
        used_i: Set[int] = set()
        sub: List[Tuple[float, str]] = []
        for k in range(max_siblings):
            idx = min(len(uniq) - 1, int(round(k * step)))
            while idx in used_i and idx + 1 < len(uniq):
                idx += 1
            used_i.add(idx)
            sub.append(uniq[idx])
        uniq = sub

    # Sort selected siblings by length (matching Waves 4-6 `select_diverse_homologs`)
    return [s for _, s in sorted(uniq, key=lambda x: (len(x[1]), x[1]))]


def fetch_uniref50_orthologs_for_targets(
    seed_targets: Sequence[AuxTarget],
    cache_fasta: Path,
    min_clu_size: int = 2,
    max_clu_size: int = 50,
    max_clusters: int = 6000,
    workers: int = 8,
) -> Path:
    """Resolve `UniRef50_*` clusters for 0-sibling targets via UniProt REST and cache non-viral
    `[50, 500]` aa orthologs in `cache_fasta` (matching `build_wave6_inputs.py` enrichment).
    """
    complete_p = cache_fasta.with_suffix(".complete")
    if cache_fasta.is_file() and cache_fasta.stat().st_size > 0 and complete_p.is_file():
        print(f"[uniref50-w7] Reusing cached UniRef50 ortholog pool: {cache_fasta.name}")
        return cache_fasta

    accs = sorted({t.acc for t in seed_targets if t.acc and not t.acc.startswith(("AuxNat", "MGY", "UPI"))})
    if not accs:
        return cache_fasta

    t0 = time.time()
    batches_acc = [accs[i : i + 30] for i in range(0, len(accs), 30)]

    def _lookup_batch(b_accs: List[str]) -> List[str]:
        q = "(" + " OR ".join(f"uniprot_id:{a}" for a in b_accs) + ") AND identity:0.5"
        url = (
            "https://rest.uniprot.org/uniref/search?query="
            + urllib.parse.quote(q)
            + "&fields=id,count&format=tsv&size=60"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-w7/1.0"})
                with urllib.request.urlopen(req, timeout=40, context=_SSL_CTX) as resp:
                    lines = resp.read().decode("utf-8", errors="replace").splitlines()
                out_ids: List[str] = []
                for line in lines[1:]:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2 and parts[0].startswith("UniRef50_"):
                        try:
                            sz = int(parts[1])
                        except ValueError:
                            continue
                        if min_clu_size <= sz <= max_clu_size:
                            out_ids.append(parts[0])
                return out_ids
            except Exception:
                time.sleep(1.0 + attempt)
        return []

    clu_ids: List[str] = []
    seen_clu: Set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for res_ids in ex.map(_lookup_batch, batches_acc):
            for cid in res_ids:
                if cid not in seen_clu:
                    seen_clu.add(cid)
                    clu_ids.append(cid)
    if len(clu_ids) > max_clusters:
        rng_c = random.Random(2026709)
        rng_c.shuffle(clu_ids)
        clu_ids = clu_ids[:max_clusters]
    print(
        f"[uniref50-w7] Resolved {len(clu_ids):,} multi-member UniRef50 clusters from {len(accs):,} "
        f"0-sibling targets ({time.time() - t0:.1f}s); streaming non-viral orthologs..."
    )
    if not clu_ids:
        return cache_fasta

    batches_clu = [clu_ids[i : i + 25] for i in range(0, len(clu_ids), 25)]

    def _stream_clu_batch(b_clus: List[str]) -> List[Tuple[str, str]]:
        q_clu = " OR ".join(f"uniref_cluster_50:{c}" for c in b_clus)
        full_q = f"({q_clu}) AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239)"
        url = (
            "https://rest.uniprot.org/uniprotkb/stream?query="
            + urllib.parse.quote(full_q)
            + "&format=fasta&compressed=true"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-w7/1.0"})
                with urllib.request.urlopen(req, timeout=90, context=_SSL_CTX) as resp:
                    raw_txt = gzip.decompress(resp.read()).decode("utf-8", errors="replace")
                recs: List[Tuple[str, str]] = []
                hdr: Optional[str] = None
                chunks: List[str] = []
                for line in raw_txt.splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith(">"):
                        if hdr is not None:
                            seq = "".join(chunks).upper()
                            h_low = hdr.lower()
                            if (
                                "(fragment)" not in h_low
                                and not any(vk in h_low for vk in VIRAL_KEYWORDS)
                                and MIN_LEN <= len(seq) <= MAX_LEN
                                and is_valid_synthetic_seq(seq)
                            ):
                                tok0 = hdr.split()[0]
                                acc = tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0
                                recs.append((acc, seq))
                        hdr = s[1:].strip()
                        chunks = []
                    else:
                        chunks.append(s)
                if hdr is not None:
                    seq = "".join(chunks).upper()
                    h_low = hdr.lower()
                    if (
                        "(fragment)" not in h_low
                        and not any(vk in h_low for vk in VIRAL_KEYWORDS)
                        and MIN_LEN <= len(seq) <= MAX_LEN
                        and is_valid_synthetic_seq(seq)
                    ):
                        tok0 = hdr.split()[0]
                        acc = tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0
                        recs.append((acc, seq))
                return recs
            except Exception:
                time.sleep(1.5 + attempt)
        return []

    kept_map: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        for batch_recs in ex.map(_stream_clu_batch, batches_clu):
            for acc, seq in batch_recs:
                if acc not in kept_map:
                    kept_map[acc] = seq

    if kept_map:
        cache_fasta.parent.mkdir(parents=True, exist_ok=True)
        tmp_fa = cache_fasta.with_suffix(".fasta.tmp")
        write_fasta(tmp_fa, kept_map.items())
        tmp_fa.replace(cache_fasta)
        complete_p.write_text(f"{len(kept_map)}\n", encoding="utf-8")
        print(f"[uniref50-w7] Cached {len(kept_map):,} UniRef50 orthologs -> {cache_fasta.name} ({time.time() - t0:.1f}s)")
    return cache_fasta


def recruit_clean_siblings(
    targets: Sequence[AuxTarget],
    mmseqs_bin: Path,
    holdout_ref_fastas: Sequence[Path],
    extra_ref_fastas: Sequence[Path] = (),
    threads: int = 16,
    max_siblings: int = 9,
) -> Dict[str, List[str]]:
    """Recruit local + cached UniRef50 non-viral, `<25%-ID` eval-disjoint sibling homologs
    (`0.30 <= id < 0.95`, `c >= 0.70`) across all clean reference FASTAs for each target `AuxNatV26_*`.
    """
    all_local_files: List[Path] = sorted(
        set(
            [
                NAT_BUILD_DIR / "sprot_nonviral_50_500.fasta",
                NAT_BUILD_DIR / "excised_domains_combined_ref.fasta",
                NAT_BUILD_DIR / "uniprot_post2021_temporal_raw_anystart_v2.fasta",
                *NAT_BUILD_DIR.glob("clean_reps_*NonViral*.fasta"),
                *NAT_BUILD_DIR.glob("clean_reps_Pre2021_InDist_*.fasta"),
                *NAT_BUILD_DIR.glob("uniprot_pre2021_sprot_uniref50_homologs*.fasta"),
                *NAT_BUILD_DIR.glob("uniprot_post2021_uniref50_homologs*.fasta"),
                *NAT_BUILD_DIR.glob("uniprot_dark_matter_*.fasta"),
                *extra_ref_fastas,
            ]
        )
    )
    present_files = [p for p in all_local_files if p.is_file() and p.stat().st_size > 0]
    if not targets or not present_files:
        return {}

    raw_sibs_by_aid: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    all_cand_sib_seqs: Dict[str, str] = {}
    seq_to_sib_id: Dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="w7_sibs_") as td_s:
        td = Path(td_s)
        q_fa = td / "q_all.fa"
        write_fasta(q_fa, ((t.aux_id, t.seq) for t in targets))

        t_fa = td / "t_all.fa"
        tid_to_seq: Dict[str, str] = {}
        seen_s: Set[str] = set()
        with t_fa.open("w", encoding="utf-8") as tfh:
            nt = 0
            for fp in present_files:
                for hdr, raw_s in parse_fasta(fp):
                    h_low = hdr.lower()
                    if "(fragment)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                        continue
                    s = raw_s.strip().upper()
                    if not (MIN_LEN <= len(s) <= MAX_LEN) or s in seen_s:
                        continue
                    if not is_valid_synthetic_seq(s):
                        continue
                    seen_s.add(s)
                    nt += 1
                    tid = f"T{nt}"
                    tid_to_seq[tid] = s
                    tfh.write(f">{tid}\n{s}\n")

        if tid_to_seq:
            out_tsv = td / "hits_all.tsv"
            scr = td / "scr_all"
            subprocess.run(
                [
                    str(mmseqs_bin),
                    "easy-search",
                    str(q_fa),
                    str(t_fa),
                    str(out_tsv),
                    str(scr),
                    "-s",
                    "5.7",
                    "-e",
                    "1e-3",
                    "--min-seq-id",
                    "0.30",
                    "-c",
                    "0.70",
                    "--cov-mode",
                    "0",
                    "--max-seqs",
                    "40",
                    "--format-output",
                    "query,target,fident",
                    "--threads",
                    str(max(1, int(threads))),
                    "-v",
                    "0",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            total_edges = 0
            if out_tsv.is_file():
                with out_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 3:
                            continue
                        aid, tid = parts[0], parts[1]
                        fid = float(parts[2])
                        if fid > 1.0:
                            fid /= 100.0
                        if not (0.30 <= fid < 0.95):
                            continue
                        sseq = tid_to_seq.get(tid)
                        if not sseq:
                            continue
                        sid = seq_to_sib_id.get(sseq)
                        if sid is None:
                            sid = f"W7SIB_{len(all_cand_sib_seqs) + 1:06d}"
                            seq_to_sib_id[sseq] = sid
                            all_cand_sib_seqs[sid] = sseq
                        raw_sibs_by_aid[aid].append((fid, sid))
                        total_edges += 1
            print(f"[siblings] Recruited {total_edges:,} raw sibling edges from {len(tid_to_seq):,} clean refs.")

        bad_sib_ids: Set[str] = set()
        valid_holdout_refs = [p for p in holdout_ref_fastas if p.is_file() and p.stat().st_size > 0]
        if all_cand_sib_seqs and valid_holdout_refs:
            sib_fa = td / "all_cand_sibs.fa"
            write_fasta(sib_fa, all_cand_sib_seqs.items())
            for h_ref in valid_holdout_refs:
                flagged = run_mmseqs_bidirectional_max(
                    mmseqs_bin,
                    sib_fa,
                    h_ref,
                    min_seq_id=0.25,
                    evalue=1e-2,
                    max_seqs=5000,
                    threads=threads,
                )
                bad_sib_ids.update(flagged.keys())
            print(
                f"[siblings-screen] Screened {len(all_cand_sib_seqs):,} unique candidate siblings vs "
                f"{len(valid_holdout_refs)} holdout surfaces: dropped {len(bad_sib_ids):,} with >=25%-ID hit."
            )

    clean_sibs: Dict[str, List[str]] = {}
    target_by_aid = {t.aux_id: t for t in targets}
    for aid, edges in raw_sibs_by_aid.items():
        t = target_by_aid.get(aid)
        if t is None:
            continue
        clean_cands = [(fid, all_cand_sib_seqs[sid]) for fid, sid in edges if sid not in bad_sib_ids]
        picked = select_diverse_siblings(t.seq, clean_cands, max_siblings=max_siblings)
        if picked:
            clean_sibs[aid] = picked
    return clean_sibs


def _largest_remainder_quotas(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    """Compute exact integer quotas summing to `total` via Hamilton / largest-remainder rounding."""
    keys = list(weights.keys())
    if total <= 0 or not keys:
        return {k: 0 for k in keys}
    tot_w = sum(max(0.0, weights[k]) for k in keys)
    if tot_w <= 0.0:
        return {k: 0 for k in keys}
    raw = {k: total * (max(0.0, weights[k]) / tot_w) for k in keys}
    quotas = {k: int(raw[k]) for k in keys}
    rem = total - sum(quotas.values())
    if rem > 0:
        order = sorted(keys, key=lambda k: (raw[k] - quotas[k], weights[k], k), reverse=True)
        for k in order[:rem]:
            quotas[k] += 1
    return quotas


def _split_length_stratified(items: Sequence[AuxTarget], k: int) -> Tuple[List[AuxTarget], List[AuxTarget]]:
    """Select exactly `k` items evenly across a length-sorted list using a Bresenham accumulator."""
    n = len(items)
    if k <= 0:
        return [], list(items)
    if k >= n:
        return list(items), []
    picked: List[AuxTarget] = []
    rest: List[AuxTarget] = []
    acc = n // 2
    for item in items:
        acc += k
        if acc >= n and len(picked) < k:
            acc -= n
            picked.append(item)
        else:
            rest.append(item)
    return picked, rest


def allocate_targets_to_generators(
    targets: Sequence[AuxTarget],
    pdb_valid_meta: Dict[str, Dict[str, object]],
    clean_sibs: Optional[Dict[str, Sequence[str]]] = None,
    cell_shares: Optional[Dict[str, float]] = None,
    max_struct_share: Optional[float] = None,
    seed: int = 2026707,
) -> Dict[str, List[AuxTarget]]:
    """Per-stratum allocation across the 9 Waves 1-6 conditioned cells:
      - Structure (6 cells): `proteinmpnn`, `saprot`, `esm_if1`, `esm3`, `dplm2_invfold`, `poet2_struct`
      - Homolog   (3 cells): `protmamba`, `dayhoff_homolog`, `poet2_homolog`

    For each natural stratum independently:
      1. Prioritize structure-conditioned models for QC-valid PDB targets up to `max_struct_share`
         (default `0.70` = 70% of the stratum):
           - If fewer valid PDBs exist than the 70% cap (e.g. `DarkMatter_Metagenomic`, `Post2021_Temporal`),
             100% of available valid PDBs are routed to the 6 structure cells.
           - If more valid PDBs exist than the 70% cap (e.g. `Pre2021_InDist`, `Excised_Domains`),
             0-sibling PDB targets go to structure first and sibling-rich surplus PDB targets spill
             cleanly into the 3 homolog cells so >=30% of every stratum feeds homolog models with
             rich multi-sequence clusters.
      2. Distribute structure targets evenly across the 6 structure cells (preserving Q(L)) and
         homolog targets evenly across the 3 homolog cells (preserving Q(L)).
    """
    if cell_shares is None:
        s_share = DEFAULT_MAX_STRUCT_SHARE if max_struct_share is None else float(max_struct_share)
        if not (0.0 <= s_share <= 1.0):
            raise ValueError(f"max_struct_share must be in [0.0, 1.0], got {s_share}")
        h_share = max(0.0, 1.0 - s_share)
        shares_in = {
            **{k: s_share / len(STRUCT_GENS) for k in STRUCT_GENS},
            **{k: (h_share / len(HOMOLOG_GENS) if h_share > 0 else 1.0 / len(HOMOLOG_GENS)) for k in HOMOLOG_GENS},
        }
    else:
        shares_in = dict(cell_shares)
        if set(shares_in.keys()) != set(ALL_GENS):
            raise ValueError(f"cell_shares must have keys {ALL_GENS}, got {sorted(shares_in.keys())}")
        if max_struct_share is not None:
            s_share = float(max_struct_share)
            cur_s = sum(shares_in[k] for k in STRUCT_GENS)
            cur_h = sum(shares_in[k] for k in HOMOLOG_GENS)
            for k in STRUCT_GENS:
                shares_in[k] = (shares_in[k] / cur_s * s_share) if cur_s > 0 else (s_share / len(STRUCT_GENS))
            for k in HOMOLOG_GENS:
                shares_in[k] = (
                    (shares_in[k] / cur_h * (1.0 - s_share))
                    if cur_h > 0
                    else ((1.0 - s_share) / len(HOMOLOG_GENS))
                )

    rng = random.Random(seed)
    sib_ids: Set[str] = {aid for aid, sl in (clean_sibs or {}).items() if sl}
    assigned: Dict[str, List[AuxTarget]] = {k: [] for k in ALL_GENS}

    def _assign_exact_quotas(items: List[AuxTarget], quotas: Dict[str, int]) -> None:
        rem = {k: int(q) for k, q in quotas.items() if int(q) > 0}
        if not items or not rem:
            return
        assert sum(rem.values()) == len(items), f"Quota sum {sum(rem.values())} != {len(items)}"
        weights = {k: float(q) for k, q in rem.items()}
        cur = {k: 0.0 for k in rem}
        for item in items:
            active = [k for k, r in rem.items() if r > 0]
            tot_w = sum(weights[k] for k in active)
            for k in active:
                cur[k] += weights[k]
            best_k = max(active, key=lambda k: (cur[k], rem[k], -len(assigned[k]), k))
            cur[best_k] -= tot_w
            rem[best_k] -= 1
            assigned[best_k].append(item)

    by_st: Dict[str, List[AuxTarget]] = defaultdict(list)
    for t in targets:
        by_st[t.stratum].append(t)

    strata_seq = list(STRATA_ORDER) + sorted(st for st in by_st.keys() if st not in STRATA_ORDER)

    for st in strata_seq:
        st_items = list(by_st.get(st, []))
        if not st_items:
            continue
        tie = {t.aux_id: rng.random() for t in st_items}
        st_items.sort(key=lambda t: (len(t.seq), tie[t.aux_id]))

        if max_struct_share is not None and float(max_struct_share) >= 1.0:
            struct_quota_cap = len(st_items)
        else:
            q_all = _largest_remainder_quotas(len(st_items), shares_in)
            struct_quota_cap = sum(q_all[k] for k in STRUCT_GENS)

        struct_cands = [t for t in st_items if t.aux_id in pdb_valid_meta]
        seq_only_cands = [t for t in st_items if t.aux_id not in pdb_valid_meta]

        if len(struct_cands) <= struct_quota_cap:
            routed_struct = list(struct_cands)
            surplus_struct: List[AuxTarget] = []
        else:
            # Prefer routing 0-sibling PDB targets to structure first so sibling-having surplus
            # PDB targets enrich the homolog-conditioned cells!
            struct_no_sib = [t for t in struct_cands if t.aux_id not in sib_ids]
            struct_with_sib = [t for t in struct_cands if t.aux_id in sib_ids]
            if len(struct_no_sib) >= struct_quota_cap:
                routed_struct, rem_no_sib = _split_length_stratified(struct_no_sib, struct_quota_cap)
                surplus_struct = rem_no_sib + struct_with_sib
            else:
                need_more = struct_quota_cap - len(struct_no_sib)
                picked_sib, surplus_struct = _split_length_stratified(struct_with_sib, need_more)
                routed_struct = struct_no_sib + picked_sib

        routed_hom = sorted(seq_only_cands + surplus_struct, key=lambda t: (len(t.seq), tie[t.aux_id]))

        if routed_struct:
            struct_weights = {k: (shares_in[k] if sum(shares_in[g] for g in STRUCT_GENS) > 0 else 1.0) for k in STRUCT_GENS}
            q_struct = _largest_remainder_quotas(len(routed_struct), struct_weights)
            routed_struct.sort(key=lambda t: (len(t.seq), tie[t.aux_id]))
            _assign_exact_quotas(routed_struct, q_struct)

        if routed_hom:
            hom_weights = {k: (shares_in[k] if sum(shares_in[g] for g in HOMOLOG_GENS) > 0 else 1.0) for k in HOMOLOG_GENS}
            q_hom = _largest_remainder_quotas(len(routed_hom), hom_weights)
            _assign_exact_quotas(routed_hom, q_hom)

    return assigned


def shard_round_robin_by_length(items: Sequence[AuxTarget], n_shards: int) -> List[List[AuxTarget]]:
    """Distribute items across `n_shards` so every shard has identical length and stratum balance."""
    ordered = sorted(items, key=lambda t: (t.stratum, len(t.seq), t.aux_id))
    shards: List[List[AuxTarget]] = [[] for _ in range(n_shards)]
    for i, item in enumerate(ordered):
        shards[i % n_shards].append(item)
    return shards


def main() -> None:
    default_shares_csv = ",".join(f"{DEFAULT_CELL_SHARES[k]:.4f}" for k in ALL_GENS)
    ap = argparse.ArgumentParser(
        description="Build strictly eval-disjoint (<25%-ID) 9-cell Wave-7 conditioning inputs for 0:1 unpaired AuxNatV26 naturals."
    )
    ap.add_argument("--out-dir", type=Path, default=WAVE7_DIR)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026707)
    ap.add_argument("--max-siblings", type=int, default=9)
    ap.add_argument(
        "--max-struct-share",
        type=float,
        default=DEFAULT_MAX_STRUCT_SHARE,
        help="Maximum fraction of each natural stratum routed to the 6 structure-conditioned models (default: 0.70).",
    )
    ap.add_argument(
        "--cell-shares",
        type=str,
        default=None,
        help=f"Optional explicit comma-separated weights for all 9 cells ({','.join(ALL_GENS)}); default uses --max-struct-share ({default_shares_csv}).",
    )
    ap.add_argument("--min-plddt", type=float, default=70.0)
    ap.add_argument("--max-term-disorder", type=float, default=0.50)
    ap.add_argument(
        "--plddt-term-bypass",
        type=float,
        default=80.0,
        help="Bypass terminal_disorder rejection when global mean_plddt >= this threshold (protects folded signal-peptide proteins).",
    )
    ap.add_argument("--pdb-workers", type=int, default=24)
    ap.add_argument("--skip-pdb-fetch", action="store_true", help="Skip Foldcomp/AFDB network fetches (use cached PDBs only).")
    ap.add_argument("--no-afdb-rest", action="store_true", help="Disable AFDB REST fetching for DarkMatter/Post2021/TrEMBL_Domain/Foldcomp fallbacks.")
    ap.add_argument("--enable-rcsb-fallback", action="store_true", help="Opt-in RCSB crystal PDB fallback (off by default to keep 100%% AFDB pLDDT parity with Waves 1-6).")
    ap.add_argument("--no-uniref-fetch", action="store_true", help="Skip UniRef50 REST ortholog lookup for 0-sibling targets.")
    ap.add_argument("--max-darkmatter", type=int, default=0, help="Optional cap on DarkMatter_Metagenomic targets (0 = all).")
    ap.add_argument("--max-post2021", type=int, default=0, help="Optional cap on Post2021_Temporal targets (0 = all).")
    ap.add_argument("--max-excised", type=int, default=0, help="Optional cap on Excised_Domains targets (0 = all).")
    ap.add_argument("--max-pre2021", type=int, default=0, help="Optional cap on Pre2021_InDist targets (0 = all).")
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdbs_dir = out_dir / "pdbs"
    pdbs_dir.mkdir(parents=True, exist_ok=True)
    qc_cache_path = out_dir / ".afdb_qc_cache_w7.json"
    uniref_cache_fasta = out_dir / ".uniref50_w7_orthologs_cache.fasta"

    mmseqs_bin = find_mmseqs_binary()
    print(f"[w7-inputs] Using MMseqs2: {mmseqs_bin} (threads={args.threads})")

    cell_shares: Optional[Dict[str, float]] = None
    if args.cell_shares:
        share_vals = tuple(float(x.strip()) for x in args.cell_shares.split(","))
        if len(share_vals) != len(ALL_GENS) or any(x < 0 for x in share_vals) or sum(share_vals) <= 0:
            raise ValueError(f"--cell-shares must be {len(ALL_GENS)} non-negative floats, got {args.cell_shares}")
        cell_shares = {k: v for k, v in zip(ALL_GENS, share_vals)}

    # 1. Load active AuxNatV26 pool
    all_aux = load_aux_v26_targets(AUX26_FASTA, AUX26_EXCL_TSV)
    st_init = Counter(t.stratum for t in all_aux)
    print(f"[w7-inputs] Loaded {len(all_aux):,} active AuxNatV26 naturals: {dict(st_init)}")

    # 2. Screen AuxNatV26 strictly `<25%-ID` against ALL holdouts + Waves 1-6 synthetics + matched naturals
    with tempfile.TemporaryDirectory(prefix="w7_screen_") as td_s:
        td = Path(td_s)
        aux_fa = td / "aux_all.fa"
        write_fasta(aux_fa, ((t.aux_id, t.seq) for t in all_aux))

        part_b_recs = collect_unique_seqs_from_dirs(PART_B_SYN_DIRS)
        train_syn_recs = collect_unique_seqs_from_dirs(TRAIN_ONLY_SYN_DIRS)
        part_b_fa = td / "part_b_syn.fa"
        train_syn_fa = td / "train_only_syn.fa"
        write_fasta(part_b_fa, part_b_recs)
        write_fasta(train_syn_fa, train_syn_recs)

        already_matched_nat_recs: List[Tuple[str, str]] = []
        seen_mn: Set[str] = set()
        for mn_fp in (MATCHED_V3_FASTA, MATCHED_V27_FASTA):
            if mn_fp.is_file():
                for i_m, (_, s_m) in enumerate(parse_fasta(mn_fp), 1):
                    su_m = s_m.strip().upper()
                    if su_m and su_m not in seen_mn:
                        seen_mn.add(su_m)
                        already_matched_nat_recs.append((f"mn_{i_m}", su_m))
        matched_nat_fa = td / "already_matched_nat.fa"
        if already_matched_nat_recs:
            write_fasta(matched_nat_fa, already_matched_nat_recs)

        print(
            f"[w7-inputs] Collected {len(part_b_recs):,} unique Part-B synthetics, "
            f"{len(train_syn_recs):,} unique Wave-5.5/6 synthetics, and "
            f"{len(already_matched_nat_recs):,} already-paired v2.7/v3 naturals."
        )

        holdout_recs: List[Tuple[str, str]] = []
        seen_h: Set[str] = set()
        for label, fp in (
            ("nat12k", NAT12K_FASTA),
            ("viral", VIRAL_REF_FASTA),
            ("w55h", W55_HOLDOUT_FASTA),
        ):
            if not fp.is_file():
                raise FileNotFoundError(f"Required holdout reference missing: {fp}")
            for i, (_, s) in enumerate(parse_fasta(fp), 1):
                su = s.strip().upper()
                if su and su not in seen_h:
                    seen_h.add(su)
                    holdout_recs.append((f"{label}_{i}", su))
        for i, (_, su) in enumerate(part_b_recs, 1):
            if su not in seen_h:
                seen_h.add(su)
                holdout_recs.append((f"partb_{i}", su))
        combined_holdout_fa = td / "combined_holdout_ref.fa"
        write_fasta(combined_holdout_fa, holdout_recs)
        print(f"[w7-inputs] Combined strict holdout ref (nat12k + viral + w55h + Part-B): {len(holdout_recs):,} seqs")

        hits_nat12k = run_mmseqs_bidirectional_max(mmseqs_bin, aux_fa, NAT12K_FASTA, min_seq_id=0.25, threads=args.threads)
        hits_viral = run_mmseqs_bidirectional_max(mmseqs_bin, aux_fa, VIRAL_REF_FASTA, min_seq_id=0.25, threads=args.threads)
        hits_w55h = run_mmseqs_bidirectional_max(mmseqs_bin, aux_fa, W55_HOLDOUT_FASTA, min_seq_id=0.25, threads=args.threads)
        hits_partb = run_mmseqs_bidirectional_max(mmseqs_bin, aux_fa, part_b_fa, min_seq_id=0.25, threads=args.threads)
        hits_train_syn = run_mmseqs_bidirectional_max(
            mmseqs_bin, aux_fa, train_syn_fa, min_seq_id=0.25, min_cov=0.50, cov_mode=0, threads=args.threads
        )
        hits_matched_nat = (
            run_mmseqs_bidirectional_max(
                mmseqs_bin, aux_fa, matched_nat_fa, min_seq_id=0.25, min_cov=0.50, cov_mode=0, threads=args.threads
            )
            if already_matched_nat_recs
            else {}
        )

        drop_reasons: Counter[str] = Counter()
        unpaired_targets: List[AuxTarget] = []
        for t in all_aux:
            if t.aux_id in hits_nat12k:
                drop_reasons["hits_nat12k"] += 1
            elif t.aux_id in hits_viral:
                drop_reasons["hits_viral"] += 1
            elif t.aux_id in hits_w55h:
                drop_reasons["hits_w55_holdout"] += 1
            elif t.aux_id in hits_partb:
                drop_reasons["already_paired_or_partb"] += 1
            elif t.aux_id in hits_train_syn:
                drop_reasons["already_paired_w55_w6"] += 1
            elif t.aux_id in hits_matched_nat:
                drop_reasons["already_in_matched_nat_v3"] += 1
            else:
                unpaired_targets.append(t)

        print(
            f"[w7-inputs] Surviving strictly 0:1 unpaired & all-folds eval-safe AuxNatV26 targets: "
            f"{len(unpaired_targets):,}/{len(all_aux):,} (drops={dict(drop_reasons)})"
        )
        for st in STRATA_ORDER:
            n_st = sum(1 for t in unpaired_targets if t.stratum == st)
            print(f"  {st:25s}: {n_st:6,d}")

        caps = {
            "DarkMatter_Metagenomic": args.max_darkmatter,
            "Post2021_Temporal": args.max_post2021,
            "Excised_Domains": args.max_excised,
            "Pre2021_InDist": args.max_pre2021,
        }
        if any(v > 0 for v in caps.values()):
            rng_cap = random.Random(args.seed + 11)
            capped: List[AuxTarget] = []
            for st in STRATA_ORDER:
                sub = [t for t in unpaired_targets if t.stratum == st]
                cap_n = caps[st]
                if cap_n > 0 and len(sub) > cap_n:
                    sub.sort(key=lambda t: (len(t.seq), rng_cap.random()))
                    step = len(sub) / cap_n
                    sub = [sub[min(len(sub) - 1, int(i * step))] for i in range(cap_n)]
                capped.extend(sub)
            unpaired_targets = capped
            print(f"[w7-inputs] After CLI stratum caps: {len(unpaired_targets):,} targets.")

        # 3. Fetch & QC AFDB structures across ALL 4 strata FIRST so we know which non-PDB targets need UniRef50 siblings:
        fc_spans = load_foldcomp_index_readonly()
        qc_cache: Dict[str, Dict[str, object]] = {}
        if qc_cache_path.is_file():
            try:
                qc_cache = json.loads(qc_cache_path.read_text(encoding="utf-8"))
            except Exception:
                qc_cache = {}

        pdb_valid_meta: Dict[str, Dict[str, object]] = {}
        to_fetch_fc: List[Tuple[AuxTarget, Tuple[int, int], Path]] = []
        to_fetch_rest: List[Tuple[AuxTarget, Path]] = []
        fc_fallback_reasons = {"seq_mismatch", "missing_residues", "fcz_decompress_err", "missing_backbone_atom"}

        for t in unpaired_targets:
            pdb_path = pdbs_dir / f"{t.aux_id}.pdb"
            cached = qc_cache.get(t.aux_id)
            if cached is not None:
                is_rcsb_cached = str(cached.get("pdb_src", "")).startswith("rcsb")
                if cached.get("valid") and pdb_path.is_file() and pdb_path.stat().st_size > 200:
                    if not is_rcsb_cached or args.enable_rcsb_fallback:
                        pdb_valid_meta[t.aux_id] = cached
                        continue
                if (
                    cached.get("reason") == "terminal_disorder"
                    and float(cached.get("mean_plddt", 0.0)) >= args.plddt_term_bypass
                ):
                    cached = None
                elif not is_rcsb_cached:
                    continue
            if args.skip_pdb_fetch:
                continue
            sp = fc_spans.get(t.acc)
            if sp is not None:
                to_fetch_fc.append((t, sp, pdb_path))
            elif not args.no_afdb_rest:
                to_fetch_rest.append((t, pdb_path))

        def _save_qc_cache() -> None:
            tmp_c = qc_cache_path.with_suffix(".json.tmp")
            tmp_c.write_text(json.dumps(qc_cache), encoding="utf-8")
            tmp_c.replace(qc_cache_path)

        if to_fetch_fc:
            print(f"[w7-inputs] Fetching & QC-slicing {len(to_fetch_fc):,} Swiss-Prot PDBs via Foldcomp S3 (workers={args.pdb_workers})...")
            done_n, valid_n, fc_fallback_n = 0, 0, 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.pdb_workers))) as ex:
                fut_map = {
                    ex.submit(
                        fetch_and_extract_foldcomp_pdb,
                        t,
                        sp,
                        p,
                        args.min_plddt,
                        args.max_term_disorder,
                        args.plddt_term_bypass,
                    ): (t, p)
                    for t, sp, p in to_fetch_fc
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    t, p = fut_map[fut]
                    done_n += 1
                    try:
                        meta = fut.result()
                    except Exception as exc:
                        meta = {"valid": False, "reason": f"exc:{type(exc).__name__}"}
                    if meta is not None and meta.get("valid"):
                        qc_cache[t.aux_id] = meta
                        pdb_valid_meta[t.aux_id] = meta
                        valid_n += 1
                    elif not args.no_afdb_rest and (meta is None or str(meta.get("reason", "")) in fc_fallback_reasons):
                        to_fetch_rest.append((t, p))
                        fc_fallback_n += 1
                    elif meta is not None:
                        qc_cache[t.aux_id] = meta
                    if done_n % 1000 == 0 or done_n == len(to_fetch_fc):
                        _save_qc_cache()
                        print(
                            f"  [foldcomp] {done_n:,}/{len(to_fetch_fc):,} -> {valid_n:,} QC-valid "
                            f"(queued {fc_fallback_n:,} for AFDB REST v6 fallback, {time.time() - t0:.1f}s)"
                        )
            if len(to_fetch_fc) >= 50 and valid_n == 0 and len(pdb_valid_meta) == 0:
                raise RuntimeError(
                    f"0/{len(to_fetch_fc):,} Foldcomp S3 Swiss-Prot PDB fetches succeeded — "
                    "aborting instead of silently falling back with 0 structures (check network/SSL)."
                )

        if to_fetch_rest:
            # Resolve non-Swiss-Prot / fallback accessions via SteineggerLab's `foldcomp/afdb_uniprot_v6` S3 bundle
            # first so bulk TrEMBL/DarkMatter/Post2021 lookups never suffer EBI `alphafold.ebi.ac.uk` HTTP 429 limits.
            v6_spans_cache = out_dir / ".afdb_uniprot_v6_spans.json"
            need_v6_accs = {t.acc for t, _ in to_fetch_rest if t.acc}
            v6_spans, v6_queried = resolve_afdb_uniprot_v6_s3_spans(
                need_v6_accs,
                cache_path=v6_spans_cache,
                workers=min(16, max(4, int(args.threads))),
            )
            to_fetch_v6_s3: List[Tuple[AuxTarget, Tuple[int, int], Path]] = []
            rem_rest: List[Tuple[AuxTarget, Path]] = []
            not_in_v6_n = 0
            for t, p in to_fetch_rest:
                sp6 = v6_spans.get(t.acc)
                if sp6 is not None:
                    to_fetch_v6_s3.append((t, sp6, p))
                elif t.acc in v6_queried:
                    qc_cache[t.aux_id] = {"valid": False, "reason": "not_in_afdb", "pdb_src": "foldcomp_v6"}
                    not_in_v6_n += 1
                else:
                    rem_rest.append((t, p))
            if not_in_v6_n:
                _save_qc_cache()
                print(f"  [foldcomp-v6-s3] Marked {not_in_v6_n:,} accessions absent from AFDB v6 (`not_in_afdb`).")

            if to_fetch_v6_s3:
                print(
                    f"[w7-inputs] Fetching & QC-validating {len(to_fetch_v6_s3):,} TrEMBL/fallback PDBs via "
                    f"Foldcomp S3 `afdb_uniprot_v6` (workers={args.pdb_workers})..."
                )
                done_n, valid_n = 0, 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.pdb_workers))) as ex:
                    fut_map = {
                        ex.submit(
                            fetch_and_extract_foldcomp_pdb,
                            t,
                            sp6,
                            p,
                            args.min_plddt,
                            args.max_term_disorder,
                            args.plddt_term_bypass,
                            "/foldcomp/afdb_uniprot_v6",
                            "foldcomp_v6",
                        ): t
                        for t, sp6, p in to_fetch_v6_s3
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        t = fut_map[fut]
                        done_n += 1
                        try:
                            meta = fut.result()
                        except Exception:
                            meta = None
                        if meta is not None:
                            qc_cache[t.aux_id] = meta
                            if meta.get("valid"):
                                pdb_valid_meta[t.aux_id] = meta
                                valid_n += 1
                        if done_n % 500 == 0 or done_n == len(to_fetch_v6_s3):
                            _save_qc_cache()
                            print(
                                f"  [foldcomp-v6-s3] {done_n:,}/{len(to_fetch_v6_s3):,} -> {valid_n:,} QC-valid "
                                f"({time.time() - t0:.1f}s)"
                            )
            to_fetch_rest = rem_rest

        if to_fetch_rest:
            print(
                f"[w7-inputs] Fetching & QC-validating {len(to_fetch_rest):,} PDBs via AFDB REST v6 "
                f"(DarkMatter/Post2021/TrEMBL_Domain/Foldcomp fallbacks, workers={args.pdb_workers})..."
            )
            done_n, valid_n = 0, 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.pdb_workers))) as ex:
                fut_map = {
                    ex.submit(
                        fetch_and_extract_afdb_rest_pdb,
                        t,
                        p,
                        args.min_plddt,
                        args.max_term_disorder,
                        args.plddt_term_bypass,
                    ): t
                    for t, p in to_fetch_rest
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    t = fut_map[fut]
                    done_n += 1
                    try:
                        meta = fut.result()
                    except Exception:
                        meta = None
                    if meta is not None:
                        qc_cache[t.aux_id] = meta
                        if meta.get("valid"):
                            pdb_valid_meta[t.aux_id] = meta
                            valid_n += 1
                    if done_n % 1000 == 0 or done_n == len(to_fetch_rest):
                        _save_qc_cache()
                        print(f"  [afdb-rest] {done_n:,}/{len(to_fetch_rest):,} -> {valid_n:,} QC-valid ({time.time() - t0:.1f}s)")

        if not args.skip_pdb_fetch and args.enable_rcsb_fallback:
            to_fetch_rcsb: List[Tuple[AuxTarget, Path]] = []
            for t in unpaired_targets:
                if t.aux_id in pdb_valid_meta or not t.pdb_code:
                    continue
                cached = qc_cache.get(t.aux_id)
                if cached is not None and str(cached.get("pdb_src", "")).startswith("rcsb"):
                    continue
                to_fetch_rcsb.append((t, pdbs_dir / f"{t.aux_id}.pdb"))
            if to_fetch_rcsb:
                print(f"[w7-inputs] Fetching opt-in RCSB crystal PDB fallback for {len(to_fetch_rcsb):,} targets...")
                done_n, valid_n = 0, 0
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(1, int(args.pdb_workers)))) as ex:
                    fut_map = {ex.submit(fetch_and_extract_rcsb_pdb, t, p): t for t, p in to_fetch_rcsb}
                    for fut in concurrent.futures.as_completed(fut_map):
                        t = fut_map[fut]
                        done_n += 1
                        try:
                            meta = fut.result()
                        except Exception:
                            meta = None
                        if meta is not None:
                            if meta.get("valid"):
                                qc_cache[t.aux_id] = meta
                                pdb_valid_meta[t.aux_id] = meta
                                valid_n += 1
                            elif t.aux_id not in qc_cache:
                                qc_cache[t.aux_id] = meta
                        if done_n % 200 == 0 or done_n == len(to_fetch_rcsb):
                            _save_qc_cache()
                            print(f"  [rcsb-fallback] {done_n:,}/{len(to_fetch_rcsb):,} -> {valid_n:,} QC-valid ({time.time() - t0:.1f}s)")

        for st in STRATA_ORDER:
            n_st = sum(1 for t in unpaired_targets if t.stratum == st)
            n_ok = sum(1 for t in unpaired_targets if t.stratum == st and t.aux_id in pdb_valid_meta)
            print(f"  [pdbs] {st:25s}: {n_ok:5,d}/{n_st:5,d} ({100.0 * n_ok / max(1, n_st):4.1f}%) QC-valid AFDB PDBs ready")

        # 4. Recruit clean local sibling homologs + enrich 0-sibling non-PDB targets from UniRef50 REST
        holdout_surface_fastas: List[Path] = [NAT12K_FASTA, VIRAL_REF_FASTA, W55_HOLDOUT_FASTA, part_b_fa]
        extra_sib_fastas: List[Path] = [uniref_cache_fasta] if uniref_cache_fasta.is_file() else []
        clean_sibs = recruit_clean_siblings(
            unpaired_targets,
            mmseqs_bin=mmseqs_bin,
            holdout_ref_fastas=holdout_surface_fastas,
            extra_ref_fastas=extra_sib_fastas,
            threads=args.threads,
            max_siblings=args.max_siblings,
        )
        if not args.no_uniref_fetch and not uniref_cache_fasta.with_suffix(".complete").is_file():
            orphan_non_pdb = [
                t for t in unpaired_targets if t.aux_id not in pdb_valid_meta and len(clean_sibs.get(t.aux_id, [])) < 2
            ]
            if orphan_non_pdb:
                fetch_uniref50_orthologs_for_targets(orphan_non_pdb, uniref_cache_fasta, workers=8)
                if uniref_cache_fasta.is_file():
                    clean_sibs = recruit_clean_siblings(
                        unpaired_targets,
                        mmseqs_bin=mmseqs_bin,
                        holdout_ref_fastas=holdout_surface_fastas,
                        extra_ref_fastas=[uniref_cache_fasta],
                        threads=args.threads,
                        max_siblings=args.max_siblings,
                    )
        for st in STRATA_ORDER:
            sub = [t for t in unpaired_targets if t.stratum == st]
            with_s = sum(1 for t in sub if t.aux_id in clean_sibs)
            print(f"  [siblings] {st:25s}: {with_s:5,d}/{len(sub):5,d} have >=1 clean sibling homolog")

        # 5. Per-stratum allocation across the 9 Waves 1-6 conditioned generators (<=70% structure priority)
        assigned = allocate_targets_to_generators(
            unpaired_targets,
            pdb_valid_meta=pdb_valid_meta,
            clean_sibs=clean_sibs,
            cell_shares=cell_shares,
            max_struct_share=args.max_struct_share,
            seed=args.seed,
        )

        # 6. Write sharded JSONs (28 balanced shards across 9 cells: 4 shards for slow/1.4B+ cells, 2 for fast cells)
        shard_layout = [
            ("proteinmpnn", "struct_proteinmpnn_w7", ("a", "b"), "struct"),
            ("saprot", "struct_saprot_w7", ("a", "b"), "struct"),
            ("esm_if1", "struct_esm_if1_w7", ("a", "b"), "struct"),
            ("esm3", "struct_esm3_w7", ("a", "b", "c", "d"), "struct"),
            ("dplm2_invfold", "struct_dplm2_invfold_w7", ("a", "b", "c", "d"), "struct"),
            ("poet2_struct", "struct_poet2_w7", ("a", "b", "c", "d"), "struct"),
            ("protmamba", "clusters_protmamba_w7", ("a", "b"), "homolog"),
            ("dayhoff_homolog", "clusters_dayhoff_w7", ("a", "b", "c", "d"), "homolog"),
            ("poet2_homolog", "clusters_poet2_w7", ("a", "b", "c", "d"), "homolog"),
        ]

        # Clear stale JSON shards from prior runs with different layouts
        for old_jp in out_dir.glob("*.json"):
            if not old_jp.name.startswith("."):
                old_jp.unlink()

        used_pdb_files: List[Path] = []
        used_sib_seqs: Dict[str, str] = {}
        manifest_rows: List[Dict[str, object]] = []
        written_json_summary: List[Tuple[str, int, Counter[str], float]] = []

        for gen_key, prefix, suffixes, kind in shard_layout:
            items = assigned[gen_key]
            shards = shard_round_robin_by_length(items, len(suffixes))
            for sfx, shard_items in zip(suffixes, shards):
                jpath = out_dir / f"{prefix}_{sfx}.json"
                records_out: List[Dict[str, object]] = []
                st_c: Counter[str] = Counter()
                for t in shard_items:
                    st_c[t.stratum] += 1
                    if kind == "homolog":
                        sibs = clean_sibs.get(t.aux_id, [])
                        # Sort all cluster members (siblings + target_nat) by length matching Waves 4-6 JSONs
                        hom_list = sorted(list(sibs) + [t.seq], key=lambda s: (len(s), s))
                        for s_i, sseq in enumerate(sibs, 1):
                            if sseq not in used_sib_seqs:
                                used_sib_seqs[sseq] = f"w7sib_{t.aux_id}_{s_i}"
                        records_out.append(
                            {
                                "cluster_id": t.aux_id,
                                "aux_id": t.aux_id,
                                "stratum": t.stratum,
                                "acc": t.acc,
                                "span": t.span_str,
                                "nat_seq": t.seq,
                                "nat_seq_sha256": t.seq_sha256,
                                "target_len": len(t.seq),
                                "n_siblings": len(sibs),
                                "homologs": hom_list,
                            }
                        )
                    else:
                        meta = pdb_valid_meta[t.aux_id]
                        pdb_rel = f"pdbs/{t.aux_id}.pdb"
                        pdb_abs = out_dir / pdb_rel
                        if not pdb_abs.is_file():
                            raise FileNotFoundError(f"Expected extracted PDB missing: {pdb_abs}")
                        used_pdb_files.append(pdb_abs)
                        records_out.append(
                            {
                                "aux_id": t.aux_id,
                                "acc": t.acc,
                                "stratum": t.stratum,
                                "is_excised_domain": bool(t.is_excised_domain),
                                "span": t.span_str,
                                "pdb_relpath": pdb_rel,
                                "pdb_src": str(meta.get("pdb_src", "")),
                                "length": len(t.seq),
                                "mean_plddt": float(meta.get("mean_plddt", 0.0)),
                                "native_seq": t.seq,
                                "nat_seq_sha256": t.seq_sha256,
                            }
                        )
                    manifest_rows.append(
                        {
                            "aux_id": t.aux_id,
                            "stratum": t.stratum,
                            "acc": t.acc,
                            "len": len(t.seq),
                            "nat_seq_sha256": t.seq_sha256,
                            "assigned_generator": gen_key,
                            "assigned_shard": jpath.name,
                            "conditioning": kind,
                            "n_siblings": len(clean_sibs.get(t.aux_id, [])) if kind == "homolog" else 0,
                            "has_pdb": 1 if kind == "struct" else 0,
                            "span": t.span_str,
                        }
                    )
                jpath.write_text(json.dumps(records_out), encoding="utf-8")
                med_l = statistics.median([len(t.seq) for t in shard_items]) if shard_items else 0.0
                written_json_summary.append((jpath.name, len(records_out), st_c, med_l))

        sib_ref_gz = out_dir / "w7_sibling_homologs_ref.fasta.gz"
        with gzip.open(sib_ref_gz, "wt", encoding="utf-8", newline="\n") as gfh:
            for sseq, shdr in used_sib_seqs.items():
                gfh.write(f">{shdr}\n{sseq}\n")

        pdb_tar_gz = out_dir / "w7_pdbs.tar.gz"
        with tarfile.open(pdb_tar_gz, "w:gz") as tf:
            for p_abs in sorted(set(used_pdb_files)):
                tf.add(p_abs, arcname=f"pdbs/{p_abs.name}")
        print(f"[w7-inputs] Packed {len(set(used_pdb_files)):,} assigned PDBs -> {pdb_tar_gz} ({pdb_tar_gz.stat().st_size / 1e6:.2f} MB)")

        manifest_tsv = out_dir / "w7_target_manifest.tsv"
        m_cols = [
            "aux_id", "stratum", "acc", "len", "nat_seq_sha256",
            "assigned_generator", "assigned_shard", "conditioning",
            "n_siblings", "has_pdb", "span",
        ]
        with manifest_tsv.open("w", encoding="utf-8", newline="\n") as mfh:
            w = csv.DictWriter(mfh, fieldnames=m_cols, delimiter="\t", lineterminator="\n")
            w.writeheader()
            for row in sorted(manifest_rows, key=lambda r: str(r["aux_id"])):
                w.writerow(row)

        # 7. Independent post-write MMseqs2 zero-leakage verification
        print("[w7-inputs] Running independent post-write MMseqs2 (-s 7.5, fident >= 0.25) leakage verification...")
        emitted_fa = td / "emitted_w7_all.fa"
        seen_e: Set[str] = set()
        n_emitted = 0
        with emitted_fa.open("w", encoding="utf-8") as efh:
            for jp in sorted(out_dir.glob("*.json")):
                if jp.name.startswith("."):
                    continue
                entries = json.loads(jp.read_text(encoding="utf-8"))
                for e in entries:
                    for s in e.get("homologs", []):
                        if s not in seen_e:
                            seen_e.add(s)
                            n_emitted += 1
                            efh.write(f">E{n_emitted}\n{s}\n")
                    ns = e.get("native_seq") or e.get("nat_seq")
                    if ns and ns not in seen_e:
                        seen_e.add(ns)
                        n_emitted += 1
                        efh.write(f">E{n_emitted}\n{ns}\n")

        verify_counts: Dict[str, int] = {}
        for v_label, v_ref in (
            ("natural_strata_12k", NAT12K_FASTA),
            ("sprot_viral_holdout", VIRAL_REF_FASTA),
            ("w55_holdout_clean_lt25", W55_HOLDOUT_FASTA),
            ("part_b_synthetics", part_b_fa),
        ):
            vhits = run_mmseqs_bidirectional_max(
                mmseqs_bin, emitted_fa, v_ref, min_seq_id=0.25, evalue=1e-2, max_seqs=5000, threads=args.threads
            )
            verify_counts[v_label] = len(vhits)
            print(f"  [verify] emitted ({n_emitted:,} unique seqs) vs {v_label:24s}: {len(vhits)} hits")
            if len(vhits) > 0:
                raise RuntimeError(f"LEAKAGE CHECK FAILED: {len(vhits)} hits >=25%-ID vs {v_label}!")

    # 8. Write README provenance
    n_struct_tot = sum(len(assigned[k]) for k in STRUCT_GENS)
    n_hom_tot = sum(len(assigned[k]) for k in HOMOLOG_GENS)
    readme_lines = [
        "# Wave 7 Matched-Natural Conditioning Inputs (`round2/inputs_cache/wave7/`)",
        "",
        "Built deterministically and independently leak-verified by `round2/build_wave7_matched_nat_inputs.py`.",
        "Targets strictly `0:1` unpaired training naturals in `round2/natural_aux_hardmine_v26.fasta` across all 4 strata,",
        f"prioritizing **6 Waves 1-6 structure-conditioned models** up to `{args.max_struct_share:.0%}` per stratum,",
        "with remaining targets distributed across the **3 Waves 1-6 homolog-conditioned models**.",
        "",
        "## Headline Summary",
        f"- Active `AuxNatV26` audited: `{len(all_aux):,}`",
        f"- Eligible `0:1` unpaired & all-folds eval-safe targets allocated: **`{len(unpaired_targets):,}`**",
        f"  - Structure inverse-folding (`6` cells, max `{args.max_struct_share:.0%}`/stratum): **`{n_struct_tot:,}`** (`{100.0 * n_struct_tot / max(1, len(unpaired_targets)):.1f}%`)",
        f"  - Homolog conditioning (`3` cells): **`{n_hom_tot:,}`** (`{100.0 * n_hom_tot / max(1, len(unpaired_targets)):.1f}%`)",
        f"  - Drop audit: `{dict(drop_reasons)}`",
        f"- Clean sibling homologs written (`w7_sibling_homologs_ref.fasta.gz`): `{len(used_sib_seqs):,}`",
        f"- QC-validated AFDB structures packed (`w7_pdbs.tar.gz`): `{len(set(used_pdb_files)):,}`",
        "",
        "## Per-Generator Allocation",
        "| Generator | Kind | Total | DarkMatter | Post2021 | Excised_Domains | Pre2021 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gen_key in ALL_GENS:
        items = assigned[gen_key]
        c = Counter(t.stratum for t in items)
        kind_s = "structure" if gen_key in STRUCT_GENS else "homolog"
        readme_lines.append(
            f"| `{gen_key}` | `{kind_s}` | {len(items):,} | {c['DarkMatter_Metagenomic']:,} | "
            f"{c['Post2021_Temporal']:,} | {c['Excised_Domains']:,} | {c['Pre2021_InDist']:,} |"
        )
    readme_lines += [
        "",
        "## Per-Shard Artifacts",
        "| File | Targets | Median Len | Strata Breakdown |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for fname, cnt, st_c, med_l in written_json_summary:
        readme_lines.append(f"| `{fname}` | {cnt:,} | {med_l:.1f} | `{dict(st_c)}` |")
    readme_lines += [
        "",
        "## Independent Post-Write MMseqs2 (`-s 7.5 -e 1e-2 --max-seqs 5000`, bidirectional `fident >= 0.25`) Audit",
    ]
    for v_label, v_cnt in verify_counts.items():
        readme_lines.append(f"- `{v_label}`: **`{v_cnt}` hits**")
    readme_lines += [
        "",
        "## Reproduction Command",
        "```bash",
        f"/home/iodide/projects/pangram-bio/.venv/bin/python {Path(__file__).resolve()}",
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wave-7 matched-natural inputs built & verified in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
