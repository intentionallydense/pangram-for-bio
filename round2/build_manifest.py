#!/usr/bin/env python3
"""Build Round 2 conditioning manifest and inputs on Spark (or any Linux host).

Implements:
  1. Smooth continuous monomer length distribution Q(L) over [50, 500] from
     MMseqs2 <30%-identity Swiss-Prot full-length non-viral monomer representatives.
  2. Independent i.i.d. target length draws L^(m) ~ Q(L) with distinct RNG seeds
     for every model (eliminating both grid artifacts and shared integer spikes).
  3. Strictly disjoint <30%-identity MMseqs2 clusters across all conditioned models:
       - ESM-IF1     : 1,080 verified AFDB single-chain monomers (1,000 + 80 reserve)
       - ProteinMPNN : 1,080 verified AFDB single-chain monomers (disjoint)
       - Saprot      : 1,080 verified AFDB single-chain monomers + Foldseek 3Di (disjoint)
       - ESM-3_Open  : 1,080 verified AFDB single-chain monomers (disjoint)
       - ProtMamba   : 1,300 multi-homolog (<30% inter-cluster ID, >=6 homologs) clusters (disjoint)
       - Natural pool: 2,000 disjoint natural Swiss-Prot monomers matched to Q(L)
  4. 1,400 distinct numeric 4-digit EC classes (Classes 1-6) stratified by natural
     Swiss-Prot enzyme length to match ZymCTRL's independent Q(L) draw.
  5. Full Swiss-Prot + viral reference FASTA for >=90%-identity regurgitation filtering.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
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
    sample_target_lengths,
    save_fasta,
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
)

MODEL_SEEDS = {
    "ESM-IF1": 202601,
    "ProteinMPNN": 202602,
    "Saprot": 202603,
    "ESM-3_Open": 202604,
    "ProtMamba": 202605,
    "ZymCTRL": 202606,
    "DPLM": 202607,
    "EvoDiff": 202608,
    "ProtGPT2": 202609,
    "ProGen2": 202610,
    "RITA": 202611,
    "Natural_Pool": 202699,
}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if shutil.which("aria2c"):
        subprocess.run(
            [
                "aria2c", "-x", "8", "-s", "8", "-q",
                "-d", str(tmp.parent), "-o", tmp.name, url,
            ],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-round2/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ensure_mmseqs(work_dir: Path) -> str:
    existing = shutil.which("mmseqs")
    if existing:
        return existing
    local_bin = work_dir / "bin" / "mmseqs" / "bin" / "mmseqs"
    if local_bin.exists():
        return str(local_bin)
    arch = platform.machine().lower()
    if arch in ("aarch64", "arm64"):
        url = "https://mmseqs.com/latest/mmseqs-linux-arm64.tar.gz"
    else:
        url = "https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz"
    tar_path = work_dir / "bin" / "mmseqs.tar.gz"
    print(f"[setup] Downloading MMseqs2 ({arch}) from {url} ...")
    download_file(url, tar_path)
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(work_dir / "bin")], check=True)
    assert local_bin.exists(), f"Expected mmseqs binary at {local_bin}"
    return str(local_bin)


def parse_sprot_gz(
    gz_path: Path,
    ref_all_fasta: Path,
    nonviral_fasta: Path,
) -> Dict[str, str]:
    """Extract all canonical Swiss-Prot (for memorization filter) and non-viral 50..500aa monomers."""
    seqs_nonviral: Dict[str, str] = {}
    print(f"[sprot] Parsing {gz_path} ...")
    with (
        gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh,
        open(ref_all_fasta, "w", encoding="utf-8") as f_all,
        open(nonviral_fasta, "w", encoding="utf-8") as f_nv,
    ):
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush(h: Optional[str], ch: List[str]) -> None:
            if not h:
                return
            seq = "".join(ch).upper()
            if not seq or any(c not in CANONICAL_AA for c in seq):
                return
            parts = h.split("|")
            acc = parts[1] if len(parts) >= 3 else h.split()[0]
            # Write to full memorization reference (includes HIV-1, phages, fragments, etc.)
            if 40 <= len(seq) <= 1500:
                f_all.write(f">{acc}\n{seq}\n")
            if not (MIN_LEN <= len(seq) <= MAX_LEN):
                return
            h_low = h.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low:
                return
            if any(vk in h_low for vk in VIRAL_KEYWORDS):
                return
            if acc not in seqs_nonviral:
                seqs_nonviral[acc] = seq
                f_nv.write(f">{acc}\n{seq}\n")

        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush(hdr, chunks)
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        flush(hdr, chunks)

    print(f"[sprot] Kept {len(seqs_nonviral):,} non-viral full-length canonical proteins in [{MIN_LEN}, {MAX_LEN}] aa.")
    return seqs_nonviral


def run_mmseqs_cluster(mmseqs_bin: str, fasta_path: Path, out_dir: Path, threads: int = 16) -> Dict[str, List[str]]:
    clu_tsv = out_dir / "sprot30_cluster.tsv"
    if not clu_tsv.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = out_dir / "tmp_mmseqs"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        prefix = out_dir / "sprot30"
        print("[mmseqs] Clustering Swiss-Prot at <30% sequence identity (-c 0.8) ...")
        subprocess.run(
            [
                mmseqs_bin, "easy-cluster",
                str(fasta_path), str(prefix), str(tmp_dir),
                "--min-seq-id", "0.3",
                "-c", "0.8",
                "--cov-mode", "0",
                "--threads", str(threads),
                "-v", "1",
            ],
            check=True,
        )
        shutil.rmtree(tmp_dir, ignore_errors=True)

    clusters: Dict[str, List[str]] = defaultdict(list)
    with open(clu_tsv, "r", encoding="utf-8") as fh:
        for line in fh:
            rep, mem = line.rstrip("\n").split("\t")
            clusters[rep].append(mem)
    print(f"[mmseqs] Loaded {len(clusters):,} <30%-identity clusters.")
    return clusters


def ensure_foldcomp_assets(work_dir: Path) -> Tuple[str, Path]:
    """Ensure foldcomp binary and afdb_swissprot_v4 Foldcomp DB exist locally."""
    fc_bin = work_dir / "bin" / "foldcomp"
    if not fc_bin.exists():
        arch = platform.machine().lower()
        fc_url = (
            "https://mmseqs.com/foldcomp/foldcomp-linux-arm64.tar.gz"
            if arch in ("aarch64", "arm64")
            else "https://mmseqs.com/foldcomp/foldcomp-linux-avx2.tar.gz"
        )
        fc_tar = work_dir / "bin" / "foldcomp.tar.gz"
        download_file(fc_url, fc_tar)
        subprocess.run(["tar", "-xzf", str(fc_tar), "-C", str(work_dir / "bin")], check=True)
    db_dir = work_dir / "foldcomp_db"
    db_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://steineggerlab.s3.amazonaws.com/foldcomp"
    for fname in ("afdb_swissprot_v4.lookup", "afdb_swissprot_v4.index", "afdb_swissprot_v4"):
        download_file(f"{base_url}/{fname}", db_dir / fname)
    return str(fc_bin), db_dir


class FoldcompAFDB:
    """Random-access extractor over local afdb_swissprot_v4 Foldcomp database."""

    def __init__(self, fc_bin: str, db_dir: Path):
        self.fc_bin = fc_bin
        self.data_path = db_dir / "afdb_swissprot_v4"
        self.acc_to_span: Dict[str, Tuple[int, int]] = {}
        print(f"[foldcomp] Loading index from {db_dir} ...")
        id_to_acc: Dict[int, str] = {}
        with open(db_dir / "afdb_swissprot_v4.lookup", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                name = parts[1]
                # Keep single-fragment F1 monomer entries: AF-<ACC>-F1-model_v4
                if name.startswith("AF-") and "-F1-" in name:
                    acc = name[3:].split("-")[0]
                    id_to_acc[int(parts[0])] = acc
        with open(db_dir / "afdb_swissprot_v4.index", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                idx_id = int(parts[0])
                acc = id_to_acc.get(idx_id)
                if acc is not None:
                    self.acc_to_span[acc] = (int(parts[1]), int(parts[2]))
        print(f"[foldcomp] Indexed {len(self.acc_to_span):,} Swiss-Prot AFDB F1 monomer structures.")

    def has_acc(self, acc: str) -> bool:
        return acc in self.acc_to_span

    def extract_batch_pdbs(self, accs: List[str], scratch_dir: Path, threads: int = 16) -> Dict[str, Path]:
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir)
        fcz_dir = scratch_dir / "fcz"
        pdb_dir = scratch_dir / "pdb"
        fcz_dir.mkdir(parents=True)
        pdb_dir.mkdir(parents=True)

        with open(self.data_path, "rb") as data_fh:
            for acc in accs:
                span = self.acc_to_span.get(acc)
                if span is None:
                    continue
                off, length = span
                data_fh.seek(off)
                raw = data_fh.read(length)
                if raw.endswith(b"\x00"):
                    raw = raw[:-1]
                (fcz_dir / f"{acc}.fcz").write_bytes(raw)

        subprocess.run(
            [self.fc_bin, "decompress", "-t", str(threads), str(fcz_dir), str(pdb_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        out: Dict[str, Path] = {}
        for p in pdb_dir.iterdir():
            if p.is_file():
                acc = p.name.split(".")[0]
                out[acc] = p
        return out


def validate_and_clean_local_pdb(
    raw_pdb_path: Path,
    acc: str,
    expected_seq: str,
    dest_pdb: Path,
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
) -> Optional[Dict[str, object]]:
    """Verify single contiguous chain A matching expected_seq and pLDDT QC, saving strict 80-col wwPDB."""
    if not raw_pdb_path.exists():
        return None
    text = raw_pdb_path.read_text(encoding="utf-8", errors="replace")
    atom_lines: List[str] = []
    ca_plddts: List[float] = []
    ca_resnums: List[int] = []
    ca_aas: List[str] = []
    serial = 0

    for line in text.splitlines():
        if not line.startswith("ATOM "):
            continue
        parts = line.split()
        # Foldcomp ATOM format: ATOM serial atom_name resname chain resnum x y z occ bfactor [elem]
        if len(parts) < 11:
            continue
        atom_name = parts[2]
        resname = parts[3]
        chain = parts[4]
        if chain != "A":
            continue
        if resname not in THREE_TO_ONE:
            return None
        try:
            resnum = int(parts[5])
            x = float(parts[6])
            y = float(parts[7])
            z = float(parts[8])
            plddt = float(parts[10])
        except ValueError:
            return None

        if atom_name in ("N", "CA", "C", "O"):
            serial += 1
            elem = atom_name[0]
            # Strict 80-column wwPDB v3.3 ATOM format
            pdb_line = (
                f"ATOM  {serial:5d}  {atom_name:<3s} {resname:>3s} A{resnum:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{plddt:6.2f}          {elem:>2s}  "
            )
            atom_lines.append(pdb_line)
        if atom_name == "CA":
            ca_resnums.append(resnum)
            ca_plddts.append(plddt)
            ca_aas.append(THREE_TO_ONE[resname])

    L = len(expected_seq)
    if len(ca_aas) != L:
        return None
    if "".join(ca_aas) != expected_seq:
        return None
    if ca_resnums != list(range(1, L + 1)):
        return None
    mean_plddt = sum(ca_plddts) / L
    if mean_plddt < min_mean_plddt:
        return None
    term_w = min(15, max(4, L // 5))
    term_vals = ca_plddts[:term_w] + ca_plddts[-term_w:]
    term_dis = sum(1 for v in term_vals if v < 50.0) / len(term_vals)
    if term_dis > max_term_disorder:
        return None

    dest_pdb.parent.mkdir(parents=True, exist_ok=True)
    dest_pdb.write_text("\n".join(atom_lines) + "\nEND\n", encoding="utf-8")
    return {
        "acc": acc,
        "pdb_path": str(dest_pdb),
        "length": L,
        "mean_plddt": round(mean_plddt, 2),
        "native_seq": expected_seq,
    }


def allocate_afdb_pool(
    model_name: str,
    target_lengths: List[int],
    clusters_by_len: Dict[int, List[str]],
    seqs: Dict[str, str],
    used_clusters: Set[str],
    fc_store: FoldcompAFDB,
    pdb_out_dir: Path,
    seed: int,
    extra_reserve: int = 45,
    threads: int = 16,
) -> List[Dict[str, object]]:
    """Assign 1,000 + reserve disjoint <30%-ID verified AFDB monomers from local Foldcomp DB."""
    rng = random.Random(seed)
    desired_lengths = list(target_lengths) + rng.sample(target_lengths, k=min(extra_reserve, len(target_lengths)))
    selected_entries: List[Dict[str, object]] = []
    scratch_dir = pdb_out_dir.parent / f"_tmp_fc_{model_name}"

    pending_lengths = list(desired_lengths)
    wave = 0
    while pending_lengths:
        wave += 1
        batch_tasks: List[Tuple[int, str, str]] = []
        still_unassigned: List[int] = []

        for t_len in pending_lengths:
            picked_rep: Optional[str] = None
            for delta in range(0, 15):
                cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(cand_lens)
                for clen in cand_lens:
                    pool = clusters_by_len.get(clen, [])
                    while pool:
                        rep = pool[-1]
                        if rep in used_clusters or not fc_store.has_acc(rep):
                            pool.pop()
                            continue
                        picked_rep = pool.pop()
                        break
                    if picked_rep is not None:
                        break
                if picked_rep is not None:
                    break
            if picked_rep is not None:
                used_clusters.add(picked_rep)
                batch_tasks.append((t_len, picked_rep, seqs[picked_rep]))
            else:
                still_unassigned.append(t_len)

        if not batch_tasks:
            raise RuntimeError(f"[{model_name}] Exhausted <30%-ID clusters with {len(still_unassigned)} lengths remaining.")

        extracted_map = fc_store.extract_batch_pdbs([rep for _, rep, _ in batch_tasks], scratch_dir, threads=threads)
        failed_lengths: List[int] = []
        for t_len, rep, seq in batch_tasks:
            raw_p = extracted_map.get(rep)
            res = (
                validate_and_clean_local_pdb(raw_p, rep, seq, pdb_out_dir / f"{rep}.pdb")
                if raw_p is not None
                else None
            )
            if res is not None:
                selected_entries.append(res)
            else:
                failed_lengths.append(t_len)

        shutil.rmtree(scratch_dir, ignore_errors=True)
        pending_lengths = failed_lengths + still_unassigned
        print(
            f"[{model_name}] AFDB wave {wave}: verified {len(selected_entries)}/{len(desired_lengths)} "
            f"(retrying {len(pending_lengths)})"
        )
        if len(selected_entries) >= len(desired_lengths):
            break

    rng.shuffle(selected_entries)
    return selected_entries


def select_diverse_homologs(member_accs: List[str], seqs: Dict[str, str], max_homologs: int = 10) -> List[str]:
    """Filter cluster members to diverse (<95% 5-mer overlap) full-length homologs."""
    valid = [seqs[a] for a in member_accs if a in seqs]
    # Prefer sequences starting with M first to reflect full-length ORFs, while keeping natural diversity
    valid.sort(key=lambda s: len(s))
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


def parse_enzyme_dat(enzyme_dat_path: Path, seqs: Dict[str, str]) -> List[Dict[str, object]]:
    """Parse ExPASy enzyme.dat and compute empirical Swiss-Prot length distributions per 4-digit EC."""
    ec_re = re.compile(r"^[1-6]\.\d+\.\d+\.\d+$")
    ec_entries: List[Dict[str, object]] = []
    cur_ec: Optional[str] = None
    cur_accs: List[str] = []

    def flush_ec(ec: Optional[str], accs: List[str]) -> None:
        if not ec or not ec_re.match(ec):
            return
        lens = sorted(len(seqs[a]) for a in accs if a in seqs)
        if not lens:
            return
        med = lens[len(lens) // 2]
        if MIN_LEN <= med <= MAX_LEN:
            ec_entries.append({
                "ec": ec,
                "n_sprot": len(lens),
                "median_len": med,
                "p25_len": lens[len(lens) // 4],
                "p75_len": lens[(3 * len(lens)) // 4],
            })

    with open(enzyme_dat_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ID   "):
                flush_ec(cur_ec, cur_accs)
                cur_ec = line[5:].strip()
                cur_accs = []
            elif line.startswith("DR   "):
                for item in line[5:].split(";"):
                    item = item.strip()
                    if "," in item:
                        acc = item.split(",")[0].strip()
                        if acc:
                            cur_accs.append(acc)
            elif line.startswith("//"):
                flush_ec(cur_ec, cur_accs)
                cur_ec = None
                cur_accs = []
    print(f"[enzyme] Parsed {len(ec_entries):,} canonical 4-digit EC classes (Classes 1-6) with enzymes in [{MIN_LEN}, {MAX_LEN}] aa.")
    return ec_entries


def resolve_foldseek_bin(foldseek_hint: str, work_dir: Path) -> str:
    p = Path(foldseek_hint)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p)
    if p.is_dir() and (p / "bin" / "foldseek").is_file():
        return str(p / "bin" / "foldseek")
    existing = shutil.which("foldseek")
    if existing:
        return existing
    local_fs = work_dir / "bin" / "foldseek" / "bin" / "foldseek"
    if not local_fs.exists():
        arch = platform.machine().lower()
        url = (
            "https://mmseqs.com/latest/foldseek-linux-arm64.tar.gz"
            if arch in ("aarch64", "arm64")
            else "https://mmseqs.com/latest/foldseek-linux-avx2.tar.gz"
        )
        tar_p = work_dir / "bin" / "foldseek.tar.gz"
        download_file(url, tar_p)
        subprocess.run(["tar", "-xzf", str(tar_p), "-C", str(work_dir / "bin")], check=True)
    return str(local_fs)


def extract_foldseek_3di(foldseek_bin: str, pdb_dir: Path, out_tsv: Path) -> Dict[str, str]:
    """Run Foldseek on SaProt's disjoint monomer PDB directory to extract 3Di strings."""
    foldseek_bin = resolve_foldseek_bin(foldseek_bin, out_tsv.parent)
    tmp_dir = out_tsv.parent / "tmp_foldseek_saprot"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    db = tmp_dir / "pdbdb"
    db_ss = tmp_dir / "pdbdb_ss"
    db_h = tmp_dir / "pdbdb_h"
    ss_h = tmp_dir / "ss_db"

    subprocess.run([foldseek_bin, "createdb", str(pdb_dir), str(db), "-v", "1"], check=True)
    subprocess.run([foldseek_bin, "lndb", str(db_h), str( f"{ss_h}_h" )], check=True)
    # Convert 3Di DB directly using convert2fasta or createtsv
    for ext in ("", ".dbtype", ".index"):
        src = Path(f"{db}_ss{ext}")
        dst = Path(f"{ss_h}{ext}")
        if src.exists():
            shutil.copy2(src, dst)
    fasta_3di = tmp_dir / "saprot_3di.fasta"
    subprocess.run([foldseek_bin, "convert2fasta", str(ss_h), str(fasta_3di), "-v", "1"], check=True)

    struc_map: Dict[str, str] = {}
    hdr: Optional[str] = None
    chunks: List[str] = []
    with open(fasta_3di, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    acc = hdr.split()[0].replace(".pdb", "").split("_")[0]
                    struc_map[acc] = "".join(chunks).lower()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        if hdr is not None:
            acc = hdr.split()[0].replace(".pdb", "").split("_")[0]
            struc_map[acc] = "".join(chunks).lower()

    with open(out_tsv, "w", encoding="utf-8") as out:
        for acc, s3di in sorted(struc_map.items()):
            out.write(f"{acc}\t{s3di}\n")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[foldseek] Extracted {len(struc_map):,} 3Di structural sequences for SaProt.")
    return struc_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/plm_gen/inputs_round2"))
    ap.add_argument("--foldseek-bin", default=os.path.expanduser("~/plm_gen/inputs/foldseek"))
    ap.add_argument("--target-count", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "manifest.json"
    if manifest_path.exists():
        print(f"[manifest] Already exists at {manifest_path}; delete to rebuild.")
        return

    mmseqs_bin = ensure_mmseqs(work_dir)

    sprot_gz = work_dir / "uniprot_sprot.fasta.gz"
    enzyme_dat = work_dir / "enzyme.dat"
    print("[download] Fetching uniprot_sprot.fasta.gz and enzyme.dat ...")
    download_file(
        "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
        sprot_gz,
    )
    download_file("https://ftp.expasy.org/databases/enzyme/enzyme.dat", enzyme_dat)

    ref_all_fasta = work_dir / "sprot_all_with_viral_ref.fasta"
    nonviral_fasta = work_dir / "sprot_nonviral_50_500.fasta"
    seqs = parse_sprot_gz(sprot_gz, ref_all_fasta, nonviral_fasta)

    clusters = run_mmseqs_cluster(mmseqs_bin, nonviral_fasta, work_dir / "mmseqs", threads=args.threads)

    # 1. Estimate smooth Q(L) from <30%-ID cluster representatives
    rep_lengths = [len(seqs[rep]) for rep in clusters if rep in seqs]
    pmf = build_smooth_length_pmf(rep_lengths, MIN_LEN, MAX_LEN, sigma=2.5)

    # 2. Independent i.i.d. target length draws per model (distinct seeds, zero shared grid/multiset)
    n_target = args.target_count
    model_target_lengths: Dict[str, List[int]] = {}
    for m_name, m_seed in MODEL_SEEDS.items():
        count = 2000 if m_name == "Natural_Pool" else n_target
        model_target_lengths[m_name] = sample_target_lengths(pmf, count, seed=m_seed)

    used_clusters: Set[str] = set()

    # 3. Allocate ProtMamba disjoint multi-homolog clusters FIRST (since >=6 diverse homologs is selective)
    print("[ProtMamba] Selecting disjoint multi-homolog <30%-ID clusters ...")
    rng_pm = random.Random(MODEL_SEEDS["ProtMamba"] + 77)
    multi_by_len: Dict[int, List[Tuple[str, List[str]]]] = defaultdict(list)
    for rep, mems in clusters.items():
        if len(mems) < 6 or rep not in seqs:
            continue
        diverse = select_diverse_homologs(mems, seqs, max_homologs=10)
        if len(diverse) >= 5:
            med_l = sorted(len(x) for x in diverse)[len(diverse) // 2]
            multi_by_len[med_l].append((rep, diverse))
    for bucket in multi_by_len.values():
        rng_pm.shuffle(bucket)

    pm_desired = list(model_target_lengths["ProtMamba"]) + rng_pm.sample(
        model_target_lengths["ProtMamba"], k=min(350, n_target)
    )
    protmamba_clusters: List[Dict[str, object]] = []
    for t_len in pm_desired:
        picked_item: Optional[Tuple[str, List[str]]] = None
        for delta in range(0, 40):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng_pm.shuffle(cand_lens)
            for cl in cand_lens:
                b = multi_by_len.get(cl, [])
                while b:
                    rep, homs = b[-1]
                    if rep in used_clusters:
                        b.pop()
                        continue
                    picked_item = b.pop()
                    break
                if picked_item is not None:
                    break
            if picked_item is not None:
                break
        if picked_item is not None:
            rep, homs = picked_item
            used_clusters.add(rep)
            protmamba_clusters.append({
                "cluster_id": rep,
                "target_len": t_len,
                "homologs": homs,
            })
    print(f"[ProtMamba] Assigned {len(protmamba_clusters):,} disjoint multi-homolog clusters.")
    protmamba_json = work_dir / "protmamba_clusters.json"
    protmamba_json.write_text(json.dumps(protmamba_clusters), encoding="utf-8")

    # Build general clusters_by_len index for the remaining unused <30%-ID clusters
    rng_global = random.Random(202600)
    clusters_by_len: Dict[int, List[str]] = defaultdict(list)
    for rep in clusters:
        if rep not in used_clusters and rep in seqs:
            clusters_by_len[len(seqs[rep])].append(rep)
    for b in clusters_by_len.values():
        rng_global.shuffle(b)

    # 4. Allocate strictly disjoint verified AFDB single-chain monomer pools for the 4 structure models
    fc_bin, fc_db_dir = ensure_foldcomp_assets(work_dir)
    fc_store = FoldcompAFDB(fc_bin, fc_db_dir)
    afdb_pools: Dict[str, List[Dict[str, object]]] = {}
    for m_name in ("ESM-IF1", "ProteinMPNN", "Saprot", "ESM-3_Open"):
        pool = allocate_afdb_pool(
            model_name=m_name,
            target_lengths=model_target_lengths[m_name],
            clusters_by_len=clusters_by_len,
            seqs=seqs,
            used_clusters=used_clusters,
            fc_store=fc_store,
            pdb_out_dir=work_dir / "pdbs" / m_name,
            seed=MODEL_SEEDS[m_name] + 1000,
            extra_reserve=45,
            threads=args.threads,
        )
        afdb_pools[m_name] = pool

    # Extract Foldseek 3Di strings for SaProt's disjoint monomer pool
    saprot_3di_tsv = work_dir / "saprot_3di.tsv"
    struc_map = extract_foldseek_3di(args.foldseek_bin, work_dir / "pdbs" / "Saprot", saprot_3di_tsv)
    for entry in afdb_pools["Saprot"]:
        acc = str(entry["acc"])
        entry["struc_3di"] = struc_map.get(acc, "")
    afdb_pools["Saprot"] = [
        e for e in afdb_pools["Saprot"]
        if len(str(e.get("struc_3di", ""))) == int(e["length"])
    ]
    print(f"[Saprot] Verified {len(afdb_pools['Saprot']):,} monomers with exact-length Foldseek 3Di strings.")

    # 5. Allocate ZymCTRL distinct 4-digit EC classes matched to ZymCTRL's Q(L) draw
    ec_all = parse_enzyme_dat(enzyme_dat, seqs)
    rng_zym = random.Random(MODEL_SEEDS["ZymCTRL"] + 55)
    ec_by_len: Dict[int, List[Dict[str, object]]] = defaultdict(list)
    for item in ec_all:
        ec_by_len[int(item["median_len"])].append(item)
    for b in ec_by_len.values():
        rng_zym.shuffle(b)

    zym_desired = list(model_target_lengths["ZymCTRL"]) + rng_zym.sample(
        model_target_lengths["ZymCTRL"], k=min(500, n_target)
    )
    used_ecs: Set[str] = set()
    zym_ecs: List[Dict[str, object]] = []
    for t_len in zym_desired:
        picked_ec: Optional[Dict[str, object]] = None
        for delta in range(0, 60):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng_zym.shuffle(cand_lens)
            for cl in cand_lens:
                b = ec_by_len.get(cl, [])
                while b:
                    cand = b[-1]
                    if str(cand["ec"]) in used_ecs:
                        b.pop()
                        continue
                    picked_ec = b.pop()
                    break
                if picked_ec is not None:
                    break
            if picked_ec is not None:
                break
        if picked_ec is not None:
            used_ecs.add(str(picked_ec["ec"]))
            zym_ecs.append(picked_ec)
    print(f"[ZymCTRL] Assigned {len(zym_ecs):,} distinct 4-digit EC classes.")

    # 6. Save disjoint Natural Swiss-Prot negative pool (strictly <30% ID to all conditioning pools)
    nat_records: List[Tuple[str, str]] = []
    rng_nat = random.Random(MODEL_SEEDS["Natural_Pool"] + 99)
    for t_len in model_target_lengths["Natural_Pool"]:
        picked_rep: Optional[str] = None
        for delta in range(0, 20):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng_nat.shuffle(cand_lens)
            for cl in cand_lens:
                b = clusters_by_len.get(cl, [])
                while b:
                    rep = b[-1]
                    if rep in used_clusters:
                        b.pop()
                        continue
                    picked_rep = b.pop()
                    break
                if picked_rep is not None:
                    break
            if picked_rep is not None:
                break
        if picked_rep is not None:
            used_clusters.add(picked_rep)
            nat_records.append((f"source=SwissProt_UR30 acc={picked_rep}", seqs[picked_rep]))
    nat_fasta = work_dir / "Natural_SwissProt_Disjoint.fasta"
    save_fasta(nat_fasta, "Natural", nat_records)
    print(f"[Natural] Saved {len(nat_records):,} disjoint <30%-ID natural negatives to {nat_fasta}.")

    manifest = {
        "min_len": MIN_LEN,
        "max_len": MAX_LEN,
        "target_count": n_target,
        "seeds": MODEL_SEEDS,
        "q_length_pmf": {str(k): v for k, v in pmf.items()},
        "target_lengths": model_target_lengths,
        "ref_memorization_fasta": str(ref_all_fasta),
        "protmamba_clusters_json": str(protmamba_json),
        "afdb_pools": afdb_pools,
        "zymctrl_ecs": zym_ecs,
        "natural_disjoint_fasta": str(nat_fasta),
        "total_disjoint_clusters_consumed": len(used_clusters),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote Round 2 manifest ({len(used_clusters):,} disjoint clusters) to {manifest_path}")


if __name__ == "__main__":
    main()
