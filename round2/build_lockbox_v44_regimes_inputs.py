#!/usr/bin/env python3
"""Build local CPU inputs & pre-registered spec for the ProteinLens v4.4 Option-3 Lockbox.

Option 3: Held-Out Regimes & Length Extrapolation Lockbox (`round2/lockbox_v44_regimes/`)
----------------------------------------------------------------------------------------
Constructs strictly leak-free, symmetrically non-viral-scrubbed, internally <30%-ID clustered
held-out natural controls, clean untouched `sequences_pilot/` subset, fresh AFDB monomer
structure templates, infill donors, and a cryptographically hashed pre-registered evaluation
specification (freezing all v4.4 ensemble weights and OOF/OOB calibration thresholds BEFORE
any lockbox synthetic sequence is generated or scored).

Outputs under `round2/lockbox_v44_regimes/`:
  - `nat_inrange_50_500.fasta`       : 3,000 clean naturals (1,000 Pre2021 / 1,000 Post2021 / 1,000 DarkMatter)
  - `nat_long_501_1000.fasta`        : 1,500 clean Swiss-Prot naturals in [501..1000] aa (500/bin)
  - `pilot_clean_lt25.fasta`         : strict <25%-ID non-viral subset of 19 untouched `sequences_pilot/` cells
  - `infill_donors_inrange.fasta`    : 320 clean natural donors ([100..480] aa, disjoint <30%-ID from eval naturals)
  - `afdb_templates_inrange.json`    : 320 QC-passed AFDB monomers ([80..480] aa, pLDDT>=75, disjoint from eval)
  - `afdb_templates_long.json`       : 320 QC-passed AFDB monomers ([501..950] aa, pLDDT>=75, disjoint from eval)
  - `lockbox_afdb_pdbs.tar.gz`       : bundled PDBs for fast Vast.ai upload
  - `lockbox_ql_pmf_inrange.json`    : target Q(L) length PMF from `nat_inrange_50_500`
  - `lockbox_ql_pmf_long.json`       : target Q(L) length PMF from `nat_long_501_1000` (capped 501..950 aa)
  - `preregistered_spec.json`        : frozen weights, frozen v4.4 OOF/OOB thresholds, cell registry, SHA-256 hashes
  - `inputs_summary.json`            : build audit counts & provenance
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))
from construct_normalizer import normalize_construct_seq  # noqa: E402
from build_wave7_matched_nat_inputs import (  # noqa: E402
    FOLDCOMP_S3_HOST,
    _get_https_conn,
    _reset_https_conn,
    load_foldcomp_index_readonly,
    slice_and_validate_pdb_text,
)

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

DEFAULT_MMSEQS = ROUND2_DIR / ".natural_build" / "bin_x86_64" / "mmseqs" / "bin" / "mmseqs"
DEFAULT_V4_DIR = ROUND2_DIR / "v4_split"
DEFAULT_NAT_BUILD = ROUND2_DIR / ".natural_build"
DEFAULT_PILOT_DIR = ROUND2_DIR / "sequences_pilot"
DEFAULT_EVAL_OOF = PROJECT_DIR / "releases" / "proteinlens-v44-eval" / "all_arms_oof_v44.tsv"
DEFAULT_OUT_DIR = ROUND2_DIR / "lockbox_v44_regimes"

CLEAN_REPS_FILES = {
    "Pre2021_InDist": DEFAULT_NAT_BUILD / "clean_reps_Pre2021_InDist_vs_Templates_Viral_n35772_r11993128_s6.0.fasta",
    "Post2021_Temporal": DEFAULT_NAT_BUILD / "clean_reps_Post2021_Temporal_NonViral_n107976_r125655881_s6.0.fasta",
    "DarkMatter_Metagenomic": DEFAULT_NAT_BUILD / "clean_reps_DarkMatter_Metagenomic_NonViral_n33168_r129746111_s6.0.fasta",
}

VIRAL_HDR_RE = re.compile(r"virus|phage|viroid|OX=10239|viridae|virales", re.I)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_trim_sha(seq: str) -> str:
    s_norm = normalize_construct_seq(seq, sanitize=True)
    L = len(s_norm)
    if L >= 45:
        s_trim = s_norm[10 : L - 5]
    elif L >= 15:
        st = min(10, max(0, (L - 10) // 3))
        en = max(st + 10, L - min(5, max(0, (L - 10) // 6)))
        s_trim = s_norm[st : min(L, en)]
    else:
        s_trim = s_norm
    return sha256_str(s_trim)


def is_canonical(seq: str) -> bool:
    return bool(seq) and set(seq) <= CANONICAL_AA


def iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    hdr: Optional[str] = None
    chunks: List[str] = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    yield hdr, "".join(chunks).upper()
                hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
        if hdr is not None:
            yield hdr, "".join(chunks).upper()


def write_fasta(path: Path, records: Sequence[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for hdr, seq in records:
            f.write(f">{hdr}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")
    tmp.replace(path)


def extract_uniprot_acc(hdr: str) -> str:
    tok = hdr.split()[0]
    if "|" in tok:
        parts = tok.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return tok


def load_afdb_sprot_accs(lookup_path: Path) -> Set[str]:
    accs: Set[str] = set()
    with open(lookup_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2 and parts[1].startswith("AF-"):
                # AF-A0A009IHW8-F1-model_v4
                seg = parts[1].split("-")
                if len(seg) >= 2:
                    accs.add(seg[1])
    return accs


def mmseqs_hits_strict_onesided(
    mmseqs_bin: Path,
    query_records: Sequence[Tuple[str, str]],
    target_fasta: Path,
    *,
    sensitivity: float = 7.5,
    min_fident: float = 0.25,
    min_max_cov: float = 0.30,
    evalue: float = 5e-2,
    threads: int = 16,
    label: str = "search",
) -> Set[str]:
    """Return query IDs that hit target_fasta at fident>=min_fident & max(qcov,tcov)>=min_max_cov (--alignment-mode 3)."""
    if not query_records:
        return set()
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"mm_{label}_") as td:
        tdp = Path(td)
        q_fa = tdp / "q.fasta"
        out_tsv = tdp / "hits.tsv"
        tmp_dir = tdp / "tmp"
        write_fasta(q_fa, query_records)
        cmd = [
            str(mmseqs_bin),
            "easy-search",
            str(q_fa),
            str(target_fasta),
            str(out_tsv),
            str(tmp_dir),
            "-s",
            f"{sensitivity}",
            "-e",
            f"{evalue}",
            "--min-seq-id",
            f"{min_fident}",
            "--alignment-mode",
            "3",
            "-c",
            "0.0",
            "--cov-mode",
            "0",
            "--max-seqs",
            "300",
            "--format-output",
            "query,target,fident,qcov,tcov,evalue",
            "--threads",
            str(threads),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        hit_ids: Set[str] = set()
        if out_tsv.is_file():
            with open(out_tsv, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 6:
                        continue
                    qid = parts[0]
                    fid = float(parts[2])
                    qc = float(parts[3])
                    tc = float(parts[4])
                    ev = float(parts[5])
                    if fid >= min_fident and max(qc, tc) >= min_max_cov and ev <= evalue:
                        hit_ids.add(qid)
    print(
        f"  [mmseqs:{label}] queries={len(query_records):,} vs {target_fasta.name} "
        f"(s={sensitivity}, mode=3, fid>={min_fident}, max_cov>={min_max_cov}) -> "
        f"{len(hit_ids):,} hits in {time.time() - t0:.1f}s",
        flush=True,
    )
    return hit_ids


def mmseqs_cluster_reps(
    mmseqs_bin: Path,
    records: Sequence[Tuple[str, str]],
    *,
    min_seq_id: float = 0.30,
    cov: float = 0.50,
    threads: int = 16,
    label: str = "cluster",
) -> Set[str]:
    """Cluster records at min_seq_id and return representative IDs."""
    if not records:
        return set()
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"mmc_{label}_") as td:
        tdp = Path(td)
        in_fa = tdp / "in.fasta"
        pref = tdp / "cl"
        tmp_dir = tdp / "tmp"
        write_fasta(in_fa, records)
        cmd = [
            str(mmseqs_bin),
            "easy-cluster",
            str(in_fa),
            str(pref),
            str(tmp_dir),
            "--min-seq-id",
            f"{min_seq_id}",
            "-c",
            f"{cov}",
            "--cov-mode",
            "0",
            "--alignment-mode",
            "3",
            "--cluster-reassign",
            "1",
            "--threads",
            str(threads),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        reps: Set[str] = set()
        rep_fa = tdp / "cl_rep_seq.fasta"
        for hdr, _ in iter_fasta(rep_fa):
            reps.add(hdr.split()[0])
    print(
        f"  [mmseqs:{label}] {len(records):,} -> {len(reps):,} <{int(min_seq_id*100)}%-ID reps in {time.time() - t0:.1f}s",
        flush=True,
    )
    return reps


def parse_pdb_ca_qc(pdb_bytes: bytes) -> Optional[Dict]:
    """Parse CA coordinates, chain count, sequence, and pLDDT from an AFDB PDB."""
    chains: Set[str] = set()
    seen_res: Set[Tuple[str, str]] = set()
    aa_list: List[str] = []
    plddts: List[float] = []
    for raw in pdb_bytes.splitlines():
        if not raw.startswith(b"ATOM  "):
            continue
        if len(raw) < 66:
            continue
        atom_name = raw[12:16].strip()
        if atom_name != b"CA":
            continue
        alt_loc = raw[16:17]
        if alt_loc not in (b" ", b"A"):
            continue
        resname = raw[17:20].decode("ascii", errors="ignore").strip()
        chain = raw[21:22].decode("ascii", errors="ignore").strip() or "A"
        resseq = raw[22:27].decode("ascii", errors="ignore").strip()
        key = (chain, resseq)
        if key in seen_res:
            continue
        seen_res.add(key)
        chains.add(chain)
        aa = AA3_TO_1.get(resname)
        if aa is None:
            return None
        try:
            bfac = float(raw[60:66].decode("ascii").strip())
        except Exception:
            return None
        aa_list.append(aa)
        plddts.append(bfac)
    if not aa_list or len(chains) != 1:
        return None
    arr = np.asarray(plddts, dtype=np.float64)
    return {
        "chain": next(iter(chains)),
        "seq": "".join(aa_list),
        "n_ca": len(aa_list),
        "mean_plddt": float(arr.mean()),
        "frac_ge70": float((arr >= 70.0).mean()),
    }


def fetch_and_qc_one_afdb(
    acc: str,
    expected_seq: str,
    dest_dir: Path,
    fc_spans: Dict[str, Tuple[int, int]],
    min_mean_plddt: float = 75.0,
    min_frac_ge70: float = 0.80,
) -> Optional[Dict]:
    import foldcomp  # type: ignore

    pdb_path = dest_dir / f"{acc}.pdb"
    pdb_text: Optional[str] = None
    if pdb_path.is_file() and pdb_path.stat().st_size > 200:
        pdb_text = pdb_path.read_text(encoding="utf-8", errors="replace")
    else:
        span = fc_spans.get(acc)
        if span is None:
            return None
        off, length = span
        raw_fcz: Optional[bytes] = None
        for attempt in range(4):
            try:
                conn = _get_https_conn("s3_conn", FOLDCOMP_S3_HOST)
                conn.request(
                    "GET",
                    "/foldcomp/afdb_swissprot_v4",
                    headers={
                        "Range": f"bytes={off}-{off + length - 1}",
                        "Connection": "keep-alive",
                        "User-Agent": "pangram-bio-lockbox/1.0",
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
                time.sleep(0.25 * (2 ** attempt))
            except Exception:
                _reset_https_conn("s3_conn")
                time.sleep(0.25 * (2 ** attempt))
        if not raw_fcz:
            return None
        try:
            _, pdb_text = foldcomp.decompress(raw_fcz)
        except Exception:
            return None

    clean_pdb, meta = slice_and_validate_pdb_text(
        pdb_text,
        expected_seq=expected_seq,
        min_mean_plddt=min_mean_plddt,
        max_term_disorder=0.50,
        plddt_term_bypass=min_mean_plddt,
    )
    if clean_pdb is None or not meta.get("valid"):
        return None
    qc = parse_pdb_ca_qc(clean_pdb.encode("utf-8"))
    if qc is None or qc["n_ca"] != len(expected_seq) or qc["seq"] != expected_seq:
        return None
    if qc["mean_plddt"] < min_mean_plddt or qc["frac_ge70"] < min_frac_ge70:
        return None
    tmp = pdb_path.with_suffix(".pdb.tmp")
    tmp.write_text(clean_pdb, encoding="utf-8")
    tmp.replace(pdb_path)
    return {
        "acc": acc,
        "len": len(expected_seq),
        "chain": qc["chain"],
        "mean_plddt": round(qc["mean_plddt"], 2),
        "frac_plddt_ge70": round(qc["frac_ge70"], 4),
        "seq_sha256": sha256_str(expected_seq),
        "pdb_rel": str(pdb_path.relative_to(dest_dir.parent.parent)),
        "seq": expected_seq,
    }


def fetch_afdb_pool_qc(
    candidates: Sequence[Tuple[str, str]],
    target_n: int,
    dest_dir: Path,
    fc_spans: Dict[str, Tuple[int, int]],
    *,
    min_mean_plddt: float = 75.0,
    min_frac_ge70: float = 0.80,
    max_workers: int = 16,
    label: str = "afdb",
) -> List[Dict]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    accepted: List[Dict] = []
    attempted = 0
    t0 = time.time()
    batch_size = 64
    idx = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        while len(accepted) < target_n and idx < len(candidates):
            need = target_n - len(accepted)
            take = min(len(candidates) - idx, max(batch_size, int(need * 1.4) + 12))
            chunk = candidates[idx : idx + take]
            idx += take
            futs = [
                ex.submit(fetch_and_qc_one_afdb, acc, seq, dest_dir, fc_spans, min_mean_plddt, min_frac_ge70)
                for acc, seq in chunk
            ]
            for fut in futs:
                attempted += 1
                res = fut.result()
                if res is not None and len(accepted) < target_n:
                    accepted.append(res)
            print(
                f"  [{label}] fetched/checked={attempted}, accepted={len(accepted)}/{target_n} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    if len(accepted) < target_n:
        raise RuntimeError(f"[{label}] only got {len(accepted)}/{target_n} QC-passed AFDB PDBs!")
    return accepted


def compute_v44_frozen_thresholds(eval_oof_tsv: Path) -> Dict[str, Dict[str, float]]:
    z_cols = [
        "esm2_650m_fr_z",
        "esm2_650m_lora_z",
        "progen3_3b_fr_z",
        "esmc_600m_fr_z",
        "esmc_600m_lora8_z",
        "esm2_3b_fr_z",
        "esm2_3b_lora4_z",
        "sota_5way_z",
        "old_5way_z",
    ]
    rows: List[Tuple[str, str, List[float]]] = []
    with open(eval_oof_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if r["role"] == "bg_nat":
                rows.append((r["fold"], r["cell_or_stratum"], [float(r[c]) for c in z_cols]))
    strata = sorted({x[1] for x in rows})
    out: Dict[str, Dict[str, float]] = {}
    for ci, col in enumerate(z_cols):
        vals = np.array([x[2][ci] for x in rows], dtype=np.float64)
        w = np.zeros(len(rows), dtype=np.float64)
        for st in strata:
            m = np.array([x[1] == st for x in rows])
            w[m] = 1.0 / (len(strata) * m.sum())
        order = np.argsort(vals)
        cdf = np.cumsum(w[order])
        q99 = float(np.interp(0.99, cdf, vals[order]))
        q98 = float(np.interp(0.98, cdf, vals[order]))

        # Also per-fold q99 mean/std
        pf_q99 = []
        for fold in sorted({x[0] for x in rows}):
            sub = [x for x in rows if x[0] == fold]
            sv = np.array([x[2][ci] for x in sub], dtype=np.float64)
            sw = np.zeros(len(sub), dtype=np.float64)
            for st in strata:
                sm = np.array([x[1] == st for x in sub])
                sw[sm] = 1.0 / (len(strata) * sm.sum())
            so = np.argsort(sv)
            sc = np.cumsum(sw[so])
            pf_q99.append(float(np.interp(0.99, sc, sv[so])))

        out[col] = {
            "v44_oof_bal_q99": round(q99, 6),
            "v44_oof_bal_q98": round(q98, 6),
            "v44_per_fold_q99_mean": round(float(np.mean(pf_q99)), 6),
            "v44_per_fold_q99_std": round(float(np.std(pf_q99)), 6),
            "n_v44_oof_bg_nat": len(rows),
        }
    return out


def build_length_pmf(seqs: Sequence[str], min_l: int, max_l: int) -> Dict[str, float]:
    cnt = collections.Counter(len(s) for s in seqs if min_l <= len(s) <= max_l)
    tot = sum(cnt.values())
    return {str(k): cnt[k] / tot for k in sorted(cnt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--v4-dir", type=Path, default=DEFAULT_V4_DIR)
    ap.add_argument("--nat-build-dir", type=Path, default=DEFAULT_NAT_BUILD)
    ap.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT_DIR)
    ap.add_argument("--eval-oof-tsv", type=Path, default=DEFAULT_EVAL_OOF)
    ap.add_argument("--mmseqs-bin", type=Path, default=DEFAULT_MMSEQS)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--n-nat-per-stratum", type=int, default=1000)
    ap.add_argument("--n-nat-long-per-bin", type=int, default=500)
    ap.add_argument("--n-afdb-inrange", type=int, default=320)
    ap.add_argument("--n-afdb-long", type=int, default=320)
    ap.add_argument("--n-infill-donors", type=int, default=320)
    ap.add_argument("--seed", type=int, default=44001)
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    v4_meta = json.loads((args.v4_dir / "v4_split_metadata.json").read_text())
    v4_split_sha = v4_meta["provenance"]["split_sha256"]
    print(f"[lockbox-build] v4.4 split_sha256={v4_split_sha}", flush=True)

    # 1. Dump all 107,331 active v4.4 sequences + SHA sets
    v4_tsv = args.v4_dir / "v4_sequences.tsv"
    v4_shas: Set[str] = set()
    v4_norm_shas: Set[str] = set()
    v4_templates: Set[str] = set()
    v4_fa_path = out_dir / "_v44_all_active_ref.fasta"
    n_v4 = 0
    with open(v4_tsv, "r", encoding="utf-8") as f, open(v4_fa_path, "w", encoding="utf-8") as out:
        hdr = f.readline().strip().split("\t")
        i_id = hdr.index("v4_idx")
        i_sha = hdr.index("seq_sha256")
        i_nsha = hdr.index("norm_trim_sha256")
        i_tid = hdr.index("template_id")
        i_seq = hdr.index("seq")
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            v4_shas.add(parts[i_sha])
            v4_norm_shas.add(parts[i_nsha])
            if parts[i_tid]:
                v4_templates.add(parts[i_tid])
            out.write(f">v4_{parts[i_id]}\n{parts[i_seq]}\n")
            n_v4 += 1
    print(f"[lockbox-build] loaded {n_v4:,} v4.4 active sequences", flush=True)

    viral_sprot = args.nat_build_dir / "viral_ref_sprot_clean.fasta"
    viral_nr90 = args.nat_build_dir / "viral_ref_large_nr90.fasta"
    assert viral_sprot.is_file() and viral_nr90.is_file(), "Missing viral reference FASTAs"

    fc_spans = load_foldcomp_index_readonly()
    afdb_accs = set(fc_spans.keys())
    print(f"[lockbox-build] loaded {len(afdb_accs):,} Swiss-Prot Foldcomp AFDB v4 byte-range spans", flush=True)

    # =========================================================================
    # 2. Candidate In-Range [50..500] aa Naturals + Templates + Infill Donors
    # =========================================================================
    print("\n[lockbox-build] === Step 2: Screening [50..500] aa natural candidates ===", flush=True)
    inrange_cands: Dict[str, List[Tuple[str, str, str]]] = {}  # stratum -> [(qid, acc, seq)]
    seen_shas: Set[str] = set(v4_shas)
    seen_nshas: Set[str] = set(v4_norm_shas)

    for stratum, fpath in CLEAN_REPS_FILES.items():
        pool: List[Tuple[str, str]] = []
        for hdr, seq in iter_fasta(fpath):
            if not (50 <= len(seq) <= 500) or not is_canonical(seq):
                continue
            acc = extract_uniprot_acc(hdr)
            if acc in v4_templates:
                continue
            s_sha = sha256_str(seq)
            n_sha = norm_trim_sha(seq)
            if s_sha in seen_shas or n_sha in seen_nshas:
                continue
            pool.append((acc, seq))
        rng.shuffle(pool)
        # Take generous oversample before MMseqs2 screening (need 1000 eval + 320 AFDB + 320 infill)
        cap = 10000 if stratum == "Pre2021_InDist" else 5000
        # For Pre2021, ensure plenty of AFDB-available candidates are included
        if stratum == "Pre2021_InDist":
            with_afdb = [x for x in pool if x[0] in afdb_accs and 80 <= len(x[1]) <= 480]
            rest = [x for x in pool if not (x[0] in afdb_accs and 80 <= len(x[1]) <= 480)]
            chosen = with_afdb[:6500] + rest[:3500]
        else:
            chosen = pool[:cap]
        lst = []
        for acc, seq in chosen:
            s_sha = sha256_str(seq)
            n_sha = norm_trim_sha(seq)
            if s_sha in seen_shas or n_sha in seen_nshas:
                continue
            seen_shas.add(s_sha)
            seen_nshas.add(n_sha)
            qid = f"{stratum}__{acc}"
            lst.append((qid, acc, seq))
        inrange_cands[stratum] = lst
        print(f"  [{stratum}] pre-screen candidates={len(lst):,}", flush=True)

    all_inrange_q = [(qid, seq) for lst in inrange_cands.values() for qid, _, seq in lst]
    bad_v4 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, all_inrange_q, v4_fa_path, sensitivity=7.5, threads=args.threads, label="inrange_vs_v44"
    )
    surv_q = [(q, s) for q, s in all_inrange_q if q not in bad_v4]
    bad_vir1 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, surv_q, viral_sprot, sensitivity=7.5, threads=args.threads, label="inrange_vs_vir_sprot"
    )
    surv_q = [(q, s) for q, s in surv_q if q not in bad_vir1]
    bad_vir2 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, surv_q, viral_nr90, sensitivity=5.7, threads=args.threads, label="inrange_vs_vir_nr90"
    )
    surv_q = [(q, s) for q, s in surv_q if q not in bad_vir2]
    # Cluster ALL surviving in-range naturals jointly at <30%-ID so eval naturals, AFDB templates, and infill donors
    # are strictly <30%-ID to each other as well!
    reps_inrange = mmseqs_cluster_reps(
        args.mmseqs_bin, surv_q, min_seq_id=0.30, cov=0.50, threads=args.threads, label="inrange_cl30"
    )

    nat_inrange_records: List[Tuple[str, str]] = []
    nat_inrange_counts: Dict[str, int] = {}
    used_inrange_qids: Set[str] = set()
    afdb_inrange_cands: List[Tuple[str, str]] = []
    infill_donor_cands: List[Tuple[str, str]] = []

    for stratum in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"):
        clean_lst = [(qid, acc, seq) for qid, acc, seq in inrange_cands[stratum] if qid in reps_inrange]
        rng.shuffle(clean_lst)
        if len(clean_lst) < args.n_nat_per_stratum:
            raise RuntimeError(f"Only {len(clean_lst)} clean reps for {stratum} (need {args.n_nat_per_stratum})")
        selected = clean_lst[: args.n_nat_per_stratum]
        leftover = clean_lst[args.n_nat_per_stratum :]
        nat_inrange_counts[stratum] = len(selected)
        for qid, acc, seq in selected:
            used_inrange_qids.add(qid)
            nat_inrange_records.append((f"locknat_{stratum}_{acc} stratum={stratum} acc={acc} len={len(seq)}", seq))
        if stratum == "Pre2021_InDist":
            for qid, acc, seq in leftover:
                if acc in afdb_accs and 80 <= len(seq) <= 480:
                    afdb_inrange_cands.append((acc, seq))
                elif 100 <= len(seq) <= 480:
                    infill_donor_cands.append((acc, seq))
        elif stratum == "Post2021_Temporal":
            for qid, acc, seq in leftover:
                if 100 <= len(seq) <= 480:
                    infill_donor_cands.append((acc, seq))

    print(
        f"[lockbox-build] in-range clean selected: {nat_inrange_counts}, "
        f"leftover AFDB cands={len(afdb_inrange_cands)}, infill donor cands={len(infill_donor_cands)}",
        flush=True,
    )

    # =========================================================================
    # 3. Candidate Long [501..1000] aa Swiss-Prot Naturals + Long AFDB Templates
    # =========================================================================
    print("\n[lockbox-build] === Step 3: Screening [501..1000] aa Swiss-Prot candidates ===", flush=True)
    sprot_gz = args.nat_build_dir / "uniprot_sprot.fasta.gz"
    long_bins_raw: Dict[str, List[Tuple[str, str]]] = {"501_650": [], "651_800": [], "801_1000": []}
    for hdr, seq in iter_fasta(sprot_gz):
        L = len(seq)
        if not (501 <= L <= 1000) or not is_canonical(seq):
            continue
        if VIRAL_HDR_RE.search(hdr):
            continue
        acc = extract_uniprot_acc(hdr)
        if acc in v4_templates:
            continue
        s_sha = sha256_str(seq)
        n_sha = norm_trim_sha(seq)
        if s_sha in seen_shas or n_sha in seen_nshas:
            continue
        bkey = "501_650" if L <= 650 else ("651_800" if L <= 800 else "801_1000")
        long_bins_raw[bkey].append((acc, seq))

    # Cluster ALL non-viral Swiss-Prot [501..1000] aa upfront at <30%-ID so we don't starve any bin
    long_cands: Dict[str, List[Tuple[str, str, str]]] = {}
    all_long_raw_q: List[Tuple[str, str]] = []
    for bkey, pool in long_bins_raw.items():
        rng.shuffle(pool)
        lst = []
        for acc, seq in pool:
            s_sha = sha256_str(seq)
            n_sha = norm_trim_sha(seq)
            if s_sha in seen_shas or n_sha in seen_nshas:
                continue
            seen_shas.add(s_sha)
            seen_nshas.add(n_sha)
            qid = f"long_{bkey}__{acc}"
            lst.append((qid, acc, seq))
            all_long_raw_q.append((qid, seq))
        long_cands[bkey] = lst
        print(f"  [long:{bkey}] full non-viral Swiss-Prot candidates={len(lst):,}", flush=True)

    reps_long_pre = mmseqs_cluster_reps(
        args.mmseqs_bin, all_long_raw_q, min_seq_id=0.30, cov=0.50, threads=args.threads, label="long_cl30"
    )
    # Take up to 4,500 <30%-ID reps per bin (preferring AFDB-available first) for fast MMseqs2 v4.4/viral search
    long_surv: List[Tuple[str, str]] = []
    for bkey in ("501_650", "651_800", "801_1000"):
        bin_reps = [(qid, acc, seq) for qid, acc, seq in long_cands[bkey] if qid in reps_long_pre]
        rng.shuffle(bin_reps)
        with_afdb = [x for x in bin_reps if x[1] in afdb_accs and len(x[2]) <= 950]
        rest = [x for x in bin_reps if not (x[1] in afdb_accs and len(x[2]) <= 950)]
        chosen_reps = (with_afdb + rest)[:4500]
        long_surv.extend((qid, seq) for qid, _, seq in chosen_reps)
        print(f"  [long:{bkey}] <30%-ID reps={len(bin_reps):,} -> searching {len(chosen_reps):,}", flush=True)
    bad_l_v4 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, long_surv, v4_fa_path, sensitivity=7.5, threads=args.threads, label="long_vs_v44"
    )
    long_surv = [(q, s) for q, s in long_surv if q not in bad_l_v4]
    bad_l_vir1 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, long_surv, viral_sprot, sensitivity=7.5, threads=args.threads, label="long_vs_vir_sprot"
    )
    long_surv = [(q, s) for q, s in long_surv if q not in bad_l_vir1]
    bad_l_vir2 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, long_surv, viral_nr90, sensitivity=5.7, threads=args.threads, label="long_vs_vir_nr90"
    )
    long_clean_ids = {q for q, _ in long_surv if q not in bad_l_vir2}

    nat_long_records: List[Tuple[str, str]] = []
    nat_long_counts: Dict[str, int] = {}
    afdb_long_cands_by_bin: Dict[str, List[Tuple[str, str]]] = {}

    for bkey in ("501_650", "651_800", "801_1000"):
        clean_lst = [(qid, acc, seq) for qid, acc, seq in long_cands[bkey] if qid in long_clean_ids]
        rng.shuffle(clean_lst)
        if len(clean_lst) < args.n_nat_long_per_bin:
            raise RuntimeError(f"Only {len(clean_lst)} clean reps for long:{bkey} (need {args.n_nat_long_per_bin})")
        selected = clean_lst[: args.n_nat_long_per_bin]
        leftover = clean_lst[args.n_nat_long_per_bin :]
        nat_long_counts[bkey] = len(selected)
        for qid, acc, seq in selected:
            nat_long_records.append((f"locklong_{bkey}_{acc} stratum=Long_{bkey} acc={acc} len={len(seq)}", seq))
        afdb_long_cands_by_bin[bkey] = [
            (acc, seq) for _, acc, seq in leftover if acc in afdb_accs and 501 <= len(seq) <= 950
        ]

    # Interleave long AFDB candidates across the 3 bins so templates cover 501..950 evenly
    afdb_long_cands: List[Tuple[str, str]] = []
    max_bin = max(len(v) for v in afdb_long_cands_by_bin.values())
    for i in range(max_bin):
        for bkey in ("501_650", "651_800", "801_1000"):
            if i < len(afdb_long_cands_by_bin[bkey]):
                afdb_long_cands.append(afdb_long_cands_by_bin[bkey][i])

    print(
        f"[lockbox-build] long clean selected: {nat_long_counts}, "
        f"leftover long AFDB cands={len(afdb_long_cands)} ({ {k: len(v) for k, v in afdb_long_cands_by_bin.items()} })",
        flush=True,
    )

    # =========================================================================
    # 4. Track 1: Strict <25%-ID Non-Viral Subset of 19 Untouched `sequences_pilot/` Cells
    # =========================================================================
    print("\n[lockbox-build] === Step 4: Screening 19 untouched sequences_pilot/ cells ===", flush=True)
    pilot_entries: List[Tuple[str, str, str, str]] = []  # (qid, cell, orig_hdr, seq)
    pilot_raw_counts: Dict[str, int] = {}
    for fpath in sorted(args.pilot_dir.glob("*.fasta")):
        cell = fpath.stem
        if cell == "pg2_fulldist":
            continue  # merged into v4.4 Wave-5
        idx = 0
        for hdr, seq in iter_fasta(fpath):
            if not is_canonical(seq) or len(seq) < 50:
                continue
            qid = f"pilot_{cell}__{idx:04d}"
            pilot_entries.append((qid, cell, hdr, seq))
            idx += 1
        pilot_raw_counts[cell] = idx

    pilot_q = [(qid, seq) for qid, _, _, seq in pilot_entries]
    bad_p_v4 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, pilot_q, v4_fa_path, sensitivity=7.5, threads=args.threads, label="pilot_vs_v44"
    )
    pilot_surv = [(q, s) for q, s in pilot_q if q not in bad_p_v4]
    bad_p_vir1 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, pilot_surv, viral_sprot, sensitivity=7.5, threads=args.threads, label="pilot_vs_vir_sprot"
    )
    pilot_surv = [(q, s) for q, s in pilot_surv if q not in bad_p_vir1]
    bad_p_vir2 = mmseqs_hits_strict_onesided(
        args.mmseqs_bin, pilot_surv, viral_nr90, sensitivity=5.7, threads=args.threads, label="pilot_vs_vir_nr90"
    )
    pilot_clean_ids = {q for q, _ in pilot_surv if q not in bad_p_vir2}

    pilot_clean_records: List[Tuple[str, str]] = []
    pilot_clean_counts: Dict[str, int] = collections.Counter()
    pilot_seen_shas: Set[str] = set()
    for qid, cell, orig_hdr, seq in pilot_entries:
        if qid not in pilot_clean_ids:
            continue
        s_sha = sha256_str(seq)
        n_sha = norm_trim_sha(seq)
        if s_sha in v4_shas or n_sha in v4_norm_shas or s_sha in pilot_seen_shas:
            continue
        pilot_seen_shas.add(s_sha)
        pilot_clean_counts[cell] += 1
        pilot_clean_records.append((f"{qid} cell=pilot_{cell} orig_cell={cell} len={len(seq)}", seq))

    print(
        f"[lockbox-build] pilot clean <25%-ID non-viral: {len(pilot_clean_records)}/{len(pilot_entries)} across {len(pilot_clean_counts)} cells",
        flush=True,
    )

    # =========================================================================
    # 5. Fetch & QC Fresh AFDB Monomer PDBs (In-Range + Long) + Infill Donors
    # =========================================================================
    print("\n[lockbox-build] === Step 5: Fetching & QC-checking fresh AFDB monomer PDBs ===", flush=True)
    pdbs_dir = out_dir / "pdbs"
    afdb_inrange_meta = fetch_afdb_pool_qc(
        afdb_inrange_cands, args.n_afdb_inrange, pdbs_dir / "inrange", fc_spans, label="afdb_inrange"
    )
    afdb_long_meta = fetch_afdb_pool_qc(
        afdb_long_cands, args.n_afdb_long, pdbs_dir / "long", fc_spans, label="afdb_long"
    )

    # Disjoint infill donors (ensure zero overlap with selected AFDB templates)
    afdb_used_accs = {m["acc"] for m in afdb_inrange_meta}
    infill_donors = [(acc, seq) for acc, seq in infill_donor_cands if acc not in afdb_used_accs]
    rng.shuffle(infill_donors)
    if len(infill_donors) < args.n_infill_donors:
        # Supplement with unused AFDB cands
        for acc, seq in afdb_inrange_cands:
            if acc not in afdb_used_accs and 100 <= len(seq) <= 480:
                infill_donors.append((acc, seq))
                afdb_used_accs.add(acc)
    infill_donors = infill_donors[: args.n_infill_donors]
    assert len(infill_donors) == args.n_infill_donors, f"Need {args.n_infill_donors} infill donors, got {len(infill_donors)}"
    infill_records = [(f"donor_{acc} acc={acc} len={len(seq)}", seq) for acc, seq in infill_donors]

    # =========================================================================
    # 6. Write Artifacts + Bundle PDBs + Freeze Pre-Registered Spec
    # =========================================================================
    print("\n[lockbox-build] === Step 6: Writing artifacts & pre-registered spec ===", flush=True)
    nat_inrange_fa = out_dir / "nat_inrange_50_500.fasta"
    nat_long_fa = out_dir / "nat_long_501_1000.fasta"
    pilot_clean_fa = out_dir / "pilot_clean_lt25.fasta"
    infill_fa = out_dir / "infill_donors_inrange.fasta"
    afdb_inrange_json = out_dir / "afdb_templates_inrange.json"
    afdb_long_json = out_dir / "afdb_templates_long.json"
    ql_inrange_json = out_dir / "lockbox_ql_pmf_inrange.json"
    ql_long_json = out_dir / "lockbox_ql_pmf_long.json"
    pdb_tar = out_dir / "lockbox_afdb_pdbs.tar.gz"

    write_fasta(nat_inrange_fa, nat_inrange_records)
    write_fasta(nat_long_fa, nat_long_records)
    write_fasta(pilot_clean_fa, pilot_clean_records)
    write_fasta(infill_fa, infill_records)

    afdb_inrange_json.write_text(json.dumps(afdb_inrange_meta, indent=2))
    afdb_long_json.write_text(json.dumps(afdb_long_meta, indent=2))

    ql_inrange = build_length_pmf([s for _, s in nat_inrange_records], 50, 500)
    ql_long = build_length_pmf([s for _, s in nat_long_records], 501, 950)
    ql_inrange_json.write_text(json.dumps(ql_inrange, indent=2))
    ql_long_json.write_text(json.dumps(ql_long, indent=2))

    # Pack only the accepted PDBs into lockbox_afdb_pdbs.tar.gz
    with tarfile.open(pdb_tar, "w:gz") as tf:
        for meta in afdb_inrange_meta + afdb_long_meta:
            p = out_dir / meta["pdb_rel"]
            tf.add(p, arcname=meta["pdb_rel"])

    # Clean up temporary v4.4 dump (regenerable anytime from v4_sequences.tsv)
    v4_fa_path.unlink(missing_ok=True)

    # Compute frozen v4.4 OOF thresholds
    frozen_thresholds = compute_v44_frozen_thresholds(args.eval_oof_tsv)

    prereg_spec = {
        "spec_version": "lockbox_v44_regimes_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "v44_split_sha256": v4_split_sha,
        "seed": args.seed,
        "mmseqs_exclusion_standard": {
            "alignment_mode": 3,
            "sensitivity_v44": 7.5,
            "sensitivity_viral_sprot": 7.5,
            "sensitivity_viral_nr90": 5.7,
            "evalue": 5e-2,
            "min_fident": 0.25,
            "min_max_cov": 0.30,
            "internal_cluster_id": 0.30,
        },
        "frozen_ensembles": {
            "sota_5way_z": {
                "esm2_3b_fr_z": 0.20,
                "esm2_3b_lora4_z": 0.25,
                "progen3_3b_fr_z": 0.15,
                "esmc_600m_fr_z": 0.20,
                "esmc_600m_lora8_z": 0.20,
            },
            "old_5way_z": {
                "esm2_650m_fr_z": 0.20,
                "esm2_650m_lora_z": 0.25,
                "progen3_3b_fr_z": 0.15,
                "esmc_600m_fr_z": 0.20,
                "esmc_600m_lora8_z": 0.20,
            },
        },
        "frozen_v44_oof_thresholds": frozen_thresholds,
        "tracks": {
            "track1_pilot_clean_lt25": {
                "description": "Strict <25%-ID non-viral subset of 19 untouched Round-2 generation pilot cells",
                "n_total": len(pilot_clean_records),
                "per_cell_counts": dict(sorted(pilot_clean_counts.items())),
            },
            "track2_fresh_regimes_50_500": {
                "description": "10 fresh held-out decoding & conditioning regime cells in [50..500] aa (target N=300/cell)",
                "target_n_per_cell": 300,
                "cells": [
                    {"cell": "progen3_762m_lowT", "model": "Profluent-Bio/progen3-762m", "regime": "uncond_T0.75_p0.90", "len_range": [50, 500]},
                    {"cell": "progen3_762m_highT", "model": "Profluent-Bio/progen3-762m", "regime": "uncond_T1.15_p0.98", "len_range": [50, 500]},
                    {"cell": "progen3_762m_prefix50", "model": "Profluent-Bio/progen3-762m", "regime": "clm_prefix_50pct_T1.0_p0.95", "len_range": [100, 480]},
                    {"cell": "progen2_large_lowT", "model": "hugohrban/progen2-large", "regime": "uncond_T0.75_p0.90", "len_range": [50, 500]},
                    {"cell": "progen2_large_highT", "model": "hugohrban/progen2-large", "regime": "uncond_T1.15_p0.98", "len_range": [50, 500]},
                    {"cell": "rita_xl_lowT", "model": "lightonai/RITA_xl", "regime": "uncond_T0.75_p0.90", "len_range": [50, 500]},
                    {"cell": "dplm_650m_fewsteps", "model": "airkingbd/dplm_650m", "regime": "uncond_steps25", "len_range": [50, 500]},
                    {"cell": "mpnn_fresh_t01", "model": "ProteinMPNN_v_48_020", "regime": "invfold_T0.1_rec_lt0.90", "len_range": [80, 480]},
                    {"cell": "mpnn_fresh_partial50", "model": "ProteinMPNN_v_48_020", "regime": "partial50_fixed_T0.2", "len_range": [80, 480]},
                    {"cell": "esm_if1_fresh_t02", "model": "esm_if1_gvp4_t16_142M_UR50", "regime": "invfold_T0.2_rec_lt0.90", "len_range": [80, 480]},
                ],
            },
            "track3_long_501_950": {
                "description": "6 fresh >500 aa length-extrapolation cells in [501..950] aa (target N=300/cell), evaluated at BOTH MAX_LEN=512 and MAX_LEN=1022",
                "target_n_per_cell": 300,
                "eval_max_lens": [512, 1022],
                "cells": [
                    {"cell": "long_progen3_762m", "model": "Profluent-Bio/progen3-762m", "regime": "uncond_T1.0_p0.95_long", "len_range": [501, 950]},
                    {"cell": "long_progen2_large", "model": "hugohrban/progen2-large", "regime": "uncond_T1.0_p0.95_long", "len_range": [501, 950]},
                    {"cell": "long_protgpt2", "model": "nferruz/ProtGPT2", "regime": "uncond_T1.0_k950_rp1.2_long", "len_range": [501, 950]},
                    {"cell": "long_dplm_650m", "model": "airkingbd/dplm_650m", "regime": "uncond_steps150_long", "len_range": [501, 950]},
                    {"cell": "long_mpnn_struct", "model": "ProteinMPNN_v_48_020", "regime": "invfold_T0.2_0.3_long_rec_lt0.90", "len_range": [501, 950]},
                    {"cell": "long_esm_if1_struct", "model": "esm_if1_gvp4_t16_142M_UR50", "regime": "invfold_T0.3_0.5_long_rec_lt0.90", "len_range": [501, 950]},
                ],
            },
        },
        "natural_controls": {
            "nat_inrange_50_500": {"n_total": len(nat_inrange_records), "by_stratum": nat_inrange_counts},
            "nat_long_501_1000": {"n_total": len(nat_long_records), "by_length_bin": nat_long_counts},
        },
        "input_sha256": {
            "nat_inrange_50_500.fasta": sha256_file(nat_inrange_fa),
            "nat_long_501_1000.fasta": sha256_file(nat_long_fa),
            "pilot_clean_lt25.fasta": sha256_file(pilot_clean_fa),
            "infill_donors_inrange.fasta": sha256_file(infill_fa),
            "afdb_templates_inrange.json": sha256_file(afdb_inrange_json),
            "afdb_templates_long.json": sha256_file(afdb_long_json),
            "lockbox_afdb_pdbs.tar.gz": sha256_file(pdb_tar),
        },
    }

    spec_path = out_dir / "preregistered_spec.json"
    spec_path.write_text(json.dumps(prereg_spec, indent=2))
    print(f"\n[lockbox-build] DONE! Pre-registered spec saved -> {spec_path}", flush=True)
    print(f"  nat_inrange_50_500 : {len(nat_inrange_records):,} ({nat_inrange_counts})")
    print(f"  nat_long_501_1000  : {len(nat_long_records):,} ({nat_long_counts})")
    print(f"  pilot_clean_lt25   : {len(pilot_clean_records):,} across {len(pilot_clean_counts)} cells")
    print(f"  afdb_inrange / long: {len(afdb_inrange_meta)} / {len(afdb_long_meta)} QC-passed PDBs")
    print(f"  infill_donors      : {len(infill_records)}")
    print(f"  sota_5way_z q99    : {frozen_thresholds['sota_5way_z']['v44_oof_bal_q99']:+.4f}")


if __name__ == "__main__":
    main()
