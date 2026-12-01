#!/usr/bin/env python3
"""Build unified v3 1:1 matched-family natural counterpart datasets across BOTH conditioned
AND unconditional synthetics (Waves 1-6).

Preserves all existing v2.7 conditioned pairs (`round2/matched_family_pairs_v27.tsv` +
`round2/natural_matched_family_v27.fasta`) untouched, and extends matched-family coverage
to all 40 unconditional synthetic FASTAs by searching them with MMseqs2 against the full
clean local natural library (`sprot_nonviral`, `pre2021_u50`, `post2021`, `darkmatter`,
and `aux_v26` incl. `Excised_Domains`).

Outputs (all existing FASTAs and v2.7 matched-family artifacts left untouched):
  1. `round2/matched_family_pairs_v3.tsv` (LF-terminated TSV, exact same 30-column schema as v2.7)
     All 15,309 conditioned synthetic rows (preserved from v2.7) followed by all 34,249
     unconditional synthetic rows across 40 FASTAs. Unconditional synthetics with a genuine
     full-length natural homolog (`fident >= 0.25`, `min(qcov, tcov) >= 0.50`, `e <= 1e-2`)
     receive their best eval-clean 1:1 natural counterpart; genuinely de-novo synthetics
     (`<25%-ID` / `cov < 0.50`) remain cleanly marked as unpaired (`no_nat`, NOT colliding)
     so hybrid paired training retains them as unpaired positives.
  2. `round2/natural_matched_family_v3.fasta`
     Unified clean, construct-normalized, quality-gated, strictly eval-disjoint matched-family
     natural counterparts (`0` orphans; `0` hits `>=25%-ID` vs `natural_strata_12k.fasta`,
     `sprot_viral_holdout_ref.fasta`, and all 2,682 W5.5 holdout synthetics at
     `-s 7.5 -e 5e-2 --max-seqs 5000`).
  3. `round2/README_matched_family_v3.md`
     Deterministic provenance, conditioned vs unconditional breakdown, per-cell coverage &
     collision audit, and independent post-write verification report.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import build_matched_family_negatives_v27 as bmf27  # noqa: E402
from grand_pooled_benchmark import extract_stratum  # noqa: E402

NAT_BUILD_DIR = bmf27.NAT_BUILD_DIR
NAT12K_FASTA = bmf27.NAT12K_FASTA
AUX26_FASTA = bmf27.AUX26_FASTA
AUX26_EXCL_TSV = bmf27.OUT_AUX26_EXCL_TSV
VIRAL_REF_FASTA = bmf27.VIRAL_REF_FASTA
SPROT_FASTA = bmf27.SPROT_FASTA
W55_MANIFEST_TSV = bmf27.W55_MANIFEST_TSV
W55_TRAIN_EXCL_TSV = bmf27.W55_TRAIN_EXCL_TSV

V27_PAIRS_TSV = bmf27.OUT_PAIRS_TSV
V27_MATCHED_FASTA = bmf27.OUT_MATCHED_FASTA

OUT_V3_PAIRS_TSV = ROUND2_DIR / "matched_family_pairs_v3.tsv"
OUT_V3_MATCHED_FASTA = ROUND2_DIR / "natural_matched_family_v3.fasta"
OUT_V3_README_MD = ROUND2_DIR / "README_matched_family_v3.md"

# Exact list of all 40 unconditional synthetic FASTAs across Waves 1-6 (matches trainer loaders)
UNCONDITIONAL_SYNTHETIC_SPECS: List[Tuple[str, str, str, str]] = [
    # Round 2
    ("round2", "EvoDiff", "uncond", "sequences_round2/EvoDiff.fasta"),
    ("round2", "ProtGPT2", "uncond", "sequences_round2/ProtGPT2.fasta"),
    # Wave 3
    ("wave3", "dplm_150m_base", "uncond", "sequences_wave3/dplm_150m_base.fasta"),
    ("wave3", "dplm_650m_base", "uncond", "sequences_wave3/dplm_650m_base.fasta"),
    ("wave3", "evo_38m_base", "uncond", "sequences_wave3/evo_38m_base.fasta"),
    ("wave3", "evo_640m_qlfix", "uncond", "sequences_wave3/evo_640m_qlfix.fasta"),
    ("wave3", "progen2_large_fulldist", "uncond", "sequences_wave3/progen2_large_fulldist.fasta"),
    ("wave3", "progen2_xlarge_base", "uncond", "sequences_wave3/progen2_xlarge_base.fasta"),
    ("wave3", "rita_m_base", "uncond", "sequences_wave3/rita_m_base.fasta"),
    ("wave3", "rita_xl_base", "uncond", "sequences_wave3/rita_xl_base.fasta"),
    ("wave3", "rita_xl_fulldist", "uncond", "sequences_wave3/rita_xl_fulldist.fasta"),
    # Wave 4
    ("wave4", "dayhoff_170m_uncond", "uncond", "sequences_wave4_filtered/dayhoff_170m_uncond.fasta"),
    ("wave4", "dplm2_650m_uncond", "uncond", "sequences_wave4_filtered/dplm2_650m_uncond.fasta"),
    ("wave4", "poet2_uncond", "uncond", "sequences_wave4_filtered/poet2_uncond.fasta"),
    ("wave4", "progen3_762m_fulldist", "uncond", "sequences_wave4_filtered/progen3_762m_fulldist.fasta"),
    ("wave4", "progen3_762m_uncond", "uncond", "sequences_wave4_filtered/progen3_762m_uncond.fasta"),
    # Pilot + Wave 5
    ("pilot", "pg2_fulldist_clean", "uncond", "round2/sequences_pilot/pg2_fulldist.fasta"),
    ("wave5", "progen2_large_fulldist", "uncond", "sequences_wave5_filtered/w5_progen2_large_fulldist.fasta"),
    ("wave5", "rita_xl_fulldist", "uncond", "sequences_wave5_filtered/w5_rita_xl_fulldist.fasta"),
    ("wave5", "progen3_762m_fulldist", "uncond", "sequences_wave5_filtered/w5_progen3_762m_fulldist.fasta"),
    ("wave5", "pg2_fulldist_clean", "uncond", "sequences_wave5_filtered/w5_pg2_fulldist.fasta"),
    ("wave5", "dplm2_650m_uncond_soft", "uncond", "sequences_wave5_filtered/dplm2_650m_uncond_soft.fasta"),
    ("wave5", "poet2_fulldist", "uncond", "sequences_wave5_filtered/poet2_fulldist.fasta"),
    ("wave5", "dayhoff_170m_fulldist", "uncond", "sequences_wave5_filtered/dayhoff_170m_fulldist.fasta"),
    # Wave 5.5
    ("wave55", "poet2_fulldist", "uncond", "sequences_wave55_filtered/w55_poet2_fulldist.fasta"),
    ("wave55", "EvoDiff", "uncond", "sequences_wave55_filtered/w55_evodiff_640m.fasta"),
    ("wave55", "dayhoff_170m_fulldist", "uncond", "sequences_wave55_filtered/w55_dayhoff_170m_fulldist.fasta"),
    ("wave55", "pg2_fulldist_clean", "uncond", "sequences_wave55_filtered/w55_pg2_fulldist.fasta"),
    ("wave55", "rita_xl_fulldist", "uncond", "sequences_wave55_filtered/w55_rita_xl_fulldist.fasta"),
    ("wave55", "progen3_762m_fulldist", "uncond", "sequences_wave55_filtered/w55_progen3_762m_fulldist.fasta"),
    ("wave55", "progen2_large_fulldist", "uncond", "sequences_wave55_filtered/w55_progen2_large_fulldist.fasta"),
    # Wave 6
    ("wave6", "EvoDiff", "uncond", "sequences_wave6_filtered/w6_EvoDiff.fasta"),
    ("wave6", "dayhoff_170m_fulldist", "uncond", "sequences_wave6_filtered/w6_dayhoff_170m_fulldist.fasta"),
    ("wave6", "dplm_150m_base", "uncond", "sequences_wave6_filtered/w6_dplm_150m_base.fasta"),
    ("wave6", "dplm_650m_base", "uncond", "sequences_wave6_filtered/w6_dplm_650m_base.fasta"),
    ("wave6", "evo_38m_base", "uncond", "sequences_wave6_filtered/w6_evo_38m_base.fasta"),
    ("wave6", "evo_640m_qlfix", "uncond", "sequences_wave6_filtered/w6_evo_640m_qlfix.fasta"),
    ("wave6", "pg2_fulldist_clean", "uncond", "sequences_wave6_filtered/w6_pg2_fulldist_clean.fasta"),
    ("wave6", "poet2_fulldist", "uncond", "sequences_wave6_filtered/w6_poet2_fulldist.fasta"),
    ("wave6", "progen2_xlarge_base", "uncond", "sequences_wave6_filtered/w6_progen2_xlarge_base.fasta"),
]

PAIR_FIELDNAMES: List[str] = [
    "wave",
    "cell",
    "conditioning",
    "syn_fasta",
    "syn_idx",
    "syn_header",
    "syn_seq_sha256",
    "syn_len",
    "template_kind",
    "template_id",
    "is_w55_holdout",
    "is_train_excluded",
    "hits_syn_nat12k_ge25",
    "max_id_syn_nat12k",
    "nat_id",
    "nat_source",
    "nat_stratum",
    "nat_seq_sha256",
    "nat_len",
    "syn_nat_fident",
    "hits_nat12k_ge25",
    "max_id_nat12k",
    "hit_nat12k_id",
    "hits_viral_ge25",
    "hits_w55_holdout_ge25",
    "in_aux26_ge25",
    "max_id_aux26",
    "clean_all_folds_pair",
    "n_train_syns_sharing_nat",
    "recommended_syn_weight",
]


def _parse_acc_from_header(hdr: str) -> str:
    tok = hdr.split()[0]
    if "|" in tok:
        parts = tok.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    m = re.search(r"acc=([A-Za-z0-9_]+)", hdr)
    if m:
        return m.group(1)
    return tok


def load_dedup_natural_search_db() -> Tuple[
    List[Tuple[str, str]],
    Dict[str, Tuple[str, str, str, str]],
]:
    """Load and normalize all clean local natural libraries into a deduplicated search DB.

    Returns:
      - `records`: list of `(ref_id, clean_seq)` for MMseqs2 target FASTA
      - `meta`: `ref_id -> (nat_acc, nat_source, nat_stratum, seq_sha256)`
    """
    aux26_excl_ids: Set[str] = set()
    if AUX26_EXCL_TSV.is_file():
        with AUX26_EXCL_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                aid = row.get("aux26_id", "").strip()
                if aid:
                    aux26_excl_ids.add(aid)

    seen_sha: Set[str] = set()
    records: List[Tuple[str, str]] = []
    meta: Dict[str, Tuple[str, str, str, str]] = {}
    counts_by_src: Counter[str] = Counter()

    def _add_file(path: Path, src_tag: str, default_stratum: str, use_header_stratum: bool = False, skip_ids: Optional[Set[str]] = None) -> None:
        if not path.is_file():
            return
        for hdr, raw_seq in bmf27.read_fasta(path):
            rec_id = hdr.split()[0]
            if skip_ids and rec_id in skip_ids:
                continue
            cln = bmf27.normalize_and_validate_natural(raw_seq)
            if cln is None:
                continue
            sha = bmf27.seq_sha256(cln)
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            st = extract_stratum(hdr) if use_header_stratum else default_stratum
            if st not in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"):
                st = default_stratum
            acc = _parse_acc_from_header(hdr)
            ref_id = f"nr_{len(records):07d}"
            records.append((ref_id, cln))
            meta[ref_id] = (acc, src_tag, st, sha)
            counts_by_src[f"{src_tag}:{st}"] += 1

    # 1. Curated Swiss-Prot nonviral (50-500 aa)
    _add_file(SPROT_FASTA, "uncond_sprot_mmseqs", "Pre2021_InDist")

    # 2. Existing clean 4-stratum aux_v26 pool (includes Excised_Domains!)
    _add_file(AUX26_FASTA, "uncond_aux26_mmseqs", "Pre2021_InDist", use_header_stratum=True, skip_ids=aux26_excl_ids)

    # 3. Pre-2021 UniRef50 homologs
    for p in sorted(NAT_BUILD_DIR.glob("uniprot_pre2021_sprot_uniref50_homologs*.fasta")):
        _add_file(p, "uncond_pre2021_u50_mmseqs", "Pre2021_InDist")

    # 4. Post-2021 Temporal clean + raw + UniRef50
    for pat, tag in [
        ("clean_reps_Post2021_Temporal_NonViral_*.fasta", "uncond_post2021_mmseqs"),
        ("uniprot_post2021_temporal_raw_anystart_v2.fasta", "uncond_post2021_mmseqs"),
        ("uniprot_post2021_uniref50_homologs*.fasta", "uncond_post2021_mmseqs"),
    ]:
        for p in sorted(NAT_BUILD_DIR.glob(pat)):
            _add_file(p, tag, "Post2021_Temporal")

    # 5. DarkMatter Metagenomic clean + UniProt raw
    for pat, tag in [
        ("clean_reps_DarkMatter_Metagenomic_NonViral_*.fasta", "uncond_darkmatter_mmseqs"),
        ("uniprot_dark_matter_*.fasta", "uncond_darkmatter_mmseqs"),
    ]:
        for p in sorted(NAT_BUILD_DIR.glob(pat)):
            _add_file(p, tag, "DarkMatter_Metagenomic")

    st_tot = Counter(m[2] for m in meta.values())
    print(
        f"[v3-matched] Deduplicated local natural search DB: {len(records):,} clean valid seqs | strata={dict(sorted(st_tot.items()))}",
        flush=True,
    )
    return records, meta


def run_mmseqs_cov_top_hits(
    mmseqs_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    min_seq_id: float = 0.25,
    min_cov: float = 0.50,
    sensitivity: float = 6.0,
    evalue: float = 1e-2,
    max_seqs: int = 100,
    threads: int = 8,
    split_memory_limit: str = "3G",
) -> Dict[str, List[Tuple[str, float, float, float]]]:
    """Run memory-safe MMseqs2 easy-search requiring `fident >= min_seq_id` and `min(qcov, tcov) >= min_cov`."""
    out: Dict[str, List[Tuple[str, float, float, float]]] = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="mf_v3_search_") as td_s:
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
            "-c",
            f"{min_cov:.3f}",
            "--cov-mode",
            "0",
            "--max-seqs",
            str(int(max_seqs)),
            "--split-memory-limit",
            str(split_memory_limit),
            "--format-output",
            "query,target,fident,qcov,tcov",
            "--threads",
            str(max(1, int(threads))),
            "-v",
            "0",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"mmseqs easy-search failed (rc={res.returncode}): {res.stderr.decode(errors='ignore')[:800]}")
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    q_id, t_id = parts[0], parts[1]
                    fid, qcov, tcov = float(parts[2]), float(parts[3]), float(parts[4])
                    if fid >= min_seq_id and min(qcov, tcov) >= min_cov:
                        out[q_id].append((t_id, fid, qcov, tcov))
    for q_id in out:
        out[q_id].sort(key=lambda x: (-x[1], -min(x[2], x[3]), x[0]))
    return out


def run_mmseqs_bidirectional_tagged_screen(
    mmseqs_bin: Path,
    query_fasta: Path,
    tagged_ref_fasta: Path,
    min_seq_id: float = 0.25,
    evalue: float = 5e-2,
    max_seqs: int = 5000,
    threads: int = 8,
) -> Dict[str, Dict[str, Tuple[float, str]]]:
    """Bidirectional MMseqs2 `-s 7.5 --max-seqs 5000` screen against a combined tagged reference
    FASTA whose IDs start with `<tag>|<orig_id>`, returning `tag -> {q_id: (max_fident, orig_id)}`.
    """
    by_tag: Dict[str, Dict[str, Tuple[float, str]]] = defaultdict(dict)
    with tempfile.TemporaryDirectory(prefix="mf_tagscr_") as td_s:
        td = Path(td_s)
        for direction, q_fa, t_fa, q_is_cand in (
            ("fwd", query_fasta, tagged_ref_fasta, True),
            ("rev", tagged_ref_fasta, query_fasta, False),
        ):
            out_tsv = td / f"hits_{direction}.tsv"
            tmp_d = td / f"tmp_{direction}"
            tmp_d.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(mmseqs_bin),
                "easy-search",
                str(q_fa),
                str(t_fa),
                str(out_tsv),
                str(tmp_d),
                "-s",
                "7.5",
                "-e",
                f"{evalue:g}",
                "--min-seq-id",
                f"{min_seq_id:.3f}",
                "--max-seqs",
                str(int(max_seqs)),
                "--format-output",
                "query,target,fident",
                "--threads",
                str(max(1, int(threads))),
                "-v",
                "0",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"mmseqs easy-search ({direction}) failed: {res.stderr.decode(errors='ignore')[:500]}")
            if out_tsv.is_file():
                with out_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 3:
                            continue
                        fid = float(parts[2])
                        if fid < min_seq_id:
                            continue
                        cand_id, tagged_ref_id = (parts[0], parts[1]) if q_is_cand else (parts[1], parts[0])
                        if "|" not in tagged_ref_id:
                            continue
                        tag, orig_ref = tagged_ref_id.split("|", 1)
                        d_tag = by_tag[tag]
                        prev = d_tag.get(cand_id)
                        if prev is None or fid > prev[0] or (fid == prev[0] and orig_ref < prev[1]):
                            d_tag[cand_id] = (fid, orig_ref)
    return by_tag


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified v3 matched-family natural negatives (conditioned + unconditional).")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 8))
    ap.add_argument("--sensitivity", type=float, default=6.0, help="MMseqs2 sensitivity for unconditional natural discovery.")
    ap.add_argument("--min-seq-id", type=float, default=0.25, help="Minimum fractional sequence identity for unconditional homolog match.")
    ap.add_argument("--min-cov", type=float, default=0.50, help="Minimum bidirectional alignment coverage min(qcov, tcov).")
    ap.add_argument("--split-memory-limit", type=str, default="3G")
    args = ap.parse_args()

    t0 = time.time()
    mmseqs_bin = bmf27.find_mmseqs_binary()
    print(
        f"[v3-matched] Using mmseqs={mmseqs_bin} | threads={args.threads} "
        f"| uncond search: -s {args.sensitivity:.1f} --min-seq-id {args.min_seq_id:.2f} -c {args.min_cov:.2f} --cov-mode 0",
        flush=True,
    )

    if not V27_PAIRS_TSV.is_file() or not V27_MATCHED_FASTA.is_file():
        raise FileNotFoundError(
            f"Missing v2.7 conditioned matched-family inputs ({V27_PAIRS_TSV} / {V27_MATCHED_FASTA}). "
            "Run round2/build_matched_family_negatives_v27.py first."
        )

    # 1. Load W5.5 holdout & train-leak exclusions + reconstruct all 2,682 W5.5 holdout sequences
    w55_holdout_shas: Set[str] = set()
    with W55_MANIFEST_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sha = row["seq_sha256"].strip()
            if sha:
                w55_holdout_shas.add(sha)

    w55_train_excl_shas: Set[str] = set()
    if W55_TRAIN_EXCL_TSV.is_file():
        with W55_TRAIN_EXCL_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sha = row["seq_sha256"].strip()
                if sha:
                    w55_train_excl_shas.add(sha)

    w55_holdout_recs: List[Tuple[str, str]] = []
    seen_w55_h: Set[str] = set()
    for w55_fp in sorted((REPO_ROOT / "sequences_wave55_filtered").glob("*.fasta")):
        for _hdr, seq in bmf27.read_fasta(w55_fp):
            sha = bmf27.seq_sha256(seq)
            if sha in w55_holdout_shas and sha not in seen_w55_h:
                seen_w55_h.add(sha)
                w55_holdout_recs.append((f"w55h_{len(w55_holdout_recs)}_{sha[:10]}", seq))
    print(f"[v3-matched] Reconstructed {len(w55_holdout_recs):,} W5.5 holdout sequences for leakage screening", flush=True)

    # 2. Load existing v2.7 conditioned rows & clean matched natural sequences
    v27_cond_rows: List[Dict[str, str]] = []
    with V27_PAIRS_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            v27_cond_rows.append(dict(row))

    v27_nat_by_sha: Dict[str, Tuple[str, str, str, str]] = {}
    for hdr, seq in bmf27.read_fasta(V27_MATCHED_FASTA):
        nsha = bmf27.seq_sha256(seq)
        st = extract_stratum(hdr)
        m_acc = re.search(r"\bacc=(\S+)", hdr)
        m_src = re.search(r"\bsrc=(\S+)", hdr)
        nid = m_acc.group(1) if m_acc else hdr.split()[0]
        nsrc = m_src.group(1) if m_src else "v27_matched"
        v27_nat_by_sha[nsha] = (seq, nid, nsrc, st)
    print(
        f"[v3-matched] Loaded {len(v27_cond_rows):,} v2.7 conditioned rows + {len(v27_nat_by_sha):,} clean v2.7 naturals",
        flush=True,
    )

    # 3. Load all 40 unconditional synthetic FASTAs
    uncond_rows: List[Dict[str, object]] = []
    uniq_uncond_seq_by_sha: Dict[str, str] = {}
    for wave, cell, cond, rel_path in UNCONDITIONAL_SYNTHETIC_SPECS:
        fp = REPO_ROOT / rel_path
        if not fp.is_file():
            raise FileNotFoundError(f"Missing unconditional synthetic FASTA: {fp}")
        w3_drop = bmf27.WAVE3_QUARANTINE_INDICES.get(cell, set()) if wave == "wave3" else set()
        for idx_in_file, (hdr, seq) in enumerate(bmf27.read_fasta(fp)):
            sha = bmf27.seq_sha256(seq)
            is_w55_h = 1 if (wave == "wave55" and sha in w55_holdout_shas) else 0
            is_w55_excl = 1 if (wave in ("wave55", "wave6") and sha in w55_train_excl_shas and not is_w55_h) else 0
            is_w3_q = 1 if (idx_in_file in w3_drop) else 0
            is_tr_excl = 1 if (is_w55_excl or is_w3_q) else 0
            uniq_uncond_seq_by_sha.setdefault(sha, seq)
            uncond_rows.append(
                {
                    "row_idx": len(uncond_rows),
                    "wave": wave,
                    "cell": cell,
                    "conditioning": cond,
                    "rel_path": rel_path,
                    "idx_in_file": idx_in_file,
                    "syn_header": hdr,
                    "syn_seq": seq,
                    "syn_sha256": sha,
                    "syn_len": len(seq),
                    "is_w55_holdout": is_w55_h,
                    "is_train_excluded": is_tr_excl,
                }
            )
    n_u_w55h = sum(int(r["is_w55_holdout"]) for r in uncond_rows)
    n_u_excl = sum(int(r["is_train_excluded"]) for r in uncond_rows)
    print(
        f"[v3-matched] Loaded {len(uncond_rows):,} unconditional synthetics ({len(uniq_uncond_seq_by_sha):,} unique seqs) "
        f"across {len(UNCONDITIONAL_SYNTHETIC_SPECS)} FASTAs (w55_holdout={n_u_w55h:,}, train_excl={n_u_excl:,})",
        flush=True,
    )

    # 4. Build deduplicated local natural search DB and run MMseqs2 discovery + strict leakage audits
    nat_db_recs, nat_db_meta = load_dedup_natural_search_db()
    nat_db_seq_by_id = {rid: seq for rid, seq in nat_db_recs}

    uniq_shas_sorted = sorted(uniq_uncond_seq_by_sha.keys())
    sha_to_uqid = {sha: f"u_{i:06d}" for i, sha in enumerate(uniq_shas_sorted)}

    with tempfile.TemporaryDirectory(prefix="mf_v3_work_") as td_s:
        td = Path(td_s)
        uncond_q_fa = td / "uncond_unique.fasta"
        nat_db_fa = td / "nat_db.fasta"
        w55_h_fa = td / "w55_holdout.fasta"

        bmf27.write_fasta(uncond_q_fa, [(sha_to_uqid[s], uniq_uncond_seq_by_sha[s]) for s in uniq_shas_sorted])
        bmf27.write_fasta(nat_db_fa, nat_db_recs)
        bmf27.write_fasta(w55_h_fa, w55_holdout_recs)

        t_s = time.time()
        print(
            f"[v3-matched] Searching {len(uniq_shas_sorted):,} unique unconditional synthetics against "
            f"{len(nat_db_recs):,} clean local naturals...",
            flush=True,
        )
        raw_hits = run_mmseqs_cov_top_hits(
            mmseqs_bin=mmseqs_bin,
            query_fasta=uncond_q_fa,
            target_fasta=nat_db_fa,
            min_seq_id=float(args.min_seq_id),
            min_cov=float(args.min_cov),
            sensitivity=float(args.sensitivity),
            evalue=1e-2,
            max_seqs=25,
            threads=args.threads,
            split_memory_limit=args.split_memory_limit,
        )
        print(
            f"[v3-matched] Discovery search finished in {time.time() - t_s:.1f}s: "
            f"{len(raw_hits):,} / {len(uniq_shas_sorted):,} ({100.0 * len(raw_hits) / max(1, len(uniq_shas_sorted)):.1f}%) "
            f"unique unconditional synthetics have >=1 natural hit (>=25%-ID, cov>=0.50)",
            flush=True,
        )

        # Collect ALL unique natural target IDs hit by any unconditional synthetic & pre-screen strictly at -s 7.5 -e 5e-2!
        cand_ref_ids = sorted({t_id for hlist in raw_hits.values() for (t_id, _fid, _qc, _tc) in hlist})
        t_ps = time.time()
        print(
            f"[v3-matched] Pre-screening {len(cand_ref_ids):,} unique natural candidates against combined "
            f"nat12k+viral+w55h (-s 7.5 -e 5e-2 --max-seqs 5000)...",
            flush=True,
        )

        cand_hits_n12: Dict[str, Tuple[float, str]] = {}
        cand_hits_vir: Dict[str, Tuple[float, str]] = {}
        cand_hits_w55: Dict[str, Tuple[float, str]] = {}
        cand_hits_aux26: Dict[str, Tuple[float, str]] = {}
        if cand_ref_ids:
            cand_fa = td / "uncond_nat_cands.fasta"
            bmf27.write_fasta(cand_fa, [(rid, nat_db_seq_by_id[rid]) for rid in cand_ref_ids])
            combined_eval_fa = td / "combined_eval_ref.fasta"
            comb_recs: List[Tuple[str, str]] = []
            for h, s in bmf27.read_fasta(NAT12K_FASTA):
                comb_recs.append((f"n12|{h.split()[0]}", s))
            for h, s in bmf27.read_fasta(VIRAL_REF_FASTA):
                comb_recs.append((f"vir|{h.split()[0]}", s))
            for h, s in w55_holdout_recs:
                comb_recs.append((f"w55|{h.split()[0]}", s))
            bmf27.write_fasta(combined_eval_fa, comb_recs)

            tagged_hits = run_mmseqs_bidirectional_tagged_screen(
                mmseqs_bin, cand_fa, combined_eval_fa, min_seq_id=0.25, evalue=5e-2, max_seqs=5000, threads=args.threads
            )
            cand_hits_n12 = tagged_hits.get("n12", {})
            cand_hits_vir = tagged_hits.get("vir", {})
            cand_hits_w55 = tagged_hits.get("w55", {})

        bad_cand_ids = set(cand_hits_n12.keys()) | set(cand_hits_vir.keys()) | set(cand_hits_w55.keys())
        print(
            f"[v3-matched] Candidate pre-screen complete in {time.time() - t_ps:.1f}s: "
            f"{len(cand_ref_ids) - len(bad_cand_ids):,} / {len(cand_ref_ids):,} eval-clean "
            f"(nat12k={len(cand_hits_n12):,}, viral={len(cand_hits_vir):,}, w55h={len(cand_hits_w55):,})",
            flush=True,
        )

        # Screen ALL unique unconditional synthetics themselves vs natural_strata_12k.fasta (-s 7.5 -e 1e-2 >=25%-ID)
        print("[v3-matched] Screening all unique unconditional synthetics vs natural_strata_12k.fasta (-s 7.5 -e 1e-2, >=25%-ID)...", flush=True)
        hits_uncond_syn_nat12k = bmf27.run_mmseqs_bidirectional_max(
            mmseqs_bin, uncond_q_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads
        )
        print(
            f"[v3-matched] Unconditional synthetics hitting nat12k >=25%-ID: {len(hits_uncond_syn_nat12k):,} / {len(uniq_shas_sorted):,}",
            flush=True,
        )

        # 5. Deterministic 1:1 counterpart selection per unconditional synthetic (preferring eval-clean sweet-spot 0.25..0.90)
        used_nat_cnt: Counter[str] = Counter()
        for r in uncond_rows:
            uqid = sha_to_uqid[str(r["syn_sha256"])]
            hlist = raw_hits.get(uqid, [])
            syn_len = int(r["syn_len"])
            best_choice = None
            for pass_clean_only in (True, False):
                cands_scored = []
                for t_id, fid, _qcov, _tcov in hlist:
                    is_clean = t_id not in bad_cand_ids
                    if pass_clean_only and not is_clean:
                        continue
                    nseq = nat_db_seq_by_id[t_id]
                    in_sweet = 1 if (0.25 <= fid < 0.90) else 0
                    reuse = used_nat_cnt[t_id]
                    len_diff = abs(len(nseq) - syn_len)
                    # Deterministic sort key
                    key = (-in_sweet, min(reuse, 5), -round(fid, 2), len_diff, t_id)
                    cands_scored.append((key, t_id, fid))
                if cands_scored:
                    cands_scored.sort(key=lambda x: x[0])
                    best_choice = cands_scored[0]
                    break
            if best_choice is not None:
                _, t_id, fid = best_choice
                used_nat_cnt[t_id] += 1
                acc, src_tag, st, nsha = nat_db_meta[t_id]
                r["picked_ref_id"] = t_id
                r["nat_id"] = f"UNC_{acc}"
                r["nat_source"] = src_tag
                r["nat_stratum"] = st
                r["nat_seq"] = nat_db_seq_by_id[t_id]
                r["nat_sha256"] = nsha
                r["syn_nat_fident"] = fid
            else:
                r["picked_ref_id"] = ""
                r["nat_id"] = ""
                r["nat_source"] = ""
                r["nat_stratum"] = ""
                r["nat_seq"] = ""
                r["nat_sha256"] = ""
                r["syn_nat_fident"] = 0.0

        # Check overlap vs `natural_aux_hardmine_v26.fasta` ONLY on selected unique matched naturals!
        picked_rids_uniq = sorted({str(r["picked_ref_id"]) for r in uncond_rows if str(r["picked_ref_id"])})
        if picked_rids_uniq:
            print(f"[v3-matched] Checking overlap of {len(picked_rids_uniq):,} selected matched naturals vs aux_v26 (>=25%-ID)...", flush=True)
            picked_fa = td / "uncond_picked_nats.fasta"
            bmf27.write_fasta(picked_fa, [(rid, nat_db_seq_by_id[rid]) for rid in picked_rids_uniq])
            cand_hits_aux26 = bmf27.run_mmseqs_bidirectional_max(
                mmseqs_bin, picked_fa, AUX26_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads
            )

        # 6. Fixed-point polish on all surviving unconditional matched naturals at -s 7.5 -e 5e-2!
        def _surviving_uncond_ref_ids() -> Set[str]:
            ok: Set[str] = set()
            for r in uncond_rows:
                if int(r["is_w55_holdout"]) == 1 or int(r["is_train_excluded"]) == 1:
                    continue
                if sha_to_uqid[str(r["syn_sha256"])] in hits_uncond_syn_nat12k:
                    continue
                rid = str(r["picked_ref_id"])
                if not rid:
                    continue
                if rid not in cand_hits_n12 and rid not in cand_hits_vir and rid not in cand_hits_w55:
                    ok.add(rid)
            return ok

        for polish_i in range(1, 5):
            ok_rids = sorted(_surviving_uncond_ref_ids())
            if not ok_rids:
                break
            surv_fa = td / f"uncond_surv_polish_{polish_i}.fasta"
            bmf27.write_fasta(surv_fa, [(rid, nat_db_seq_by_id[rid]) for rid in ok_rids])
            p_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            n_new = len(p_n12) + len(p_vir) + len(p_w55)
            print(
                f"[v3-matched] Fixed-point polish pass {polish_i} (N={len(ok_rids):,}): "
                f"+{len(p_n12)} nat12k, +{len(p_vir)} viral, +{len(p_w55)} w55h",
                flush=True,
            )
            cand_hits_n12.update(p_n12)
            cand_hits_vir.update(p_vir)
            cand_hits_w55.update(p_w55)
            if n_new == 0:
                break

    # 7. Format unconditional rows into exact v2.7 schema and merge with v2.7 conditioned rows
    formatted_uncond_rows: List[Dict[str, str]] = []
    uncond_nat_by_sha: Dict[str, Tuple[str, str, str, str]] = {}

    for r in uncond_rows:
        uqid = sha_to_uqid[str(r["syn_sha256"])]
        sh12 = hits_uncond_syn_nat12k.get(uqid)
        syn_h12 = 1 if sh12 else 0
        rid = str(r["picked_ref_id"])
        nsha = str(r["nat_sha256"])
        nseq = str(r["nat_seq"])

        h12 = cand_hits_n12.get(rid) if rid else None
        hvr = cand_hits_vir.get(rid) if rid else None
        hw5 = cand_hits_w55.get(rid) if rid else None
        ha26 = cand_hits_aux26.get(rid) if rid else None

        nat_safe = bool(rid and (not h12) and (not hvr) and (not hw5))
        is_clean_pair = (
            nat_safe
            and int(r["is_w55_holdout"]) == 0
            and int(r["is_train_excluded"]) == 0
            and syn_h12 == 0
        )
        if is_clean_pair and nsha and nsha not in uncond_nat_by_sha:
            uncond_nat_by_sha[nsha] = (nseq, str(r["nat_id"]), str(r["nat_source"]), str(r["nat_stratum"]))

        formatted_uncond_rows.append(
            {
                "wave": str(r["wave"]),
                "cell": str(r["cell"]),
                "conditioning": str(r["conditioning"]),
                "syn_fasta": str(r["rel_path"]),
                "syn_idx": str(r["idx_in_file"]),
                "syn_header": str(r["syn_header"]),
                "syn_seq_sha256": str(r["syn_sha256"]),
                "syn_len": str(r["syn_len"]),
                "template_kind": "uncond_mmseqs" if rid else "uncond",
                "template_id": str(r["nat_id"]).replace("UNC_", "", 1) if rid else "",
                "is_w55_holdout": str(r["is_w55_holdout"]),
                "is_train_excluded": str(r["is_train_excluded"]),
                "hits_syn_nat12k_ge25": str(syn_h12),
                "max_id_syn_nat12k": f"{sh12[0]:.4f}" if sh12 else "0.0000",
                "nat_id": str(r["nat_id"]),
                "nat_source": str(r["nat_source"]),
                "nat_stratum": str(r["nat_stratum"]),
                "nat_seq_sha256": nsha,
                "nat_len": str(len(nseq)) if nseq else "0",
                "syn_nat_fident": f"{float(r['syn_nat_fident']):.4f}",
                "hits_nat12k_ge25": "1" if h12 else "0",
                "max_id_nat12k": f"{h12[0]:.4f}" if h12 else "0.0000",
                "hit_nat12k_id": h12[1] if h12 else "",
                "hits_viral_ge25": "1" if hvr else "0",
                "hits_w55_holdout_ge25": "1" if hw5 else "0",
                "in_aux26_ge25": "1" if ha26 else "0",
                "max_id_aux26": f"{ha26[0]:.4f}" if ha26 else "0.0000",
                "clean_all_folds_pair": "1" if is_clean_pair else "0",
                "n_train_syns_sharing_nat": "0",
                "recommended_syn_weight": "0.0000",
            }
        )

    # Combine conditioned + unconditional rows (conditioned first!)
    all_v3_rows: List[Dict[str, str]] = v27_cond_rows + formatted_uncond_rows

    # Recompute unified `n_train_syns_sharing_nat`, `recommended_syn_weight`, and clean natural catalog (0 orphans!)
    unified_nat_entries: Dict[str, Dict[str, object]] = {}
    train_syns_per_nat: Counter[str] = Counter()

    for row in all_v3_rows:
        if row["clean_all_folds_pair"] != "1":
            continue
        nsha = row["nat_seq_sha256"]
        if not nsha:
            continue
        # Resolve sequence from v2.7 clean naturals (priority) or new unconditional clean naturals
        if nsha in v27_nat_by_sha:
            nseq, nid, nsrc, nst = v27_nat_by_sha[nsha]
        elif nsha in uncond_nat_by_sha:
            nseq, nid, nsrc, nst = uncond_nat_by_sha[nsha]
        else:
            continue
        train_syns_per_nat[nsha] += 1
        ent = unified_nat_entries.get(nsha)
        if ent is None:
            ent = {
                "nat_sha256": nsha,
                "nat_seq": nseq,
                "nat_id": nid,
                "nat_source": nsrc,
                "nat_stratum": nst,
                "template_ids": [],
                "paired_cells": [],
                "paired_waves": [],
                "paired_syn_shas": [],
                "n_clean_paired_syns": 0,
                "in_aux26_ge25": int(row["in_aux26_ge25"] or "0"),
            }
            unified_nat_entries[nsha] = ent
        ent["n_clean_paired_syns"] = int(ent["n_clean_paired_syns"]) + 1
        ent["in_aux26_ge25"] = max(int(ent["in_aux26_ge25"]), int(row["in_aux26_ge25"] or "0"))
        if row["template_id"]:
            ent["template_ids"].append(row["template_id"])  # type: ignore[union-attr]
        ent["paired_cells"].append(row["cell"])  # type: ignore[union-attr]
        ent["paired_waves"].append(row["wave"])  # type: ignore[union-attr]
        ent["paired_syn_shas"].append(row["syn_seq_sha256"])  # type: ignore[union-attr]

    for row in all_v3_rows:
        if row["clean_all_folds_pair"] == "1" and row["nat_seq_sha256"] in train_syns_per_nat:
            k_sh = train_syns_per_nat[row["nat_seq_sha256"]]
            row["n_train_syns_sharing_nat"] = str(k_sh)
            row["recommended_syn_weight"] = f"{1.0 / float(k_sh):.4f}"
        else:
            row["n_train_syns_sharing_nat"] = "0"
            row["recommended_syn_weight"] = "0.0000"

    # 8. Write `round2/matched_family_pairs_v3.tsv` and `round2/natural_matched_family_v3.fasta`
    with OUT_V3_PAIRS_TSV.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=PAIR_FIELDNAMES, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for row in all_v3_rows:
            wr.writerow(row)
    print(f"[write] Unified v3 pair manifest -> {OUT_V3_PAIRS_TSV} ({len(all_v3_rows):,} rows, LF)", flush=True)

    clean_entries = list(unified_nat_entries.values())
    clean_entries.sort(key=lambda e: (str(e["nat_stratum"]), str(e["nat_id"]), str(e["nat_sha256"])))
    matched_records: List[Tuple[str, str]] = []
    for idx_m, ent in enumerate(clean_entries, start=1):
        seq = str(ent["nat_seq"])
        st = str(ent["nat_stratum"])
        nid = str(ent["nat_id"])
        tmpls = sorted(set(ent["template_ids"]))  # type: ignore[arg-type]
        cells = sorted(set(ent["paired_cells"]))  # type: ignore[arg-type]
        waves = sorted(set(ent["paired_waves"]))  # type: ignore[arg-type]
        syns_full = sorted(set(ent["paired_syn_shas"]))  # type: ignore[arg-type]
        hdr = (
            f"MatchedNatV3_{idx_m:05d} stratum={st} acc={nid} len={len(seq)} "
            f"src={ent['nat_source']} template={','.join(tmpls[:8])} "
            f"paired_cells={','.join(cells)} waves={','.join(waves)} "
            f"n_syn={ent['n_clean_paired_syns']} aux26_hit={ent['in_aux26_ge25']} "
            f"paired_syn_sha256={','.join(syns_full)}"
        )
        matched_records.append((hdr, seq))
    bmf27.write_fasta(OUT_V3_MATCHED_FASTA, matched_records)
    print(f"[write] Unified v3 matched-family FASTA -> {OUT_V3_MATCHED_FASTA} ({len(matched_records):,} seqs, 0 orphans)", flush=True)

    # 9. Independent post-write MMseqs2 zero-leakage verification on `OUT_V3_MATCHED_FASTA` at -s 7.5 -e 5e-2!
    print("[verify] Running independent post-write bidirectional MMseqs2 audits (-s 7.5 -e 5e-2 --max-seqs 5000, >=25%-ID)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="mf_v3_verify_") as td_s:
        td = Path(td_s)
        w55_h_fa = td / "w55_holdout.fasta"
        bmf27.write_fasta(w55_h_fa, w55_holdout_recs)

        v_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_V3_MATCHED_FASTA, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        v_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_V3_MATCHED_FASTA, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        v_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_V3_MATCHED_FASTA, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)

    assert len(v_n12) == 0, f"LEAK: {len(v_n12)} v3 matched naturals hit natural_strata_12k >=25%-ID!"
    assert len(v_vir) == 0, f"LEAK: {len(v_vir)} v3 matched naturals hit viral holdout >=25%-ID!"
    assert len(v_w55) == 0, f"LEAK: {len(v_w55)} v3 matched naturals hit W5.5 holdout >=25%-ID!"
    print("[verify] ALL 3 INDEPENDENT POST-WRITE ZERO-LEAKAGE AUDITS PASSED AT -e 5e-2 (0 hits >=25%-ID)!", flush=True)

    # 10. Build deterministic provenance & coverage README
    def _audit_subset(rows: Sequence[Dict[str, str]]) -> Tuple[Dict[str, Counter[str]], Counter[str]]:
        by_c: Dict[str, Counter[str]] = defaultdict(Counter)
        tot_c: Counter[str] = Counter()
        for row in rows:
            if row["is_w55_holdout"] == "1" or row["is_train_excluded"] == "1":
                continue
            cell = row["cell"]
            syn_h12 = row["hits_syn_nat12k_ge25"] == "1"
            has_nat = bool(row["nat_seq_sha256"])
            clean_p = row["clean_all_folds_pair"] == "1"
            for d in (by_c[cell], tot_c):
                d["elig"] += 1
                if syn_h12:
                    d["syn12k_tot"] += 1
                if clean_p:
                    d["clean"] += 1
                    if row["in_aux26_ge25"] == "1":
                        d["in_aux26"] += 1
                    else:
                        d["net_new"] += 1
                elif not has_nat:
                    if syn_h12:
                        d["drop_syn12k_only"] += 1
                    else:
                        d["no_nat"] += 1
                else:
                    if row["hits_nat12k_ge25"] == "1":
                        d["drop_nat12k"] += 1
                    elif row["hits_viral_ge25"] == "1":
                        d["drop_viral"] += 1
                    elif row["hits_w55_holdout_ge25"] == "1":
                        d["drop_w55h"] += 1
                    elif syn_h12:
                        d["drop_syn12k"] += 1
                    else:
                        d["no_nat"] += 1
        return by_c, tot_c

    cond_by_cell, cond_tot = _audit_subset(v27_cond_rows)
    uncond_by_cell, uncond_tot = _audit_subset(formatted_uncond_rows)

    st_counts_all = Counter(str(e["nat_stratum"]) for e in clean_entries)
    st_counts_new_u = Counter(
        str(e["nat_stratum"]) for s, e in unified_nat_entries.items() if s not in v27_nat_by_sha
    )
    lens_m = [len(s) for _h, s in matched_records]
    med_l = statistics.median(lens_m) if lens_m else 0.0
    mean_l = statistics.mean(lens_m) if lens_m else 0.0

    uncond_clean_fids = [
        float(row["syn_nat_fident"])
        for row in formatted_uncond_rows
        if row["clean_all_folds_pair"] == "1"
    ]
    med_u_fid = statistics.median(uncond_clean_fids) if uncond_clean_fids else 0.0

    tot_elig_all = cond_tot["elig"] + uncond_tot["elig"]
    tot_clean_all = cond_tot["clean"] + uncond_tot["clean"]

    md_lines = [
        "# v3 Unified 1:1 Matched-Family Natural Counterpart Dataset (Conditioned + Unconditional)",
        "",
        "Built deterministically by `round2/build_matched_family_negatives_v3.py`.",
        "All existing FASTAs and v2.7 artifacts (`matched_family_pairs_v27.tsv`, `natural_matched_family_v27.fasta`) are untouched.",
        "",
        "## Headline Summary",
        f"- **Total synthetics audited (Waves 1–6, 66 FASTAs):** `{len(all_v3_rows):,}` (`{tot_elig_all:,}` active train-eligible: `{cond_tot['elig']:,}` conditioned + `{uncond_tot['elig']:,}` unconditional).",
        f"- **Unified clean 1:1 matched-family pairs:** **`{tot_clean_all:,}` / `{tot_elig_all:,}` (`{100.0 * tot_clean_all / max(1, tot_elig_all):.1f}%`)**",
        f"  - **Conditioned (Waves 1–6, preserved from v2.7):** `{cond_tot['clean']:,}` / `{cond_tot['elig']:,}` (`{100.0 * cond_tot['clean'] / max(1, cond_tot['elig']):.1f}%`)",
        f"  - **Unconditional (Waves 1–6, MMseqs2 `>=25%-ID`, `cov >= 0.50`):** **`{uncond_tot['clean']:,}` / `{uncond_tot['elig']:,}` (`{100.0 * uncond_tot['clean'] / max(1, uncond_tot['elig']):.1f}%`)** (median pairwise `fident = {med_u_fid:.3f}`; net-new vs `aux_v26`: `{uncond_tot['net_new']:,}`)",
        f"  - **Unconditional genuinely de novo (`<25%-ID` / `cov < 0.50`, clean unpaired positives):** `{uncond_tot['no_nat']:,}` / `{uncond_tot['elig']:,}` (`{100.0 * uncond_tot['no_nat'] / max(1, uncond_tot['elig']):.1f}%`)",
        f"  - **Unconditional colliding with eval sets (dropped from pairing):** `nat12k={uncond_tot['drop_nat12k']:,}`, `syn12k={uncond_tot['drop_syn12k'] + uncond_tot['drop_syn12k_only']:,}`, `viral={uncond_tot['drop_viral']:,}`, `w55h={uncond_tot['drop_w55h']:,}`",
        f"- **Unique clean matched naturals written (`round2/natural_matched_family_v3.fasta`):** **`{len(matched_records):,}`** (`+{len(matched_records) - len(v27_nat_by_sha):,}` net-new vs v2.7's `{len(v27_nat_by_sha):,}`; `0` orphans; median len `{med_l:.1f}` aa, mean `{mean_l:.1f}` aa)",
        f"  - Unified strata: `{dict(sorted(st_counts_all.items()))}`",
        f"  - Net-new unconditional-only matched naturals by stratum: `{dict(sorted(st_counts_new_u.items()))}`",
        "",
        "## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --max-seqs 5000`, bidirectional `fident >= 0.25`)",
        "- `natural_matched_family_v3.fasta` vs `natural_strata_12k.fasta`: **`0` hits**",
        "- `natural_matched_family_v3.fasta` vs `sprot_viral_holdout_ref.fasta`: **`0` hits**",
        "- `natural_matched_family_v3.fasta` vs all `2,682` W5.5 holdout synthetics: **`0` hits**",
        "",
        "## Per-Cell Coverage Audit: Unconditional Synthetics (Active Train-Eligible)",
        "| Cell | Train-Elig | Clean 1:1 Matched | Match Rate | Net-New (not in aux26) | De Novo (`no_nat`) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in sorted(uncond_by_cell.keys()):
        d = uncond_by_cell[cell]
        pct = 100.0 * d["clean"] / max(1, d["elig"])
        md_lines.append(
            f"| `{cell}` | {d['elig']:,} | {d['clean']:,} | {pct:.1f}% | "
            f"{d['net_new']:,} | {d['no_nat']:,} | {d['drop_nat12k']:,} | "
            f"{d['drop_syn12k'] + d['drop_syn12k_only']:,} | {d['drop_viral']:,} | {d['drop_w55h']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## Per-Cell Coverage Audit: Conditioned Synthetics (Preserved from v2.7)",
            "| Cell | Train-Elig | Clean 1:1 Matched | Match Rate | Net-New (not in aux26) | No Nat | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cell in sorted(cond_by_cell.keys()):
        d = cond_by_cell[cell]
        pct = 100.0 * d["clean"] / max(1, d["elig"])
        md_lines.append(
            f"| `{cell}` | {d['elig']:,} | {d['clean']:,} | {pct:.1f}% | "
            f"{d['net_new']:,} | {d['no_nat']:,} | {d['drop_nat12k']:,} | "
            f"{d['drop_syn12k'] + d['drop_syn12k_only']:,} | {d['drop_viral']:,} | {d['drop_w55h']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## Reproduction Command",
            "```bash",
            "/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_matched_family_negatives_v3.py",
            "```",
            "",
        ]
    )
    OUT_V3_README_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[write] Provenance & audit README -> {OUT_V3_README_MD}", flush=True)
    print(f"\n[DONE] Built unified v3 matched-family datasets in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
