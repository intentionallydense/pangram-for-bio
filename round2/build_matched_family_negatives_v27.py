#!/usr/bin/env python3
"""Build 1:1 matched-family natural counterpart datasets for all conditioned synthetics (Waves 1-6).

Outputs (all existing FASTAs left completely untouched):
  1. `round2/matched_family_pairs_v27.tsv` (LF-terminated TSV)
     Complete 1-row-per-conditioned-synthetic manifest across all 26 conditioned synthetic FASTAs
     (structure / inverse-folding, homolog-conditioned, and ZymCTRL EC-conditioned), with exact
     SHA-256 links, template IDs, row-preserving natural counterpart IDs/sources, pairwise
     synthetic-natural identity, strict `<25%-ID` leakage flags against `natural_strata_12k.fasta`,
     `sprot_viral_holdout_ref.fasta`, and the 2,682 W5.5 holdout synthetics, plus train-exclusion
     flags (`w55_train_leak_exclusions.tsv` + Wave-3 `near_nat_id >= 0.90` quarantine) and
     all-folds-clean pair indicator (`clean_all_folds_pair`, requiring `hits_syn_nat12k_ge25 == 0`,
     `hits_nat12k_ge25 == 0`, `hits_viral_ge25 == 0`, `hits_w55_holdout_ge25 == 0`,
     `is_w55_holdout == 0`, and `is_train_excluded == 0`).
  2. `round2/natural_matched_family_v27.fasta`
     Clean, construct-normalized, quality-gated, strictly eval-disjoint matched-family natural
     counterparts (`0` orphan naturals; `0` hits `>=25%-ID` vs `natural_strata_12k.fasta`,
     `sprot_viral_holdout_ref.fasta`, and W5.5 holdout synthetics at `-s 7.5 -e 5e-2 --max-seqs 5000`).
     Headers carry `stratum=`, `acc=`, `len=`, `src=`, `template=`, `paired_cells=`, `waves=`,
     `n_syn=`, `aux26_hit=`, and `paired_syn_sha256=` so per-fold trainers join by `nat_seq_sha256`
     and admit ONLY naturals paired to active Fold-f training synthetics (preventing any Part-B
     eval-synthetic parent leakage).
  3. `round2/aux_v26_strict_exclusions.tsv` (LF-terminated TSV)
     Lists pre-existing `AuxNatV26_*` IDs hitting `natural_strata_12k.fasta` or
     `sprot_viral_holdout_ref.fasta` at `--max-seqs 5000` (`>=25%-ID`) so trainers can drop them
     without mutating `natural_aux_hardmine_v26.fasta`.
  4. `round2/README_matched_family_v27.md`
     Deterministic provenance, per-cell coverage & collision audit, and verification report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
INPUTS_CACHE_DIR = ROUND2_DIR / "inputs_cache"

sys.path.insert(0, str(ROUND2_DIR))
from common import is_valid_synthetic_seq  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402

NAT12K_FASTA = ROUND2_DIR / "natural_strata_12k.fasta"
AUX26_FASTA = ROUND2_DIR / "natural_aux_hardmine_v26.fasta"
VIRAL_REF_FASTA = NAT_BUILD_DIR / "sprot_viral_holdout_ref.fasta"
SPROT_FASTA = NAT_BUILD_DIR / "sprot_nonviral_50_500.fasta"
W55_MANIFEST_TSV = ROUND2_DIR / "w55_holdout_clean_manifest.tsv"
W55_TRAIN_EXCL_TSV = ROUND2_DIR / "w55_train_leak_exclusions.tsv"

OUT_PAIRS_TSV = ROUND2_DIR / "matched_family_pairs_v27.tsv"
OUT_MATCHED_FASTA = ROUND2_DIR / "natural_matched_family_v27.fasta"
OUT_AUX26_EXCL_TSV = ROUND2_DIR / "aux_v26_strict_exclusions.tsv"
OUT_README_MD = ROUND2_DIR / "README_matched_family_v27.md"

# Wave-3 sequences dropped by `filter_wave3_near_nat_90` in `train_pertoken_detector.py`
WAVE3_QUARANTINE_INDICES: Dict[str, Set[int]] = {
    "dplm_650m_base": {20},
    "rita_xl_base": {64},
    "zymctrl_base": {71},
    "zymctrl_fulldist": {155},
}

# Exact list of all 26 conditioned synthetic FASTAs mapped to (wave, canonical_cell, conditioning)
CONDITIONED_SYNTHETIC_SPECS: List[Tuple[str, str, str, str]] = [
    # Part-B: Round 2 / Wave 3 / Wave 4 / Wave 5
    ("round2", "ESM-3_Open", "structure", "sequences_round2/ESM-3_Open.fasta"),
    ("round2", "ESM-IF1", "structure", "sequences_round2/ESM-IF1.fasta"),
    ("round2", "ProteinMPNN", "structure", "sequences_round2/ProteinMPNN.fasta"),
    ("round2", "Saprot", "structure", "sequences_round2/Saprot.fasta"),
    ("wave3", "zymctrl_base", "enzyme", "sequences_wave3/zymctrl_base.fasta"),
    ("wave3", "zymctrl_fulldist", "enzyme", "sequences_wave3/zymctrl_fulldist.fasta"),
    ("wave4", "dayhoff_3b_homolog", "homolog", "sequences_wave4_filtered/dayhoff_3b_homolog.fasta"),
    ("wave4", "dplm2_650m_invfold", "structure", "sequences_wave4_filtered/dplm2_650m_invfold.fasta"),
    ("wave4", "poet2_homolog", "homolog", "sequences_wave4_filtered/poet2_homolog.fasta"),
    ("wave4", "poet2_struct", "structure", "sequences_wave4_filtered/poet2_struct.fasta"),
    ("wave4", "protmamba_qlfix", "homolog", "sequences_wave4_filtered/protmamba_qlfix.fasta"),
    ("wave5", "dayhoff_3b_homolog", "homolog", "sequences_wave5_filtered/w5_dayhoff_3b_homolog.fasta"),
    ("wave5", "poet2_homolog", "homolog", "sequences_wave5_filtered/w5_poet2_homolog.fasta"),
    ("wave5", "poet2_struct", "structure", "sequences_wave5_filtered/w5_poet2_struct.fasta"),
    ("wave5", "protmamba_qlfix", "homolog", "sequences_wave5_filtered/w5_protmamba_qlfix.fasta"),
    ("wave5", "zymctrl_fulldist", "enzyme", "sequences_wave5_filtered/w5_zymctrl_fulldist.fasta"),
    # Wave 5.5 (85% train mine / 15% holdout)
    ("wave55", "dayhoff_3b_homolog", "homolog", "sequences_wave55_filtered/w55_dayhoff_3b_homolog.fasta"),
    ("wave55", "ESM-IF1", "structure", "sequences_wave55_filtered/w55_esm_if1.fasta"),
    ("wave55", "poet2_homolog", "homolog", "sequences_wave55_filtered/w55_poet2_homolog.fasta"),
    ("wave55", "poet2_struct", "structure", "sequences_wave55_filtered/w55_poet2_struct.fasta"),
    ("wave55", "protmamba_qlfix", "homolog", "sequences_wave55_filtered/w55_protmamba_qlfix.fasta"),
    ("wave55", "zymctrl_fulldist", "enzyme", "sequences_wave55_filtered/w55_zymctrl_fulldist.fasta"),
    # Wave 6 (100% training-only)
    ("wave6", "dayhoff_3b_homolog", "homolog", "sequences_wave6_filtered/w6_dayhoff_3b_homolog.fasta"),
    ("wave6", "poet2_homolog", "homolog", "sequences_wave6_filtered/w6_poet2_homolog.fasta"),
    ("wave6", "poet2_struct", "structure", "sequences_wave6_filtered/w6_poet2_struct.fasta"),
    ("wave6", "protmamba_qlfix", "homolog", "sequences_wave6_filtered/w6_protmamba_qlfix.fasta"),
]


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    cur_h: Optional[str] = None
    buf: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur_h is not None:
                    out.append((cur_h, "".join(buf).upper()))
                cur_h = s[1:]
                buf = []
            else:
                buf.append(s)
        if cur_h is not None:
            out.append((cur_h, "".join(buf).upper()))
    return out


def write_fasta(path: Path, records: Sequence[Tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for hdr, seq in records:
            fh.write(f">{hdr}\n{seq}\n")


def find_mmseqs_binary() -> Path:
    cands = [
        NAT_BUILD_DIR / "bin_x86_64" / "mmseqs" / "bin" / "mmseqs",
        NAT_BUILD_DIR / "mmseqs" / "bin" / "mmseqs",
        INPUTS_CACHE_DIR / "bin" / "mmseqs" / "bin" / "mmseqs",
    ]
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(f"mmseqs binary not found in {cands}")


def run_mmseqs_search(
    mmseqs_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    min_seq_id: float = 0.25,
    sensitivity: float = 7.5,
    evalue: float = 1e-2,
    max_seqs: int = 5000,
    threads: int = 16,
    key_by_target: bool = False,
) -> Dict[str, Tuple[float, str]]:
    """Return `key_id -> (max_fident, best_partner_id)` for all hits with `fident >= min_seq_id`.

    Uses deterministic partner-ID tie-breaking (`fid > prev_fid or (fid == prev_fid and p_id < prev_p_id)`).
    When `key_by_target=True` (reverse pass `ref -> query`), aggregates max identity per `target_id`
    so every hit candidate is captured even when one reference hits multiple candidates.
    """
    best: Dict[str, Tuple[float, str]] = {}
    with tempfile.TemporaryDirectory(prefix="mf_mmseqs_") as td_s:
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
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"mmseqs easy-search failed (rc={res.returncode}): {res.stderr.decode(errors='ignore')[:500]}")
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    q_id, t_id, fid_s = parts[0], parts[1], parts[2]
                    fid = float(fid_s)
                    if fid < min_seq_id:
                        continue
                    k_id, p_id = (t_id, q_id) if key_by_target else (q_id, t_id)
                    prev = best.get(k_id)
                    if prev is None or fid > prev[0] or (fid == prev[0] and p_id < prev[1]):
                        best[k_id] = (fid, p_id)
    return best


def run_mmseqs_bidirectional_max(
    mmseqs_bin: Path,
    query_fasta: Path,
    ref_fasta: Path,
    min_seq_id: float = 0.25,
    evalue: float = 1e-2,
    threads: int = 16,
) -> Dict[str, Tuple[float, str]]:
    """Bidirectional MMseqs2 `-s 7.5 --max-seqs 5000` check with deterministic tie-breaking."""
    fwd = run_mmseqs_search(
        mmseqs_bin, query_fasta, ref_fasta, min_seq_id=min_seq_id, evalue=evalue, threads=threads, key_by_target=False
    )
    rev = run_mmseqs_search(
        mmseqs_bin, ref_fasta, query_fasta, min_seq_id=min_seq_id, evalue=evalue, threads=threads, key_by_target=True
    )
    merged: Dict[str, Tuple[float, str]] = dict(fwd)
    for q_id, (fid, ref_id) in rev.items():
        prev = merged.get(q_id)
        if prev is None or fid > prev[0] or (fid == prev[0] and ref_id < prev[1]):
            merged[q_id] = (fid, ref_id)
    return merged


def run_mmseqs_top_hits(
    mmseqs_bin: Path,
    query_fasta: Path,
    target_fasta: Path,
    min_seq_id: float = 0.20,
    evalue: float = 1e-2,
    max_seqs: int = 150,
    threads: int = 16,
) -> Dict[str, List[Tuple[str, float, float, float]]]:
    """Return `query_id -> [(target_id, fident, qcov, tcov), ...]` sorted deterministically."""
    out: Dict[str, List[Tuple[str, float, float, float]]] = defaultdict(list)
    with tempfile.TemporaryDirectory(prefix="mf_top_") as td_s:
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
            "7.5",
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
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"mmseqs easy-search failed: {res.stderr.decode(errors='ignore')[:500]}")
        if out_tsv.is_file():
            with out_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 5:
                        continue
                    q_id, t_id = parts[0], parts[1]
                    fid, qcov, tcov = float(parts[2]), float(parts[3]), float(parts[4])
                    if fid >= min_seq_id:
                        out[q_id].append((t_id, fid, qcov, tcov))
    for q_id in out:
        out[q_id].sort(key=lambda x: (-x[1], -min(x[2], x[3]), x[0]))
    return out


def load_local_natural_lookup() -> Tuple[
    Dict[str, Tuple[str, str, str]],
    Dict[str, Tuple[str, List[str]]],
]:
    """Load exact `acc -> (seq, source_tag, stratum)` across Swiss-Prot & `.natural_build`,
    plus `cluster_id -> (stratum, [homolog_seqs])` across Waves 4-6 cluster JSONs.
    """
    acc_map: Dict[str, Tuple[str, str, str]] = {}

    def _ingest_fasta(path: Path, src_tag: str, stratum: str, overwrite: bool = False) -> int:
        if not path.is_file():
            return 0
        cnt = 0
        for hdr, seq in read_fasta(path):
            tok = hdr.split()[0]
            cands = [tok]
            if "|" in tok:
                cands.append(tok.split("|")[1])
            m = re.search(r"acc=([A-Za-z0-9_]+)", hdr)
            if m:
                cands.append(m.group(1))
            for acc in cands:
                if overwrite or acc not in acc_map:
                    acc_map[acc] = (seq, src_tag, stratum)
                    cnt += 1
        return cnt

    _ingest_fasta(SPROT_FASTA, "sprot_nonviral", "Pre2021_InDist")

    for pat, tag in [
        ("clean_reps_Post2021_Temporal_NonViral_*.fasta", "post2021_clean"),
        ("uniprot_post2021_temporal_raw_anystart_v2.fasta", "post2021_raw"),
        ("uniprot_post2021_uniref50_homologs_v26.fasta", "post2021_u50"),
        ("uniprot_post2021_uniref50_homologs_b2_v26.fasta", "post2021_u50_b2"),
    ]:
        for p in sorted(NAT_BUILD_DIR.glob(pat)):
            _ingest_fasta(p, tag, "Post2021_Temporal")

    for pat, tag in [
        ("clean_reps_DarkMatter_Metagenomic_NonViral_*.fasta", "darkmatter_clean"),
        ("uniprot_dark_matter_*.fasta", "darkmatter_raw"),
    ]:
        for p in sorted(NAT_BUILD_DIR.glob(pat)):
            _ingest_fasta(p, tag, "DarkMatter_Metagenomic")

    for pat, tag in [
        ("uniprot_pre2021_sprot_uniref50_homologs*.fasta", "pre2021_u50"),
    ]:
        for p in sorted(NAT_BUILD_DIR.glob(pat)):
            _ingest_fasta(p, tag, "Pre2021_InDist")

    cluster_map: Dict[str, Tuple[str, List[str]]] = {}
    src_to_stratum = {
        "SwissProt": "Pre2021_InDist",
        "Pre2021": "Pre2021_InDist",
        "Pre2021_InDist": "Pre2021_InDist",
        "Post2021": "Post2021_Temporal",
        "Post2021_Temporal": "Post2021_Temporal",
        "DarkMatter": "DarkMatter_Metagenomic",
        "DarkMatter_Metagenomic": "DarkMatter_Metagenomic",
    }
    json_paths = [
        INPUTS_CACHE_DIR / "protmamba_clusters.json",
        *sorted((INPUTS_CACHE_DIR / "wave5").glob("clusters_*.json")),
        *sorted((INPUTS_CACHE_DIR / "wave55").glob("clusters_*.json")),
        *sorted((INPUTS_CACHE_DIR / "wave6").glob("clusters_*.json")),
    ]
    for jp in json_paths:
        if not jp.is_file():
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else list(data.values())
        for ent in entries:
            cid = str(ent.get("cluster_id") or ent.get("rep_acc") or "")
            if not cid:
                continue
            raw_src = str(ent.get("source") or ent.get("stratum") or "SwissProt")
            st = src_to_stratum.get(raw_src, "Pre2021_InDist")
            homs = [str(s).strip().upper() for s in ent.get("homologs", []) if isinstance(s, str) and s.strip()]
            if cid not in cluster_map or len(homs) > len(cluster_map[cid][1]):
                cluster_map[cid] = (st, homs)
            if cid in acc_map and raw_src in src_to_stratum:
                seq0, tag0, _ = acc_map[cid]
                acc_map[cid] = (seq0, tag0, st)

    return acc_map, cluster_map


def parse_template_from_header(hdr: str, conditioning: str) -> Tuple[str, str]:
    m_pdb = re.search(r"pdb=(?:AF-)?([A-Za-z0-9_]+)", hdr)
    if m_pdb:
        acc = m_pdb.group(1).split("-")[0].split("_")[0]
        return "pdb", acc
    m_ctx = re.search(r"ctx=([A-Za-z0-9_]+)", hdr)
    if m_ctx:
        return "ctx", m_ctx.group(1)
    m_ec = re.search(r"EC=([0-9.\-]+)", hdr)
    if m_ec:
        return "ec", m_ec.group(1)
    return conditioning, ""


def normalize_and_validate_natural(seq: str) -> Optional[str]:
    cleaned = normalize_construct_seq(seq.strip().upper())
    if is_valid_synthetic_seq(cleaned):
        return cleaned
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 1:1 matched-family natural negatives for v2.7+ conditioned synthetics.")
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args()

    t0 = time.time()
    mmseqs_bin = find_mmseqs_binary()
    print(f"[matched-family] Using mmseqs: {mmseqs_bin} (threads={args.threads})", flush=True)

    # 1. Load W5.5 holdout SHA256 set + W5.5 train-leak exclusions so zero holdout or excluded rows leak
    w55_holdout_shas: Set[str] = set()
    w55_holdout_clean_shas: Set[str] = set()
    with W55_MANIFEST_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sha = row["seq_sha256"].strip()
            w55_holdout_shas.add(sha)
            if row.get("is_clean_lt25_cov80") == "1":
                w55_holdout_clean_shas.add(sha)

    w55_train_excl_shas: Set[str] = set()
    if W55_TRAIN_EXCL_TSV.is_file():
        with W55_TRAIN_EXCL_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                sha = row["seq_sha256"].strip()
                if sha:
                    w55_train_excl_shas.add(sha)
    print(
        f"[matched-family] Loaded W5.5 holdout manifest: {len(w55_holdout_shas):,} total "
        f"({len(w55_holdout_clean_shas):,} clean <25%-ID); train-leak exclusions: {len(w55_train_excl_shas):,}",
        flush=True,
    )

    # 2. Load natural libraries & cluster JSONs
    acc_map, cluster_map = load_local_natural_lookup()
    print(f"[matched-family] Natural lookup ready: {len(acc_map):,} accessions, {len(cluster_map):,} homolog clusters", flush=True)

    # 3. Reconstruct all 2,682 W5.5 holdout synthetics & load all 26 conditioned synthetic FASTAs
    syn_rows: List[Dict[str, object]] = []
    w55_holdout_recs: List[Tuple[str, str]] = []
    seen_w55_h: Set[str] = set()

    for w55_fp in sorted((REPO_ROOT / "sequences_wave55_filtered").glob("*.fasta")):
        for _hdr, seq in read_fasta(w55_fp):
            sha = seq_sha256(seq)
            if sha in w55_holdout_shas and sha not in seen_w55_h:
                seen_w55_h.add(sha)
                w55_holdout_recs.append((f"w55h_{len(w55_holdout_recs)}_{sha[:10]}", seq))
    print(f"[matched-family] Reconstructed {len(w55_holdout_recs):,} / {len(w55_holdout_shas):,} W5.5 holdout sequences for screening", flush=True)

    for wave, cell, cond, rel_path in CONDITIONED_SYNTHETIC_SPECS:
        fp = REPO_ROOT / rel_path
        if not fp.is_file():
            raise FileNotFoundError(f"Missing conditioned synthetic FASTA: {fp}")
        w3_drop = WAVE3_QUARANTINE_INDICES.get(cell, set()) if wave == "wave3" else set()
        for idx_in_file, (hdr, seq) in enumerate(read_fasta(fp)):
            sha = seq_sha256(seq)
            tkind, tid = parse_template_from_header(hdr, cond)
            is_w55_h = 1 if (wave == "wave55" and sha in w55_holdout_shas) else 0
            is_w55_excl = 1 if (wave in ("wave55", "wave6") and sha in w55_train_excl_shas and not is_w55_h) else 0
            is_w3_q = 1 if (idx_in_file in w3_drop) else 0
            is_tr_excl = 1 if (is_w55_excl or is_w3_q) else 0
            syn_rows.append(
                {
                    "row_idx": len(syn_rows),
                    "wave": wave,
                    "cell": cell,
                    "conditioning": cond,
                    "rel_path": rel_path,
                    "idx_in_file": idx_in_file,
                    "syn_header": hdr,
                    "syn_seq": seq,
                    "syn_sha256": sha,
                    "syn_len": len(seq),
                    "template_kind": tkind,
                    "template_id": tid,
                    "is_w55_holdout": is_w55_h,
                    "is_train_excluded": is_tr_excl,
                }
            )
    n_tr_excl = sum(int(r["is_train_excluded"]) for r in syn_rows)
    print(
        f"[matched-family] Loaded {len(syn_rows):,} conditioned synthetics across {len(CONDITIONED_SYNTHETIC_SPECS)} files "
        f"(train-excluded: {n_tr_excl:,})",
        flush=True,
    )

    # 4. Assign candidate matched natural counterpart per conditioned synthetic
    used_hom_idx: Dict[str, int] = defaultdict(int)
    zym_indices: List[int] = []

    for r in syn_rows:
        tkind = str(r["template_kind"])
        tid = str(r["template_id"])
        if tkind == "ec":
            zym_indices.append(int(r["row_idx"]))
            r["nat_seq"] = ""
            r["nat_id"] = ""
            r["nat_source"] = ""
            r["nat_stratum"] = "Pre2021_InDist"
            continue

        picked_seq: Optional[str] = None
        picked_id = f"WT_{tid}"
        picked_src = ""
        picked_st = "Pre2021_InDist"

        k_seen = used_hom_idx[tid]
        used_hom_idx[tid] = k_seen + 1

        if k_seen > 0 and tid in cluster_map:
            st_c, homs = cluster_map[tid]
            primary_seq = acc_map[tid][0] if tid in acc_map else ""
            valid_sibs = []
            for h_i, hs in enumerate(homs):
                cln = normalize_and_validate_natural(hs)
                if cln is not None and cln != primary_seq:
                    valid_sibs.append((h_i, cln))
            if valid_sibs:
                h_i, cln = valid_sibs[(k_seen - 1) % len(valid_sibs)]
                picked_seq = cln
                picked_id = f"HOM_{tid}_s{h_i}"
                picked_src = "cluster_sibling"
                picked_st = st_c

        if picked_seq is None and tid in acc_map:
            raw_s, src_tag, st = acc_map[tid]
            cln = normalize_and_validate_natural(raw_s)
            if cln is not None:
                picked_seq = cln
                picked_id = f"WT_{tid}"
                picked_src = src_tag
                picked_st = st

        if picked_seq is None and tid in cluster_map:
            st_c, homs = cluster_map[tid]
            for h_i, hs in enumerate(homs):
                cln = normalize_and_validate_natural(hs)
                if cln is not None:
                    picked_seq = cln
                    picked_id = f"HOM_{tid}_s{h_i}"
                    picked_src = "cluster_fallback"
                    picked_st = st_c
                    break

        r["nat_seq"] = picked_seq or ""
        r["nat_id"] = picked_id if picked_seq else ""
        r["nat_source"] = picked_src
        r["nat_stratum"] = picked_st

    # 4b. Resolve ZymCTRL EC-conditioned synthetics via MMseqs2 against Swiss-Prot nonviral:
    #     - Enforce full-length alignment coverage (`min(qcov, tcov) >= 0.50`) to eliminate local motif fragments.
    #     - Pre-screen ALL surviving unique candidates (not just top 15!) against nat12k/viral/w55h at `-e 5e-2`.
    #     - Sort deterministically with `t_id` tie-breaker.
    if zym_indices:
        print(f"[matched-family] Searching {len(zym_indices):,} ZymCTRL synthetics against Swiss-Prot ({SPROT_FASTA.name})...", flush=True)
        with tempfile.TemporaryDirectory(prefix="mf_zym_step_") as td_s:
            td = Path(td_s)
            zym_fa = td / "zym.fasta"
            write_fasta(zym_fa, [(f"z_{i}", str(syn_rows[i]["syn_seq"])) for i in zym_indices])
            zym_hits_raw = run_mmseqs_top_hits(
                mmseqs_bin, zym_fa, SPROT_FASTA, min_seq_id=0.20, evalue=1e-2, max_seqs=100, threads=args.threads
            )

            sprot_lookup = {h.split()[0]: s for h, s in read_fasta(SPROT_FASTA)}
            zym_hits: Dict[str, List[Tuple[str, float, float, float]]] = {}
            cand_clean_seq: Dict[str, str] = {}
            for q_id, hlist in zym_hits_raw.items():
                filt = []
                for t_id, fid, qcov, tcov in hlist:
                    if min(qcov, tcov) < 0.50:
                        continue
                    if t_id not in sprot_lookup:
                        continue
                    if t_id not in cand_clean_seq:
                        cln = normalize_and_validate_natural(sprot_lookup[t_id])
                        cand_clean_seq[t_id] = cln or ""
                    if cand_clean_seq[t_id]:
                        filt.append((t_id, fid, qcov, tcov))
                zym_hits[q_id] = filt

            cand_sprot_ids = sorted(tid for tid, seq_c in cand_clean_seq.items() if seq_c)
            bad_zym_cands: Set[str] = set()
            if cand_sprot_ids:
                cand_fa = td / "zym_cands.fasta"
                write_fasta(cand_fa, [(cid, cand_clean_seq[cid]) for cid in cand_sprot_ids])
                w55_h_fa = td / "w55h.fasta"
                write_fasta(w55_h_fa, w55_holdout_recs)
                h_n12 = run_mmseqs_bidirectional_max(mmseqs_bin, cand_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
                h_vir = run_mmseqs_bidirectional_max(mmseqs_bin, cand_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
                h_w55 = run_mmseqs_bidirectional_max(mmseqs_bin, cand_fa, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
                bad_zym_cands = set(h_n12.keys()) | set(h_vir.keys()) | set(h_w55.keys())
                print(
                    f"[matched-family] ZymCTRL candidate enzymes (cov>=0.50): {len(cand_sprot_ids):,} unique pre-screened, "
                    f"{len(cand_sprot_ids) - len(bad_zym_cands):,} eval-clean (<25%-ID @ -e 5e-2)",
                    flush=True,
                )

            used_zym_nat: Counter[str] = Counter()
            n_zym_matched = 0
            for i in zym_indices:
                q_id = f"z_{i}"
                hlist = zym_hits.get(q_id, [])
                syn_len = int(syn_rows[i]["syn_len"])
                best_choice = None
                for pass_clean_only in (True, False):
                    cands_scored = []
                    for t_id, fid, _qcov, _tcov in hlist:
                        cln = cand_clean_seq.get(t_id, "")
                        if not cln:
                            continue
                        is_clean = t_id not in bad_zym_cands
                        if pass_clean_only and not is_clean:
                            continue
                        in_sweet = 1 if (0.25 <= fid < 0.90) else 0
                        reuse = used_zym_nat[t_id]
                        len_diff = abs(len(cln) - syn_len)
                        # Minimize sort tuple (deterministic via final `t_id` tie-breaker!)
                        key = (-in_sweet, min(reuse, 5), -round(fid, 2), len_diff, t_id)
                        cands_scored.append((key, t_id, cln, fid))
                    if cands_scored:
                        cands_scored.sort(key=lambda x: x[0])
                        best_choice = cands_scored[0]
                        break
                if best_choice is not None:
                    _, t_id, cln, fid = best_choice
                    used_zym_nat[t_id] += 1
                    syn_rows[i]["nat_seq"] = cln
                    syn_rows[i]["nat_id"] = f"EC_{syn_rows[i]['template_id']}_{t_id}"
                    syn_rows[i]["nat_source"] = "zymctrl_sprot_mmseqs"
                    syn_rows[i]["nat_stratum"] = "Pre2021_InDist"
                    syn_rows[i]["syn_nat_fident_pre"] = fid
                    n_zym_matched += 1
            print(f"[matched-family] Matched {n_zym_matched:,} / {len(zym_indices):,} ZymCTRL synthetics (min_cov>=0.50)", flush=True)

    # 5. Deduplicate unique candidate matched natural sequences by SHA-256 and run strict MMseqs2 audits!
    nat_by_sha: Dict[str, Dict[str, object]] = {}
    for r in syn_rows:
        nseq = str(r["nat_seq"])
        if not nseq:
            r["nat_sha256"] = ""
            continue
        nsha = seq_sha256(nseq)
        r["nat_sha256"] = nsha
        if nsha not in nat_by_sha:
            nat_by_sha[nsha] = {
                "q_id": f"nat_{len(nat_by_sha):05d}",
                "nat_sha256": nsha,
                "nat_seq": nseq,
                "nat_id": str(r["nat_id"]),
                "nat_source": str(r["nat_source"]),
                "nat_stratum": str(r["nat_stratum"]),
                "template_ids": [],
                "paired_cells": [],
                "paired_waves": [],
                "paired_syn_shas": [],
                "n_clean_paired_syns": 0,
            }

    print(f"[matched-family] Unique valid candidate matched naturals: {len(nat_by_sha):,}", flush=True)

    with tempfile.TemporaryDirectory(prefix="mf_screen_") as td_s:
        td = Path(td_s)
        nat_q_fa = td / "nat_candidates.fasta"
        w55_h_fa = td / "w55_holdout.fasta"
        syn_q_fa = td / "all_cond_syn.fasta"

        write_fasta(nat_q_fa, [(str(v["q_id"]), str(v["nat_seq"])) for v in nat_by_sha.values()])
        write_fasta(w55_h_fa, w55_holdout_recs)
        write_fasta(syn_q_fa, [(f"s_{int(r['row_idx'])}", str(r["syn_seq"])) for r in syn_rows])

        print("[matched-family] Running bidirectional MMseqs2 (-s 7.5, -e 5e-2, >=25%-ID) vs natural_strata_12k.fasta...", flush=True)
        hits_nat12k = run_mmseqs_bidirectional_max(mmseqs_bin, nat_q_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)

        print("[matched-family] Running bidirectional MMseqs2 (-s 7.5, -e 5e-2, >=25%-ID) vs sprot_viral_holdout_ref.fasta...", flush=True)
        hits_viral = run_mmseqs_bidirectional_max(mmseqs_bin, nat_q_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)

        print("[matched-family] Running bidirectional MMseqs2 (-s 7.5, -e 5e-2, >=25%-ID) vs W5.5 holdout synthetics...", flush=True)
        hits_w55h = run_mmseqs_bidirectional_max(mmseqs_bin, nat_q_fa, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)

        print("[matched-family] Checking overlap against existing natural_aux_hardmine_v26.fasta (>=25%-ID)...", flush=True)
        hits_aux26 = run_mmseqs_bidirectional_max(mmseqs_bin, nat_q_fa, AUX26_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads)

        print("[matched-family] Screening conditioned synthetics themselves vs natural_strata_12k.fasta (>=25%-ID)...", flush=True)
        hits_syn_nat12k = run_mmseqs_bidirectional_max(mmseqs_bin, syn_q_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads)

        print("[matched-family] Measuring pairwise synthetic-vs-matched-natural identity (-e 1.0, max_seqs=200)...", flush=True)
        hits_syn_to_nat = run_mmseqs_top_hits(
            mmseqs_bin, syn_q_fa, nat_q_fa, min_seq_id=0.15, evalue=1.0, max_seqs=200, threads=args.threads
        )

        # Determine which naturals have >=1 surviving clean pair (requiring hits_syn_nat12k == 0,
        # not W5.5 holdout, not train-excluded) and run fixed-point polish at the SAME `-e 5e-2`!
        def _surviving_shas() -> Set[str]:
            ok_shas: Set[str] = set()
            for r in syn_rows:
                if int(r["is_w55_holdout"]) == 1 or int(r["is_train_excluded"]) == 1:
                    continue
                if f"s_{int(r['row_idx'])}" in hits_syn_nat12k:
                    continue
                nsha = str(r["nat_sha256"])
                if not nsha or nsha not in nat_by_sha:
                    continue
                qid = str(nat_by_sha[nsha]["q_id"])
                if qid not in hits_nat12k and qid not in hits_viral and qid not in hits_w55h:
                    ok_shas.add(nsha)
            return ok_shas

        for polish_i in range(1, 5):
            ok_s = _surviving_shas()
            surv_recs = [(str(nat_by_sha[s]["q_id"]), str(nat_by_sha[s]["nat_seq"])) for s in sorted(ok_s)]
            surv_fa = td / f"surv_polish_{polish_i}.fasta"
            write_fasta(surv_fa, surv_recs)
            p_n12 = run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_vir = run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_w55 = run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            n_new = len(p_n12) + len(p_vir) + len(p_w55)
            print(
                f"[matched-family] Fixed-point polish pass {polish_i} (-e 5e-2, N={len(surv_recs):,}): "
                f"+{len(p_n12)} nat12k, +{len(p_vir)} viral, +{len(p_w55)} w55h",
                flush=True,
            )
            hits_nat12k.update(p_n12)
            hits_viral.update(p_vir)
            hits_w55h.update(p_w55)
            if n_new == 0:
                break

        # Also audit pre-existing `natural_aux_hardmine_v26.fasta` at `--max-seqs 5000` to emit `aux_v26_strict_exclusions.tsv`
        print("[matched-family] Auditing natural_aux_hardmine_v26.fasta at --max-seqs 5000 for strict trainer exclusions...", flush=True)
        aux26_n12 = run_mmseqs_bidirectional_max(mmseqs_bin, AUX26_FASTA, NAT12K_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads)
        aux26_vir = run_mmseqs_bidirectional_max(mmseqs_bin, AUX26_FASTA, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads)

    # Write `round2/aux_v26_strict_exclusions.tsv` (leaving `natural_aux_hardmine_v26.fasta` untouched!)
    aux26_excl_rows: List[Tuple[str, str, float, str]] = []
    for aid, (fid, partner) in sorted(aux26_n12.items()):
        aux26_excl_rows.append((aid, "hits_nat12k_ge25", fid, partner))
    for aid, (fid, partner) in sorted(aux26_vir.items()):
        aux26_excl_rows.append((aid, "hits_viral_ge25", fid, partner))
    with OUT_AUX26_EXCL_TSV.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow(["aux26_id", "reason", "fident", "hit_ref_id"])
        for aid, reason, fid, partner in aux26_excl_rows:
            wr.writerow([aid, reason, f"{fid:.4f}", partner])
    print(f"[write] Strict aux_v26 exclusion list -> {OUT_AUX26_EXCL_TSV} ({len(aux26_excl_rows)} rows)", flush=True)

    # 6. Annotate every unique natural candidate and populate paired metadata strictly from surviving clean pairs
    for nsha, ent in nat_by_sha.items():
        qid = str(ent["q_id"])
        h12 = hits_nat12k.get(qid)
        hvr = hits_viral.get(qid)
        hw5 = hits_w55h.get(qid)
        ha26 = hits_aux26.get(qid)

        ent["max_id_nat12k"] = h12[0] if h12 else 0.0
        ent["hit_nat12k_id"] = h12[1] if h12 else ""
        ent["hits_nat12k_ge25"] = 1 if h12 else 0
        ent["max_id_viral"] = hvr[0] if hvr else 0.0
        ent["hits_viral_ge25"] = 1 if hvr else 0
        ent["max_id_w55h"] = hw5[0] if hw5 else 0.0
        ent["hits_w55h_ge25"] = 1 if hw5 else 0
        ent["max_id_aux26"] = ha26[0] if ha26 else 0.0
        ent["in_aux26_ge25"] = 1 if ha26 else 0
        ent["nat_eval_safe"] = 1 if (not h12 and not hvr and not hw5) else 0

    clean_nat_shas: Set[str] = set()
    train_syns_per_nat: Counter[str] = Counter()
    for r in syn_rows:
        r_idx = int(r["row_idx"])
        nsha = str(r["nat_sha256"])
        ent = nat_by_sha.get(nsha)
        syn_hits_12k = 1 if (f"s_{r_idx}" in hits_syn_nat12k) else 0
        is_clean_pair = (
            ent is not None
            and int(ent["nat_eval_safe"]) == 1
            and int(r["is_w55_holdout"]) == 0
            and int(r["is_train_excluded"]) == 0
            and syn_hits_12k == 0
        )
        r["is_clean_pair"] = 1 if is_clean_pair else 0
        if is_clean_pair and ent is not None:
            clean_nat_shas.add(nsha)
            train_syns_per_nat[nsha] += 1
            ent["n_clean_paired_syns"] = int(ent["n_clean_paired_syns"]) + 1
            ent["template_ids"].append(str(r["template_id"]))  # type: ignore[union-attr]
            ent["paired_cells"].append(str(r["cell"]))  # type: ignore[union-attr]
            ent["paired_waves"].append(str(r["wave"]))  # type: ignore[union-attr]
            ent["paired_syn_shas"].append(str(r["syn_sha256"]))  # type: ignore[union-attr]

    # 7. Write master pair manifest `round2/matched_family_pairs_v27.tsv` (LF line endings!)
    fieldnames = [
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

    with OUT_PAIRS_TSV.open("w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for r in syn_rows:
            r_idx = int(r["row_idx"])
            nsha = str(r["nat_sha256"])
            ent = nat_by_sha.get(nsha)
            sh12 = hits_syn_nat12k.get(f"s_{r_idx}")

            sn_fid = float(r.get("syn_nat_fident_pre", 0.0))
            if ent is not None:
                target_qid = str(ent["q_id"])
                for t_q, fid, _qc, _tc in hits_syn_to_nat.get(f"s_{r_idx}", []):
                    if t_q == target_qid:
                        sn_fid = max(sn_fid, fid)
                        break
                # Exact ungapped positional identity fallback for equal-length pairs (e.g. low-recovery inverse folding)
                s_seq = str(r["syn_seq"])
                n_seq = str(ent["nat_seq"])
                if len(s_seq) == len(n_seq) and len(s_seq) > 0:
                    pos_id = sum(1 for a, b in zip(s_seq, n_seq) if a == b) / float(len(s_seq))
                    sn_fid = max(sn_fid, pos_id)

            is_clean_pair = int(r["is_clean_pair"])
            k_share = train_syns_per_nat[nsha] if is_clean_pair else 0
            rec_w = (1.0 / float(k_share)) if k_share > 0 else 0.0

            wr.writerow(
                {
                    "wave": r["wave"],
                    "cell": r["cell"],
                    "conditioning": r["conditioning"],
                    "syn_fasta": r["rel_path"],
                    "syn_idx": r["idx_in_file"],
                    "syn_header": r["syn_header"],
                    "syn_seq_sha256": r["syn_sha256"],
                    "syn_len": r["syn_len"],
                    "template_kind": r["template_kind"],
                    "template_id": r["template_id"],
                    "is_w55_holdout": r["is_w55_holdout"],
                    "is_train_excluded": r["is_train_excluded"],
                    "hits_syn_nat12k_ge25": 1 if sh12 else 0,
                    "max_id_syn_nat12k": f"{sh12[0]:.4f}" if sh12 else "0.0000",
                    "nat_id": str(r["nat_id"]),
                    "nat_source": str(r["nat_source"]),
                    "nat_stratum": str(r["nat_stratum"]) if ent else "",
                    "nat_seq_sha256": nsha,
                    "nat_len": len(str(ent["nat_seq"])) if ent else 0,
                    "syn_nat_fident": f"{sn_fid:.4f}",
                    "hits_nat12k_ge25": ent["hits_nat12k_ge25"] if ent else 0,
                    "max_id_nat12k": f"{float(ent['max_id_nat12k']):.4f}" if ent else "0.0000",
                    "hit_nat12k_id": ent["hit_nat12k_id"] if ent else "",
                    "hits_viral_ge25": ent["hits_viral_ge25"] if ent else 0,
                    "hits_w55_holdout_ge25": ent["hits_w55h_ge25"] if ent else 0,
                    "in_aux26_ge25": ent["in_aux26_ge25"] if ent else 0,
                    "max_id_aux26": f"{float(ent['max_id_aux26']):.4f}" if ent else "0.0000",
                    "clean_all_folds_pair": is_clean_pair,
                    "n_train_syns_sharing_nat": k_share,
                    "recommended_syn_weight": f"{rec_w:.4f}",
                }
            )
    print(f"[write] Master pair manifest -> {OUT_PAIRS_TSV} ({len(syn_rows):,} rows, LF)", flush=True)

    # 8. Write `round2/natural_matched_family_v27.fasta` (0 orphan naturals, exact docstring header schema!)
    clean_entries = [nat_by_sha[s] for s in clean_nat_shas]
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
            f"MatchedNatV27_{idx_m:05d} stratum={st} acc={nid} len={len(seq)} "
            f"src={ent['nat_source']} template={','.join(tmpls)} "
            f"paired_cells={','.join(cells)} waves={','.join(waves)} "
            f"n_syn={ent['n_clean_paired_syns']} aux26_hit={ent['in_aux26_ge25']} "
            f"paired_syn_sha256={','.join(syns_full)}"
        )
        matched_records.append((hdr, seq))
    write_fasta(OUT_MATCHED_FASTA, matched_records)
    print(f"[write] Matched-family natural FASTA -> {OUT_MATCHED_FASTA} ({len(matched_records):,} seqs, 0 orphans)", flush=True)

    # 9. Independent post-write MMseqs2 zero-leakage verification on `OUT_MATCHED_FASTA` at `-e 5e-2` (stricter than `1e-2`)!
    print("[verify] Running independent post-write bidirectional MMseqs2 audits (-s 7.5 -e 5e-2 --max-seqs 5000, >=25%-ID)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="mf_verify_") as td_s:
        td = Path(td_s)
        w55_h_fa = td / "w55_holdout.fasta"
        write_fasta(w55_h_fa, w55_holdout_recs)

        v_m_n12 = run_mmseqs_bidirectional_max(mmseqs_bin, OUT_MATCHED_FASTA, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        v_m_vir = run_mmseqs_bidirectional_max(mmseqs_bin, OUT_MATCHED_FASTA, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        v_m_w55 = run_mmseqs_bidirectional_max(mmseqs_bin, OUT_MATCHED_FASTA, w55_h_fa, min_seq_id=0.25, evalue=5e-2, threads=args.threads)

    assert len(v_m_n12) == 0, f"LEAK: {len(v_m_n12)} matched naturals hit natural_strata_12k >=25%-ID!"
    assert len(v_m_vir) == 0, f"LEAK: {len(v_m_vir)} matched naturals hit viral holdout >=25%-ID!"
    assert len(v_m_w55) == 0, f"LEAK: {len(v_m_w55)} matched naturals hit W5.5 holdout >=25%-ID!"
    print("[verify] ALL 3 INDEPENDENT POST-WRITE ZERO-LEAKAGE AUDITS PASSED AT -e 5e-2 (0 hits >=25%-ID)!", flush=True)

    # 10. Build deterministic provenance & coverage README (no wall-clock timestamps!)
    by_cell_wave: Dict[Tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    by_cell_all: Dict[str, Counter[str]] = defaultdict(Counter)

    for r in syn_rows:
        r_idx = int(r["row_idx"])
        nsha = str(r["nat_sha256"])
        ent = nat_by_sha.get(nsha)
        if int(r["is_w55_holdout"]) == 1 or int(r["is_train_excluded"]) == 1:
            continue
        k_cw = (str(r["cell"]), str(r["wave"]), str(r["conditioning"]))
        syn_h12 = 1 if (f"s_{r_idx}" in hits_syn_nat12k) else 0
        for d in (by_cell_wave[k_cw], by_cell_all[str(r["cell"])]):
            d["total_train_elig"] += 1
            if syn_h12:
                d["syn_hits_nat12k"] += 1
            if ent is None:
                d["no_nat_found"] += 1
            elif int(r["is_clean_pair"]) == 1:
                d["clean_matched"] += 1
                if int(ent["in_aux26_ge25"]) == 1:
                    d["already_in_aux26"] += 1
                else:
                    d["net_new_family"] += 1
            else:
                if syn_h12 and int(ent["nat_eval_safe"]) == 1:
                    d["drop_syn_nat12k"] += 1
                elif int(ent["hits_nat12k_ge25"]) == 1:
                    d["drop_nat12k"] += 1
                elif int(ent["hits_viral_ge25"]) == 1:
                    d["drop_viral"] += 1
                elif int(ent["hits_w55h_ge25"]) == 1:
                    d["drop_w55h"] += 1

    st_counts = Counter(str(e["nat_stratum"]) for e in clean_entries)
    tot_elig = sum(d["total_train_elig"] for d in by_cell_all.values())
    tot_clean = sum(d["clean_matched"] for d in by_cell_all.values())
    tot_net_new = sum(d["net_new_family"] for d in by_cell_all.values())
    tot_drop12k = sum(d["drop_nat12k"] for d in by_cell_all.values())
    tot_dropsyn12k = sum(d["drop_syn_nat12k"] for d in by_cell_all.values())
    tot_dropvir = sum(d["drop_viral"] for d in by_cell_all.values())
    tot_dropw55 = sum(d["drop_w55h"] for d in by_cell_all.values())
    tot_nonat = sum(d["no_nat_found"] for d in by_cell_all.values())
    tot_syn12k = sum(d["syn_hits_nat12k"] for d in by_cell_all.values())
    tot_w55h = sum(int(r["is_w55_holdout"]) for r in syn_rows)

    lens_m = [len(s) for _h, s in matched_records]
    med_l = statistics.median(lens_m) if lens_m else 0.0
    mean_l = statistics.mean(lens_m) if lens_m else 0.0

    md_lines = [
        "# v2.7 1:1 Matched-Family Natural Counterpart Dataset",
        "",
        "Built deterministically by `round2/build_matched_family_negatives_v27.py`.",
        "All existing FASTAs (`natural_strata_12k.fasta`, `natural_aux_hardmine_v26.fasta`, `sequences_*/*.fasta`) are completely untouched.",
        "",
        "## Headline Summary",
        f"- **Total conditioned synthetics audited (Waves 1–6):** `{len(syn_rows):,}` (`{tot_elig:,}` active train-eligible; `{tot_w55h:,}` W5.5 holdout; `{n_tr_excl:,}` excluded via `w55_train_leak_exclusions.tsv` / Wave-3 quarantine).",
        f"- **Clean 1:1 matched-family pairs (all-folds eval-safe, incl. `hits_syn_nat12k_ge25 == 0`):** **`{tot_clean:,}` / `{tot_elig:,}` (`{100.0 * tot_clean / max(1, tot_elig):.1f}%`)**",
        f"  - Net-new families not already covered at `>=25%-ID` in `natural_aux_hardmine_v26.fasta`: **`{tot_net_new:,}`**",
        f"  - Already had a `>=25%-ID` natural in `aux_v26`: `{tot_clean - tot_net_new:,}`",
        "- **Excluded from matched natural pool (preserving zero eval leakage):**",
        f"  - Template/counterpart hits `natural_strata_12k.fasta` at `>=25%-ID`: `{tot_drop12k:,}`",
        f"  - Synthetic itself hits `natural_strata_12k.fasta` at `>=25%-ID` (template safe): `{tot_dropsyn12k:,}` (total train-elig synthetics hitting `nat12k`: `{tot_syn12k:,}`)",
        f"  - Template/counterpart hits `sprot_viral_holdout_ref.fasta` at `>=25%-ID`: `{tot_dropvir:,}`",
        f"  - Template/counterpart hits W5.5 holdout synthetics at `>=25%-ID`: `{tot_dropw55:,}`",
        f"  - No valid full-coverage (`cov >= 0.50`) natural found (ZymCTRL `<20%-ID` de-novo-like + low-complexity WTs): `{tot_nonat:,}`",
        f"- **Unique clean matched naturals written (`round2/natural_matched_family_v27.fasta`):** **`{len(matched_records):,}`** (`0` orphan naturals; median len `{med_l:.1f}` aa, mean `{mean_l:.1f}` aa)",
        f"  - Strata: `{dict(sorted(st_counts.items()))}`",
        f"- **Strict `aux_v26` exclusion list (`round2/aux_v26_strict_exclusions.tsv`):** `{len(aux26_excl_rows)}` borderline `AuxNatV26_*` IDs caught at `--max-seqs 5000` (`nat12k={len(aux26_n12)}`, `viral={len(aux26_vir)}`).",
        "",
        "## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --max-seqs 5000`, bidirectional `fident >= 0.25`)",
        "- `natural_matched_family_v27.fasta` vs `natural_strata_12k.fasta`: **`0` hits**",
        "- `natural_matched_family_v27.fasta` vs `sprot_viral_holdout_ref.fasta`: **`0` hits**",
        "- `natural_matched_family_v27.fasta` vs all `2,682` W5.5 holdout synthetics: **`0` hits**",
        "",
        "## Per-Cell Coverage Audit (Active Train-Eligible Conditioned Synthetics)",
        "| Cell | Train-Elig | Clean 1:1 Matched | Coverage | Net-New (not in aux26) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` | No Nat |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in sorted(by_cell_all.keys()):
        d = by_cell_all[cell]
        cov_pct = 100.0 * d["clean_matched"] / max(1, d["total_train_elig"])
        md_lines.append(
            f"| `{cell}` | {d['total_train_elig']:,} | {d['clean_matched']:,} | {cov_pct:.1f}% | "
            f"{d['net_new_family']:,} | {d['drop_nat12k']:,} | {d['drop_syn_nat12k']:,} | "
            f"{d['drop_viral']:,} | {d['drop_w55h']:,} | {d['no_nat_found']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## Per-(Cell, Wave) Breakdown",
            "| Cell | Wave | Cond | Train-Elig | Clean 1:1 Matched | Coverage | Drop `nat12k` | Drop `syn12k` | Drop `w55h` |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cell, wave, cond in sorted(by_cell_wave.keys()):
        d = by_cell_wave[(cell, wave, cond)]
        cov_pct = 100.0 * d["clean_matched"] / max(1, d["total_train_elig"])
        md_lines.append(
            f"| `{cell}` | `{wave}` | `{cond}` | {d['total_train_elig']:,} | {d['clean_matched']:,} | "
            f"{cov_pct:.1f}% | {d['drop_nat12k']:,} | {d['drop_syn_nat12k']:,} | {d['drop_w55h']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## Fold-Safe Trainer Integration Rules (DO NOT pass flat to `--aux-natural-fasta`!)",
            "1. Join `matched_family_pairs_v27.tsv` with `natural_matched_family_v27.fasta` by `nat_seq_sha256` **inside each fold `f`**, admitting ONLY pairs where `clean_all_folds_pair == 1` AND `syn_seq_sha256` belongs to Fold `f`'s active training positives (after `filter_wave3_near_nat_90`, `w55_train_leak_exclusions.tsv`, and `oob_val_syn` carving).",
            "2. Carve `oob_val_nat` strictly from `natural_aux_hardmine_v26.fasta` (after dropping `aux_v26_strict_exclusions.tsv` and any `AuxNatV26_*` hitting active Fold-`f` matched naturals or Fold-`f` eval/W5.5-holdout templates), and filter `oob_val_nat` against BOTH `train_nat` and `train_syn` at `>=25%-ID`.",
            "3. Bypass `--aux-nat-caps` and `q99.7` pruning for admitted Fold-`f` matched naturals; recompute `1 / k_active_fold_f` dynamically per fold so each matched family keeps exact `50:50` weight parity (`sum(w_syn, F) == sum(w_nat, F)`), and normalize background `w_neg` per stratum.",
            "4. When `--stage-b-crossfit` is enabled, co-assign matched `(syn, nat)` pairs to the same `S0`/`S1` half.",
            "",
            "## Reproduction Command",
            "```bash",
            "/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_matched_family_negatives_v27.py",
            "```",
            "",
        ]
    )
    OUT_README_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[write] Provenance & audit README -> {OUT_README_MD}", flush=True)
    print(f"\n[DONE] Built clean matched-family datasets in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
