#!/usr/bin/env python3
"""Build strictly eval-disjoint (<25%-ID), source-stratified Wave-6 conditioning inputs in round2/inputs_cache/wave6/.

Guarantees:
  1. Zero cluster (`sprot30_cluster.tsv`), accession, secondary-accession exact sequence, AFDB backbone,
     or EC overlap with:
       - `round2/natural_strata_12k.fasta` (+ `9k`, `combined`, `Disjoint`)
       - `round2/.natural_build/sprot_viral_holdout_ref.fasta` (+ `VIRAL_KEYWORDS` & `(fragment)` exclusion)
       - ALL Wave 1-5.5 emitted conditioning templates (`manifest.json`, `protmamba_clusters.json`, and all
         emitted clusters/monomers in `inputs_cache/wave5/*.json` & `inputs_cache/wave55/*.json`)
       - ALL Wave 1-5.5 synthetic FASTAs (`sequences*/*.fasta` and `round2/sequences_pilot/*.fasta`).
     Matched-family training design: overlap with `round2/natural_aux_hardmine_v26.fasta` is intentionally
     ALLOWED so the detector cannot exploit a protein-family shortcut (`run_wave6_all.sh` enforces `<0.90`
     near-natural & sibling-ortholog identity filtering via `w6_trembl_cluster_members_ref.fasta.gz`).
  2. Multi-pass undiluted MMseqs2 `<25%` sequence identity (`easy-search -s 7.5 -e 1e-2 --max-seqs 5000`,
     dropping any alignment with `fident >= 0.25`) of EVERY candidate homolog and AFDB monomer against:
       - Pass 1: `natural_strata_12k.fasta` (undiluted 12,000 benchmark naturals, bidirectional)
       - Pass 2: `sprot_viral_holdout_ref.fasta` (undiluted 17,932 held-out viral proteins, bidirectional)
       - Pass 3: `eval_synthetics_holdout` (all 15,298 Part-B + 2,682 W5.5 stress-eval synthetics, bidirectional)
       - Pass 4: ALL Wave 1-5.5 emitted template sequences
       - Pass 5: ALL Wave 1-5.5 emitted synthetic sequences.
  3. Cross-group `<25%-ID` (`-s 7.5`) pairwise deduplication across all candidate `SwissProt`, `Post2021`,
     and 100%-post-2022 `DarkMatter` homolog clusters and AFDB monomers (`0` cross-pool hits `>= 0.25`),
     stratified to `50% SwissProt / 35% Post2021 / 15% DarkMatter`.
  4. Continuous `[50, 500]` aa $Q(L)$-matched weighted round-robin allocation across:
       - `clusters_poet2_w6_{a,b,c}.json` (500 Q(L)-matched >=3-homolog clusters each -> 3 x 360 = 1,080 seqs)
       - `clusters_dayhoff_w6.json`       (1,450 Q(L)-matched >=3-homolog clusters -> 1,000 seqs)
       - `clusters_protmamba_w6.json`     (1,400 Q(L)-matched >=3-homolog clusters -> 1,000 seqs)
       - `afdb_poet2_struct_w6_{a,b}.json`(550 Q(L)-matched AFDB v4 F1 monomers each, `mean_plddt >= 70.0` & `term_dis <= 0.50` -> 2 x 300 = 600 seqs)
       - `w6_trembl_cluster_members_ref.fasta.gz` (all un-prompted sibling members of selected homolog clusters for `<0.90` copy filtering)
       - `exclude_zymctrl_ecs_w6.txt`     (all ECs used across Waves 1-5.5)
       - `README.md`                       (provenance & independent 0-hit verification summary)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CANONICAL_AA,
    MAX_LEN,
    MIN_LEN,
    is_valid_synthetic_seq,
    parse_fasta,
    sample_target_lengths,
)
from build_wave5_inputs import (  # noqa: E402
    CLUSTER_TSV,
    INPUTS_CACHE,
    MANIFEST_JSON,
    NAT_DISJOINT,
    NAT_STRATA_9K,
    NAT_STRATA_COMBINED,
    PROTMAMBA_JSON,
    REPO_ROOT,
    ROUND2_DIR,
    SPROT_FASTA,
    WAVE5_DIR,
    extract_regex_tokens,
    find_mmseqs_bin,
    load_clusters,
    load_sprot_seqs,
    select_diverse_homologs,
)
from build_natural_pool import (  # noqa: E402
    fetch_uniprot_paginated,
)
from build_wave55_inputs import (  # noqa: E402
    AFDB_QC_CACHE_PATH as W55_AFDB_QC_CACHE_PATH,
    FOLDCOMP_DB_DIR,
    _fetch_and_validate_foldcomp_monomer,
)

WAVE55_DIR = INPUTS_CACHE / "wave55"
WAVE6_DIR = INPUTS_CACHE / "wave6"

NAT_STRATA_12K = ROUND2_DIR / "natural_strata_12k.fasta"
NAT_AUX_V1 = ROUND2_DIR / "natural_aux_hardmine_pool.fasta"
NAT_AUX_V26 = ROUND2_DIR / "natural_aux_hardmine_v26.fasta"
VIRAL_HOLDOUT_FASTA = ROUND2_DIR / ".natural_build" / "sprot_viral_holdout_ref.fasta"
PRE2021_CLEAN_REPS_FASTA = (
    ROUND2_DIR / ".natural_build" / "clean_reps_Pre2021_InDist_vs_Templates_Viral_n35772_r11993128_s6.0.fasta"
)
POST2021_CLEAN_REPS_FASTA = (
    ROUND2_DIR / ".natural_build" / "clean_reps_Post2021_Temporal_NonViral_n107976_r125655881_s6.0.fasta"
)
POST2021_RAW_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_post2021_temporal_raw_anystart_v2.fasta"
SPROT_UNIREF50_HOMOLOGS_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_pre2021_sprot_uniref50_homologs_v26.fasta"
SPROT_UNIREF50_HOMOLOGS_B2_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_pre2021_sprot_uniref50_homologs_b2_v26.fasta"
POST2021_UNIREF50_HOMOLOGS_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_post2021_uniref50_homologs_v26.fasta"
POST2021_UNIREF50_HOMOLOGS_B2_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_post2021_uniref50_homologs_b2_v26.fasta"
DARK_TREMBL_50_249_FASTA = ROUND2_DIR / ".natural_build" / "uniprot_dark_matter_post2022_trembl_50_249_v26.fasta"
# Strictly 100% post-2022 (`date_created:[2022-01-01 TO *]`) DarkMatter raw FASTAs (zero pre-2022 or anydate MAGs)
DARK_RAW_FASTAS = (
    ROUND2_DIR / ".natural_build" / "uniprot_dark_matter_post2022_raw_anystart_v2.fasta",
    ROUND2_DIR / ".natural_build" / "uniprot_dark_matter_post2022_long250_500_v26.fasta",
    ROUND2_DIR / ".natural_build" / "uniprot_dark_matter_post2022_trembl_250_500_v26.fasta",
    DARK_TREMBL_50_249_FASTA,
)
TREMBL_SIBLING_REF_GZ = WAVE6_DIR / "w6_trembl_cluster_members_ref.fasta.gz"
TMP_AFDB_QC_CACHE = Path("/tmp/afdb_qc_cache_wave6.json")

# Target source stratification across all 5 Wave-6 homolog pools (gracefully backfilled if a source runs short)
HOMOLOG_SOURCE_SHARES: Dict[str, float] = {
    "SwissProt": 0.50,
    "Post2021": 0.35,
    "DarkMatter": 0.15,
}

MAX_FIDENT = 0.25
VIRAL_KEYWORDS = (
    "virus", "viral", "viridae", "phage", "bacteriophage",
    "viroid", "hiv-1", "hiv-2", "lentivirus", "retrovirus",
    "capsid", "virion", "provir",
)

WAVE_ALL_FASTA_DIRS = [
    REPO_ROOT / "sequences",
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4",
    REPO_ROOT / "sequences_wave4_filtered",
    REPO_ROOT / "sequences_wave5",
    REPO_ROOT / "sequences_wave5_filtered",
    REPO_ROOT / "sequences_wave55",
    REPO_ROOT / "sequences_wave55_filtered",
    ROUND2_DIR / "sequences_pilot",
]

HOMOLOG_SPECS: List[Tuple[str, int, int, Path]] = [
    ("poet2_w6_a", 2026651, 500, WAVE6_DIR / "clusters_poet2_w6_a.json"),
    ("poet2_w6_b", 2026652, 500, WAVE6_DIR / "clusters_poet2_w6_b.json"),
    ("poet2_w6_c", 2026653, 500, WAVE6_DIR / "clusters_poet2_w6_c.json"),
    ("dayhoff_w6", 2026654, 1450, WAVE6_DIR / "clusters_dayhoff_w6.json"),
    ("protmamba_w6", 2026655, 1400, WAVE6_DIR / "clusters_protmamba_w6.json"),
]

AFDB_SPECS: List[Tuple[str, int, int, Path]] = [
    ("poet2_struct_w6_a", 2026661, 550, WAVE6_DIR / "afdb_poet2_struct_w6_a.json"),
    ("poet2_struct_w6_b", 2026662, 550, WAVE6_DIR / "afdb_poet2_struct_w6_b.json"),
]


def load_foldcomp_index_readonly() -> Dict[str, Tuple[int, int]]:
    """Read cached `afdb_swissprot_v4.{lookup,index}` without writing to `round2/.natural_build/`."""
    lookup_p = FOLDCOMP_DB_DIR / "afdb_swissprot_v4.lookup"
    index_p = FOLDCOMP_DB_DIR / "afdb_swissprot_v4.index"
    if not lookup_p.is_file() or not index_p.is_file():
        raise FileNotFoundError(f"Missing foldcomp index files in {FOLDCOMP_DB_DIR}")

    id_to_acc: Dict[int, str] = {}
    with open(lookup_p, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("AF-") and "-F1-" in parts[1]:
                acc = parts[1][3:].split("-")[0]
                id_to_acc[int(parts[0])] = acc

    spans: Dict[str, Tuple[int, int]] = {}
    with open(index_p, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                acc = id_to_acc.get(int(parts[0]))
                if acc is not None:
                    spans[acc] = (int(parts[1]), int(parts[2]))
    print(f"[foldcomp] Indexed {len(spans):,} Swiss-Prot AFDB v4 F1 monomer structures (read-only).")
    return spans


def _extract_header_accs(hdr: str) -> List[str]:
    accs: List[str] = []
    for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
        accs.append(m)
        if "-" in m:
            accs.append(m.split("-")[0])
    tok0 = hdr.split()[0] if hdr.split() else ""
    if "|" in tok0:
        parts = tok0.split("|")
        if len(parts) >= 2 and parts[1]:
            accs.append(parts[1])
    elif tok0 and not tok0.startswith(("AuxNat", "Nat_", "Pre2021", "Post2021", "DarkMatter", "Excised")):
        accs.append(tok0[6:] if tok0.startswith("viral_") else tok0)
    for tok in hdr.split():
        if "|" in tok:
            for p in tok.split("|"):
                if p:
                    accs.append(p)
    return accs


def collect_exclusions_and_ref_sets(
    seq_to_accs: Dict[str, List[str]],
    aux_v26_path: Path,
) -> Tuple[Set[str], Set[str], Dict[str, List[str]], Set[str]]:
    """Collect `(excluded_accs, excluded_exact_seqs, named_mmseqs_ref_sets, aux_v26_accs_diag)`.

    Strictly excludes ALL evaluation holdouts (`natural_strata_12k.fasta`, `sprot_viral_holdout_ref.fasta`)
    and ALL Waves 1-5.5 templates & synthetics (protecting 5-fold CV, W5.5 stress holdout, and LOAO).

    Intentionally ALLOWS Wave-6 (training-only) conditioning templates/homologs to share protein families
    with training auxiliary naturals (`natural_aux_hardmine_v26.fasta`) so the detector cannot cheat via
    protein-family shortcuts between synthetic templates and training naturals (`run_wave6_all.sh` still
    filters every generated Wave-6 synthetic to `<0.90` near-natural identity against `natural_aux_v26`).
    """
    excluded_accs: Set[str] = set()
    excluded_seqs: Set[str] = set()
    aux_v26_accs_diag: Set[str] = set()

    def ingest_fasta(fp: Path, record_exclusions: bool = True) -> List[str]:
        seqs_out: List[str] = []
        if not fp.is_file():
            return seqs_out
        seen_local: Set[str] = set()
        for hdr, seq in parse_fasta(fp):
            if record_exclusions:
                excluded_seqs.add(seq)
            if seq not in seen_local:
                seen_local.add(seq)
                seqs_out.append(seq)
            if record_exclusions:
                for acc in seq_to_accs.get(seq, []):
                    excluded_accs.add(acc)
                for acc in _extract_header_accs(hdr):
                    excluded_accs.add(acc)
            else:
                for acc in seq_to_accs.get(seq, []):
                    aux_v26_accs_diag.add(acc)
                for acc in _extract_header_accs(hdr):
                    aux_v26_accs_diag.add(acc)
        return seqs_out

    nat_12k_seqs = ingest_fasta(NAT_STRATA_12K, record_exclusions=True)
    for extra_nat_fp in (NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT):
        if extra_nat_fp.is_file():
            ingest_fasta(extra_nat_fp, record_exclusions=True)
    viral_seqs = ingest_fasta(VIRAL_HOLDOUT_FASTA, record_exclusions=True)
    # Read aux_v26 only for paired-family diagnostics (NOT excluded from Wave-6 conditioning!)
    _aux_v26_seqs_diag = ingest_fasta(aux_v26_path, record_exclusions=False) if aux_v26_path.is_file() else []

    # First scan ALL Wave 1-5.5 emitted synthetic FASTAs so we know which W5/W5.5 template clusters/monomers
    # actually produced emitted synthetics (allowing un-emitted spares in wave5/ & wave55/ to be reclaimed!).
    emitted_w1_w55_accs: Set[str] = set()
    syn_seqs: List[str] = []
    seen_syn: Set[str] = set()
    for fdir in WAVE_ALL_FASTA_DIRS:
        if not fdir.is_dir():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            toks = extract_regex_tokens(fp, ["ctx", "pdb", "src"])
            for val in toks["ctx"] + toks["src"]:
                emitted_w1_w55_accs.add(val)
                excluded_accs.add(val)
            for val in toks["pdb"]:
                emitted_w1_w55_accs.add(val)
                excluded_accs.add(val)
                if val.startswith("AF-"):
                    emitted_w1_w55_accs.add(val[3:])
                    excluded_accs.add(val[3:])
            for _, seq in parse_fasta(fp):
                excluded_seqs.add(seq)
                for sacc in seq_to_accs.get(seq, []):
                    excluded_accs.add(sacc)
                if seq not in seen_syn:
                    seen_syn.add(seq)
                    syn_seqs.append(seq)

    # Exact Part-B + W5.5 15% stress-eval holdout synthetics for bidirectional <25%-ID eval-holdout verification
    import train_pertoken_detector as tpd

    pb_cells, pb_nat = tpd.load_pertoken_benchmark_sequences(
        NAT_STRATA_12K, wave5_dir=REPO_ROOT / "sequences_wave5_filtered"
    )
    eval_syn_holdout: List[str] = []
    seen_eval_syn: Set[str] = set()
    for cd in pb_cells.values():
        for s in cd.seqs:
            if s not in seen_eval_syn:
                seen_eval_syn.add(s)
                eval_syn_holdout.append(s)
    seen_locked = set(pb_nat.seqs) | seen_eval_syn
    w55_filt_dir = REPO_ROOT / "sequences_wave55_filtered"
    if w55_filt_dir.is_dir():
        w55_pools = tpd.load_wave55_auxiliary_pool(w55_filt_dir, pb_cells, holdout_frac=0.15, extra_seen=seen_locked)
        for wp in w55_pools.values():
            for s in wp.eval_seqs:
                if s not in seen_eval_syn:
                    seen_eval_syn.add(s)
                    eval_syn_holdout.append(s)

    # Wave 1-5.5 emitted template JSONs (`manifest.json`, `protmamba_clusters.json`, and emitted rows in `wave5/` & `wave55/`)
    tmpl_seqs: List[str] = []
    seen_tmpl: Set[str] = set()

    def add_tmpl(s: str) -> None:
        if s:
            excluded_seqs.add(s)
            for sacc in seq_to_accs.get(s, []):
                excluded_accs.add(sacc)
            if s not in seen_tmpl:
                seen_tmpl.add(s)
                tmpl_seqs.append(s)

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for pool in manifest.get("afdb_pools", {}).values():
        for entry in pool:
            if entry.get("acc"):
                excluded_accs.add(str(entry["acc"]))
            if entry.get("native_seq"):
                add_tmpl(str(entry["native_seq"]))

    if PROTMAMBA_JSON.is_file():
        for entry in json.loads(PROTMAMBA_JSON.read_text(encoding="utf-8")):
            if entry.get("cluster_id"):
                excluded_accs.add(str(entry["cluster_id"]))
            for hseq in entry.get("homologs", []):
                add_tmpl(str(hseq))

    reclaimed_spares = 0
    for wdir in (WAVE5_DIR, WAVE55_DIR):
        if not wdir.is_dir():
            continue
        for jp in sorted(wdir.glob("*.json")):
            for entry in json.loads(jp.read_text(encoding="utf-8")):
                eid = str(entry.get("cluster_id") or entry.get("acc") or "")
                e_seqs = [str(h) for h in entry.get("homologs", [])]
                if entry.get("native_seq"):
                    e_seqs.append(str(entry["native_seq"]))
                was_emitted = (
                    (eid and (eid in emitted_w1_w55_accs or eid in excluded_accs))
                    or any(s in excluded_seqs for s in e_seqs)
                )
                if was_emitted:
                    if eid:
                        excluded_accs.add(eid)
                    for s_e in e_seqs:
                        add_tmpl(s_e)
                else:
                    reclaimed_spares += 1
    print(f"[reclaim] Reclaimed {reclaimed_spares:,} un-emitted spare W5/W5.5 template entries for Wave-6 eligibility.")

    ref_sets = {
        "natural_strata_12k": nat_12k_seqs,
        "sprot_viral_holdout": viral_seqs,
        "eval_synthetics_holdout": eval_syn_holdout,
        "w1_w55_templates": tmpl_seqs,
        "w1_w55_synthetics": syn_seqs,
    }
    return excluded_accs, excluded_seqs, ref_sets, aux_v26_accs_diag


def mmseqs_flag_sequences_ge_fident(
    queries: Dict[str, str],
    targets: Sequence[str],
    mmseqs_bin: str,
    label: str,
    max_fident: float = MAX_FIDENT,
    sensitivity: str = "7.5",
    threads: int = 16,
    bidirectional: bool = False,
    evalue: str = "1e-2",
) -> Set[str]:
    """Return query keys with ANY MMseqs2 alignment `fident >= max_fident` (`-s 7.5 -e <evalue> --min-seq-id 0.25`)."""
    if not queries or not targets:
        return set()
    tmp_root = Path(tempfile.mkdtemp(prefix=f"w6_mmseqs_{label}_"))
    try:
        q_fa = tmp_root / "queries.fa"
        t_fa = tmp_root / "targets.fa"
        res_tsv = tmp_root / "hits.tsv"
        scr = tmp_root / "scr"

        qid_to_key: Dict[str, str] = {}
        with open(q_fa, "w", encoding="utf-8") as qfh:
            for idx, (k, s) in enumerate(queries.items(), 1):
                qid = f"q{idx}"
                qid_to_key[qid] = k
                qfh.write(f">{qid}\n{s}\n")

        seen_t: Set[str] = set()
        t_cnt = 0
        with open(t_fa, "w", encoding="utf-8") as tfh:
            for s in targets:
                if s and s not in seen_t:
                    seen_t.add(s)
                    t_cnt += 1
                    tfh.write(f">t{t_cnt}\n{s}\n")
        if t_cnt == 0:
            return set()

        cmd = [
            mmseqs_bin,
            "easy-search",
            str(q_fa),
            str(t_fa),
            str(res_tsv),
            str(scr),
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--min-seq-id",
            str(max_fident),
            "--max-seqs",
            "5000",
            "--format-output",
            "query,target,fident",
            "--threads",
            str(threads),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True)
        flagged: Set[str] = set()
        if res_tsv.exists():
            with open(res_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    qid, _, fid_str = parts[:3]
                    fid = float(fid_str)
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= max_fident and qid in qid_to_key:
                        flagged.add(qid_to_key[qid])

        if bidirectional:
            rem_q = {k: v for k, v in queries.items() if k not in flagged}
            if rem_q:
                q_rem_fa = tmp_root / "queries_rem.fa"
                rev_tsv = tmp_root / "hits_rev.tsv"
                scr_rev = tmp_root / "scr_rev"
                rem_id_to_key: Dict[str, str] = {}
                with open(q_rem_fa, "w", encoding="utf-8") as qfh:
                    for idx, (k, s) in enumerate(rem_q.items(), 1):
                        qid = f"rq{idx}"
                        rem_id_to_key[qid] = k
                        qfh.write(f">{qid}\n{s}\n")
                subprocess.run(
                    [
                        mmseqs_bin,
                        "easy-search",
                        str(t_fa),
                        str(q_rem_fa),
                        str(rev_tsv),
                        str(scr_rev),
                        "-s",
                        str(sensitivity),
                        "-e",
                        str(evalue),
                        "--min-seq-id",
                        str(max_fident),
                        "--max-seqs",
                        "5000",
                        "--format-output",
                        "query,target,fident",
                        "--threads",
                        str(threads),
                        "-v",
                        "0",
                    ],
                    check=True,
                )
                if rev_tsv.exists():
                    with open(rev_tsv, "r", encoding="utf-8") as rfh:
                        for line in rfh:
                            parts = line.strip().split("\t")
                            if len(parts) < 3:
                                continue
                            _, tid, fid_str = parts[:3]
                            fid = float(fid_str)
                            if fid > 1.0:
                                fid /= 100.0
                            if fid >= max_fident and tid in rem_id_to_key:
                                flagged.add(rem_id_to_key[tid])

        dir_tag = "bidir" if bidirectional else "fwd"
        print(
            f"  [mmseqs -s {sensitivity} -e {evalue} {dir_tag}] vs {label:<22} ({t_cnt:>6,} refs): "
            f"flagged {len(flagged):>6,}/{len(queries):,} query seqs"
        )
        return flagged
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _build_uniprot_fasta_clusters(
    fasta_paths: Sequence[Path],
    source_label: str,
    excluded_accs: Set[str],
    excluded_seqs: Set[str],
    skip_accs: Set[str],
    mmseqs_bin: str,
    threads: int,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Cluster unused non-viral UniProt sequences at `<30%` identity (`-c 0.80`)."""
    existing = [p for p in fasta_paths if p.is_file()]
    if not existing:
        return {}, {}

    seqs_map: Dict[str, str] = {}
    seen_s: Set[str] = set(excluded_seqs)
    for fp in existing:
        for hdr, seq in parse_fasta(fp):
            h_low = hdr.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low:
                continue
            if any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            acc = hdr.split()[0]
            if "|" in acc and len(acc.split("|")) >= 2:
                acc = acc.split("|")[1]
            if acc in excluded_accs or acc in skip_accs or acc in seqs_map or seq in seen_s:
                continue
            if not (MIN_LEN <= len(seq) <= MAX_LEN) or any(c not in CANONICAL_AA for c in seq):
                continue
            if not is_valid_synthetic_seq(seq):
                continue
            seen_s.add(seq)
            seqs_map[acc] = seq

    if not seqs_map:
        return {}, {}

    tmp_root = Path(tempfile.mkdtemp(prefix=f"w6_{source_label}_clu30_"))
    try:
        in_fa = tmp_root / f"{source_label}.fa"
        clu_pre = tmp_root / "clu"
        scr = tmp_root / "scr"
        with open(in_fa, "w", encoding="utf-8") as fh:
            for acc, seq in seqs_map.items():
                fh.write(f">{acc}\n{seq}\n")
        subprocess.run(
            [
                mmseqs_bin,
                "easy-cluster",
                str(in_fa),
                str(clu_pre),
                str(scr),
                "--min-seq-id",
                "0.30",
                "-c",
                "0.80",
                "--cov-mode",
                "0",
                "--threads",
                str(threads),
                "-v",
                "0",
            ],
            check=True,
        )
        clusters_out: Dict[str, List[str]] = defaultdict(list)
        with open(f"{clu_pre}_cluster.tsv", "r", encoding="utf-8") as cfh:
            for line in cfh:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    clusters_out[parts[0]].append(parts[1])
        n_ge3 = sum(1 for m in clusters_out.values() if len(m) >= 3)
        print(
            f"[{source_label}] Clustered {len(seqs_map):,} unused non-viral proteins -> "
            f"{len(clusters_out):,} <30%-ID clusters ({n_ge3:,} with >=3 members)."
        )
        return clusters_out, seqs_map
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _fetch_targeted_uniref50_orthologs_fasta(
    seed_accs: Sequence[str],
    cache_fasta: Path,
    date_filter_clause: str,
    label: str,
    min_clu_size: int = 3,
    max_clu_size: int = 50,
    max_clusters: int = 3400,
    workers: int = 8,
) -> None:
    """Resolve `UniRef50_*` clusters (`min_clu_size..max_clu_size` members) for `seed_accs` via
    `/uniref/search` and stream canonical `[50, 500]` aa non-viral orthologs from `/uniprotkb/stream`
    into `cache_fasta` (cached idempotently with `<cache_fasta>.complete`).
    """
    complete_p = cache_fasta.with_suffix(".complete")
    if cache_fasta.is_file() and cache_fasta.stat().st_size > 0 and complete_p.is_file():
        print(f"[uniref50-{label}] Using cached {cache_fasta.name}")
        return
    if not seed_accs:
        return

    t0 = time.time()
    batches_acc = [list(seed_accs[i : i + 30]) for i in range(0, len(seed_accs), 30)]

    def _lookup_batch(b_accs: List[str]) -> List[str]:
        q = "(" + " OR ".join(f"uniprot_id:{a}" for a in b_accs) + ") AND identity:0.5"
        url = (
            "https://rest.uniprot.org/uniref/search?query="
            + urllib.parse.quote(q)
            + "&fields=id,count&format=tsv&size=60"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-v26/1.0"})
                with urllib.request.urlopen(req, timeout=40) as resp:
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res_ids in ex.map(_lookup_batch, batches_acc):
            for cid in res_ids:
                if cid not in seen_clu:
                    seen_clu.add(cid)
                    clu_ids.append(cid)
    if len(clu_ids) > max_clusters:
        rng_c = random.Random(2026701)
        rng_c.shuffle(clu_ids)
        clu_ids = clu_ids[:max_clusters]
    print(
        f"[uniref50-{label}] Resolved {len(clu_ids):,} UniRef50 clusters ({min_clu_size}..{max_clu_size} members) "
        f"from {len(seed_accs):,} clean seeds in {time.time() - t0:.1f}s; streaming UniProtKB members..."
    )
    if not clu_ids:
        return

    batches_clu = [clu_ids[i : i + 25] for i in range(0, len(clu_ids), 25)]

    def _stream_clu_batch(b_clus: List[str]) -> List[Tuple[str, str]]:
        q_clu = " OR ".join(f"uniref_cluster_50:{c}" for c in b_clus)
        full_q = f"({q_clu}) AND ({date_filter_clause}) AND (length:[50 TO 500]) AND (fragment:false) NOT (taxonomy_id:10239)"
        url = (
            "https://rest.uniprot.org/uniprotkb/stream?query="
            + urllib.parse.quote(full_q)
            + "&format=fasta&compressed=true"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-v26/1.0"})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    raw_txt = gzip.decompress(resp.read()).decode("utf-8", errors="replace")
                recs: List[Tuple[str, str]] = []
                hdr: Optional[str] = None
                chunks: List[str] = []
                for line in raw_txt.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith(">"):
                        if hdr is not None:
                            seq = "".join(chunks).upper()
                            h_low = hdr.lower()
                            if (
                                "(fragment)" not in h_low
                                and not any(vk in h_low for vk in VIRAL_KEYWORDS)
                                and MIN_LEN <= len(seq) <= MAX_LEN
                                and all(ch in CANONICAL_AA for ch in seq)
                                and is_valid_synthetic_seq(seq)
                            ):
                                tok0 = hdr.split()[0]
                                acc = tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0
                                recs.append((acc, seq))
                        hdr = line[1:].strip()
                        chunks = []
                    else:
                        chunks.append(line)
                if hdr is not None:
                    seq = "".join(chunks).upper()
                    h_low = hdr.lower()
                    if (
                        "(fragment)" not in h_low
                        and not any(vk in h_low for vk in VIRAL_KEYWORDS)
                        and MIN_LEN <= len(seq) <= MAX_LEN
                        and all(ch in CANONICAL_AA for ch in seq)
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
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for batch_recs in ex.map(_stream_clu_batch, batches_clu):
            for acc, seq in batch_recs:
                if acc not in kept_map:
                    kept_map[acc] = seq

    cache_fasta.parent.mkdir(parents=True, exist_ok=True)
    tmp_fa = cache_fasta.with_suffix(".fasta.tmp")
    with open(tmp_fa, "w", encoding="utf-8") as fh:
        for acc, seq in kept_map.items():
            fh.write(f">{acc}\n{seq}\n")
    os.replace(tmp_fa, cache_fasta)
    complete_p.write_text(f"{len(kept_map)}\n", encoding="utf-8")
    print(
        f"[uniref50-{label}] Cached {len(kept_map):,} valid non-viral orthologs -> {cache_fasta.name} "
        f"({time.time() - t0:.1f}s total)."
    )


def enrich_sprot_and_build_post2021_clusters(
    sprot_clusters: Dict[str, List[str]],
    excluded_reps: Set[str],
    excluded_accs: Set[str],
    excluded_seqs: Set[str],
    sprot_seqs: Dict[str, str],
    fc_spans: Dict[str, Tuple[int, int]],
    mmseqs_bin: str,
    threads: int,
    skip_fetch: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, str], Set[str], Dict[str, List[str]], Dict[str, str]]:
    """Enrich unused `<3`-member Swiss-Prot `sprot30` reps with pre-2021 UniRef50 orthologs (reserving a
    clean `<3`-member AFDB monomer pool untouched so AFDB monomers never cannibalize Swiss-Prot clusters),
    and build expanded Post-2021 `<30%-ID` clusters so Wave-6 hits `50% SwissProt / 35% Post2021 / 15% DarkMatter`.
    """
    rng_seed = random.Random(2026705)
    pre_clean_set: Set[str] = set()
    if PRE2021_CLEAN_REPS_FASTA.is_file():
        for h, _ in parse_fasta(PRE2021_CLEAN_REPS_FASTA):
            tok0 = h.split()[0]
            pre_clean_set.add(tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0)

    sp_aug_clusters: Dict[str, List[str]] = {}
    sp_aug_seqs: Dict[str, str] = dict(sprot_seqs)
    small_clean_cands: List[str] = []
    small_other_cands: List[str] = []

    for rep, mems in sprot_clusters.items():
        if rep in excluded_reps or rep in excluded_accs or rep not in sprot_seqs:
            continue
        rseq = sprot_seqs[rep]
        if rseq in excluded_seqs or not is_valid_synthetic_seq(rseq):
            continue
        sp_aug_clusters[rep] = list(mems)
        if len(mems) < 3:
            if rep in pre_clean_set:
                small_clean_cands.append(rep)
            else:
                small_other_cands.append(rep)

    rng_seed.shuffle(small_clean_cands)
    rng_seed.shuffle(small_other_cands)
    # Reserve 3,600 Foldcomp-backed <3-member Swiss-Prot reps strictly for AFDB monomers (`poet2_struct_w6_{a,b}`)
    reserved_mon_reps: Set[str] = set()
    for rep in small_clean_cands + small_other_cands:
        if rep in fc_spans and len(reserved_mon_reps) < 3600:
            reserved_mon_reps.add(rep)

    all_sp_enrich_pool = [r for r in small_clean_cands + small_other_cands if r not in reserved_mon_reps]
    sp_enrich_seeds_b1 = all_sp_enrich_pool[:6500]
    sp_enrich_seeds_b2 = all_sp_enrich_pool[6500:15500]

    p21_clean_seeds: List[str] = []
    seen_p21_seed: Set[str] = set()
    if POST2021_CLEAN_REPS_FASTA.is_file():
        for h, s in parse_fasta(POST2021_CLEAN_REPS_FASTA):
            tok0 = h.split()[0]
            acc = tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0
            if acc not in excluded_accs and acc not in sprot_seqs and acc not in seen_p21_seed and s not in excluded_seqs and is_valid_synthetic_seq(s):
                seen_p21_seed.add(acc)
                p21_clean_seeds.append(acc)
    rng_seed.shuffle(p21_clean_seeds)
    p21_seeds_b1 = p21_clean_seeds[:5500]

    p21_raw_extra_seeds: List[str] = []
    if POST2021_RAW_FASTA.is_file():
        for h, s in parse_fasta(POST2021_RAW_FASTA):
            h_low = h.lower()
            if "(fragment)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            tok0 = h.split()[0]
            acc = tok0.split("|")[1] if ("|" in tok0 and len(tok0.split("|")) >= 2) else tok0
            if acc not in excluded_accs and acc not in sprot_seqs and acc not in seen_p21_seed and s not in excluded_seqs and is_valid_synthetic_seq(s):
                seen_p21_seed.add(acc)
                p21_raw_extra_seeds.append(acc)
    rng_seed.shuffle(p21_raw_extra_seeds)
    p21_seeds_b2 = p21_raw_extra_seeds[:5000]

    if not skip_fetch:
        _fetch_targeted_uniref50_orthologs_fasta(
            sp_enrich_seeds_b1,
            cache_fasta=SPROT_UNIREF50_HOMOLOGS_FASTA,
            date_filter_clause="date_created:[* TO 2020-12-31]",
            label="sprot-pre2021-b1",
            min_clu_size=3,
            max_clu_size=50,
            max_clusters=3800,
        )
        _fetch_targeted_uniref50_orthologs_fasta(
            sp_enrich_seeds_b2,
            cache_fasta=SPROT_UNIREF50_HOMOLOGS_B2_FASTA,
            date_filter_clause="date_created:[* TO 2020-12-31]",
            label="sprot-pre2021-b2",
            min_clu_size=3,
            max_clu_size=50,
            max_clusters=4800,
        )
        _fetch_targeted_uniref50_orthologs_fasta(
            p21_seeds_b1,
            cache_fasta=POST2021_UNIREF50_HOMOLOGS_FASTA,
            date_filter_clause="date_created:[2021-01-01 TO *]",
            label="post2021-b1",
            min_clu_size=3,
            max_clu_size=50,
            max_clusters=3000,
        )
        _fetch_targeted_uniref50_orthologs_fasta(
            p21_seeds_b2,
            cache_fasta=POST2021_UNIREF50_HOMOLOGS_B2_FASTA,
            date_filter_clause="date_created:[2021-01-01 TO *]",
            label="post2021-b2",
            min_clu_size=3,
            max_clu_size=50,
            max_clusters=2400,
        )

    sp_orth_raw: Dict[str, str] = {}
    seen_sp_o: Set[str] = set(excluded_seqs) | set(sprot_seqs.values())
    sp_orth_files = [p for p in (SPROT_UNIREF50_HOMOLOGS_FASTA, SPROT_UNIREF50_HOMOLOGS_B2_FASTA) if p.is_file()]
    if not sp_orth_files and POST2021_RAW_FASTA.is_file():
        sp_orth_files = [POST2021_RAW_FASTA]
    for fp_sp in sp_orth_files:
        for hdr, seq in parse_fasta(fp_sp):
            h_low = hdr.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            acc = hdr.split()[0]
            if "|" in acc and len(acc.split("|")) >= 2:
                acc = acc.split("|")[1]
            if acc in excluded_accs or acc in sprot_seqs or acc in sp_orth_raw or seq in seen_sp_o:
                continue
            if not (MIN_LEN <= len(seq) <= MAX_LEN) or any(c not in CANONICAL_AA for c in seq):
                continue
            if not is_valid_synthetic_seq(seq):
                continue
            seen_sp_o.add(seq)
            sp_orth_raw[acc] = seq

    small_sp_reps = {
        rep: sprot_seqs[rep]
        for rep, mems in sp_aug_clusters.items()
        if len(mems) < 3 and rep not in reserved_mon_reps
    }
    recruited_accs: Set[str] = set()
    if small_sp_reps and sp_orth_raw:
        tmp_rec = Path(tempfile.mkdtemp(prefix="w6_sp_orth_enrich_"))
        try:
            q_fa = tmp_rec / "sp_small.fa"
            t_fa = tmp_rec / "orth.fa"
            res_tsv = tmp_rec / "hits.tsv"
            scr = tmp_rec / "scr"
            with open(q_fa, "w", encoding="utf-8") as qfh:
                for rep, seq in small_sp_reps.items():
                    qfh.write(f">{rep}\n{seq}\n")
            with open(t_fa, "w", encoding="utf-8") as tfh:
                for acc, seq in sp_orth_raw.items():
                    tfh.write(f">{acc}\n{seq}\n")
            subprocess.run(
                [
                    mmseqs_bin,
                    "easy-search",
                    str(q_fa),
                    str(t_fa),
                    str(res_tsv),
                    str(scr),
                    "-s",
                    "6.0",
                    "-e",
                    "1e-3",
                    "--min-seq-id",
                    "0.30",
                    "-c",
                    "0.80",
                    "--cov-mode",
                    "0",
                    "--max-seqs",
                    "200",
                    "--format-output",
                    "query,target,fident",
                    "--threads",
                    str(threads),
                    "-v",
                    "0",
                ],
                check=True,
            )
            best_sp_for_orth: Dict[str, Tuple[float, str]] = {}
            if res_tsv.exists():
                with open(res_tsv, "r", encoding="utf-8") as rfh:
                    for line in rfh:
                        parts = line.strip().split("\t")
                        if len(parts) < 3:
                            continue
                        rep, t_acc, fid_s = parts[:3]
                        if rep not in small_sp_reps or t_acc not in sp_orth_raw:
                            continue
                        fid = float(fid_s)
                        if fid > 1.0:
                            fid /= 100.0
                        if fid >= 0.30:
                            prev = best_sp_for_orth.get(t_acc)
                            if prev is None or fid > prev[0]:
                                best_sp_for_orth[t_acc] = (fid, rep)
            by_sp: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
            for t_acc, (fid, rep) in best_sp_for_orth.items():
                by_sp[rep].append((fid, t_acc))
            n_promoted = 0
            for rep, hits in by_sp.items():
                hits.sort(reverse=True)
                base_mems = sp_aug_clusters[rep]
                if len(base_mems) + len(hits) < 3:
                    continue
                for _, t_acc in hits[:16]:
                    base_mems.append(t_acc)
                    sp_aug_seqs[t_acc] = sp_orth_raw[t_acc]
                    recruited_accs.add(t_acc)
                n_promoted += 1
            print(
                f"[sp-enrich] Promoted {n_promoted:,} <3-member Swiss-Prot families to >=3 homologs "
                f"(recruited {len(recruited_accs):,} >=30%-ID non-viral UniProtKB orthologs)."
            )
        finally:
            shutil.rmtree(tmp_rec, ignore_errors=True)

    p21_fastas = [
        p for p in (POST2021_UNIREF50_HOMOLOGS_FASTA, POST2021_UNIREF50_HOMOLOGS_B2_FASTA, POST2021_RAW_FASTA)
        if p.is_file()
    ]
    p21_clusters, p21_seqs = _build_uniprot_fasta_clusters(
        p21_fastas,
        source_label="post2021",
        excluded_accs=excluded_accs,
        excluded_seqs=excluded_seqs | set(sp_aug_seqs.values()),
        skip_accs=set(sp_aug_seqs.keys()) | recruited_accs,
        mmseqs_bin=mmseqs_bin,
        threads=threads,
    )
    return sp_aug_clusters, sp_aug_seqs, reserved_mon_reps, p21_clusters, p21_seqs


def ensure_darkmatter_wave6_supplements(skip_fetch: bool = False) -> None:
    """Fetch & cache balanced 50-249 aa post-2022 uncharacterized non-Pfam/InterPro TrEMBL
    supplement in `round2/.natural_build/` so Wave-6 has 100% post-2022 DarkMatter clusters.
    """
    if skip_fetch:
        return
    supplements = [
        (
            "50-249 aa post-2022 TrEMBL Uncharacterized (no Pfam/InterPro)",
            DARK_TREMBL_50_249_FASTA,
            (
                "(protein_name:Uncharacterized) AND (reviewed:false) AND (date_created:[2022-01-01 TO *]) "
                "AND (length:[50 TO 249]) AND (fragment:false) NOT (taxonomy_id:10239) "
                "NOT (database:pfam) NOT (database:interpro)"
            ),
            100000,
        ),
    ]
    for desc, cache_fa, query, max_rec in supplements:
        print(f"[darkmatter-fetch] Loading/fetching {desc} (max={max_rec:,})...")
        fetched = fetch_uniprot_paginated(
            query,
            cache_fa,
            max_records=max_rec,
            require_m_start=False,
        )
        print(f"[darkmatter-fetch] Ready: {len(fetched):,} sequences in {cache_fa.name}")


def build_darkmatter_clusters(
    excluded_accs: Set[str],
    excluded_seqs: Set[str],
    skip_accs: Set[str],
    mmseqs_bin: str,
    threads: int,
    skip_fetch: bool = False,
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Cluster unused non-viral metagenomic/uncharacterized DarkMatter proteins at `<30%` identity (`-c 0.80`)."""
    ensure_darkmatter_wave6_supplements(skip_fetch=skip_fetch)
    return _build_uniprot_fasta_clusters(
        DARK_RAW_FASTAS,
        source_label="darkmatter",
        excluded_accs=excluded_accs,
        excluded_seqs=excluded_seqs,
        skip_accs=skip_accs,
        mmseqs_bin=mmseqs_bin,
        threads=threads,
    )


def deduplicate_groups_pairwise_lt25(
    hom_clusters: Dict[str, Tuple[str, List[str]]],
    mon_candidates: Dict[str, str],
    mmseqs_bin: str,
    threads: int,
    min_mon_keep: int = 2200,
    evalue: str = "1.5e-2",
) -> Tuple[Dict[str, Tuple[str, List[str]]], Dict[str, str]]:
    """Enforce `<25%-ID` (`-s 7.5`) between ALL surviving homolog clusters & AFDB monomers.

    `hom_clusters[cid] = (source_name, homolog_list)` where `source_name` is in
    `{"SwissProt", "Post2021", "DarkMatter"}`.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="w6_self_lt25_"))
    try:
        all_fa = tmp_root / "all_groups.fa"
        res_tsv = tmp_root / "self_hits.tsv"
        scr = tmp_root / "scr"

        qid_to_grp: Dict[str, str] = {}
        idx = 0
        with open(all_fa, "w", encoding="utf-8") as fh:
            for acc, seq in mon_candidates.items():
                idx += 1
                qid = f"q{idx}"
                qid_to_grp[qid] = f"mon:{acc}"
                fh.write(f">{qid}\n{seq}\n")
            for cid, (_, homs) in hom_clusters.items():
                for seq in homs:
                    idx += 1
                    qid = f"q{idx}"
                    qid_to_grp[qid] = f"hom:{cid}"
                    fh.write(f">{qid}\n{seq}\n")

        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(all_fa),
                str(all_fa),
                str(res_tsv),
                str(scr),
                "-s",
                "7.5",
                "-e",
                str(evalue),
                "--min-seq-id",
                str(MAX_FIDENT),
                "--max-seqs",
                "1000",
                "--format-output",
                "query,target,fident",
                "--threads",
                str(threads),
                "-v",
                "0",
            ],
            check=True,
        )

        adj: Dict[str, Set[str]] = defaultdict(set)
        if res_tsv.exists():
            with open(res_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    q, t, fid_s = parts[:3]
                    gq = qid_to_grp.get(q)
                    gt = qid_to_grp.get(t)
                    if gq is None or gt is None or gq == gt:
                        continue
                    fid = float(fid_s)
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= MAX_FIDENT:
                        adj[gq].add(gt)
                        adj[gt].add(gq)

        # Greedy independent set: reserve up to `min_mon_keep` AFDB monomers first so `poet2_struct`
        # (needing 1,100 high-pLDDT AFDB monomers) has ample Swiss-Prot Foldcomp headroom, then
        # prioritize larger (>=5) homolog clusters interleaved across sources, then remaining monomers.
        rng = random.Random(2026601)
        mon_keys = [f"mon:{a}" for a in mon_candidates]
        rng.shuffle(mon_keys)
        # When we have >=5,500 monomer candidates (needing only 1,100 QC-passing monomers), let homolog
        # clusters go first so SwissProt/Post2021 homolog clusters are not cannibalized by excess monomers!
        eff_mon_res = 0 if len(mon_keys) >= 5500 else min_mon_keep
        mon_reserved = mon_keys[:eff_mon_res]
        mon_rest = mon_keys[eff_mon_res:]

        src_rank = {"SwissProt": 2, "Post2021": 1, "DarkMatter": 0}
        hom_keys = [f"hom:{cid}" for cid in hom_clusters]
        rng.shuffle(hom_keys)
        hom_keys.sort(
            key=lambda g: (
                src_rank.get(hom_clusters[g[4:]][0], 0),
                min(6, len(hom_clusters[g[4:]][1])),
            ),
            reverse=True,
        )

        ordered_groups = mon_reserved + hom_keys + mon_rest
        blocked: Set[str] = set()
        kept_hom: Dict[str, Tuple[str, List[str]]] = {}
        kept_mon: Dict[str, str] = {}

        for grp in ordered_groups:
            if grp in blocked:
                continue
            if grp.startswith("mon:"):
                acc = grp[4:]
                kept_mon[acc] = mon_candidates[acc]
            else:
                cid = grp[4:]
                kept_hom[cid] = hom_clusters[cid]
            for nb in adj.get(grp, ()):
                blocked.add(nb)

        by_src_kept = defaultdict(int)
        for src_name, _ in kept_hom.values():
            by_src_kept[src_name] += 1
        print(
            f"[cross-group <25%-ID] Surviving pairwise-<25%-disjoint groups: "
            f"homolog_clusters={len(kept_hom):,}/{len(hom_clusters):,} ({dict(by_src_kept)}) | "
            f"afdb_monomers={len(kept_mon):,}/{len(mon_candidates):,}"
        )
        return kept_hom, kept_mon
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def allocate_variable_q_matched_clusters(
    clean_clusters: Dict[str, Tuple[str, List[str]]],
    pmf: Dict[int, float],
    specs: Sequence[Tuple[str, int, int, Path]],
    source_shares: Dict[str, float] = HOMOLOG_SOURCE_SHARES,
) -> Dict[str, List[Dict[str, object]]]:
    """Allocate strictly disjoint, source-stratified Q(L)-matched homolog cluster pools via weighted round-robin."""
    src_order = list(source_shares.keys())
    by_src_len: Dict[str, Dict[int, List[Tuple[str, str, List[str]]]]] = {
        s: defaultdict(list) for s in src_order
    }
    for rep, (src_name, diverse) in clean_clusters.items():
        if src_name not in by_src_len:
            by_src_len[src_name] = defaultdict(list)
            src_order.append(src_name)
        med_l = sorted(len(x) for x in diverse)[len(diverse) // 2]
        by_src_len[src_name][med_l].append((rep, src_name, diverse))

    rng_global = random.Random(2026650)
    for src_name in src_order:
        for bucket in by_src_len[src_name].values():
            rng_global.shuffle(bucket)
            # Ascending sort so `.pop()` draws larger (>=5) homolog sets first!
            bucket.sort(key=lambda item: len(item[2]))

    # Compute effective per-source shares capped by available supply so every pool gets the same balanced mix
    total_wanted = sum(n_q for _, _, n_q, _ in specs)
    avail_by_src = {s: sum(len(b) for b in by_src_len[s].values()) for s in src_order}
    raw_quotas: Dict[str, int] = {}
    rem_q = total_wanted
    for i_s, s in enumerate(src_order):
        if i_s == len(src_order) - 1:
            q_s = min(avail_by_src[s], rem_q)
        else:
            q_s = min(avail_by_src[s], int(round(total_wanted * source_shares.get(s, 0.0))))
        raw_quotas[s] = q_s
        rem_q -= q_s
    # Backfill any shortfall from sources with remaining headroom
    if rem_q > 0:
        for s in src_order:
            spare = avail_by_src[s] - raw_quotas[s]
            if spare > 0 and rem_q > 0:
                add = min(spare, rem_q)
                raw_quotas[s] += add
                rem_q -= add
    eff_shares = {s: raw_quotas[s] / max(1, total_wanted) for s in src_order}
    print(f"[alloc-strat] Effective homolog source shares across {total_wanted:,} slots: "
          + ", ".join(f"{s}={raw_quotas[s]:,} ({eff_shares[s]*100:.1f}%)" for s in src_order))

    target_lengths: Dict[str, List[int]] = {}
    target_sources: Dict[str, List[str]] = {}
    rngs: Dict[str, random.Random] = {}
    allocated: Dict[str, List[Dict[str, object]]] = {}
    schedule: List[Tuple[float, int, str, int]] = []
    for p_idx, (name, seed, n_q, _) in enumerate(specs):
        target_lengths[name] = sample_target_lengths(pmf, n_q, seed=seed)
        rng_p = random.Random(seed + 77)
        rngs[name] = rng_p
        # Assign exact per-pool stratified source slots and shuffle across lengths
        pool_srcs: List[str] = []
        rem_p = n_q
        for i_s, s in enumerate(src_order):
            cnt_s = rem_p if i_s == len(src_order) - 1 else min(rem_p, int(round(n_q * eff_shares[s])))
            pool_srcs.extend([s] * cnt_s)
            rem_p -= cnt_s
        rng_p.shuffle(pool_srcs)
        target_sources[name] = pool_srcs
        allocated[name] = []
        for slot_i in range(n_q):
            schedule.append(((slot_i + 0.5) / float(n_q), p_idx, name, slot_i))
    schedule.sort()

    used_reps: Set[str] = set()
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1

    def _pop_from_source(src_name: str, t_len: int, rng: random.Random, delta_cap: int) -> Optional[Tuple[str, str, List[str]]]:
        s_map = by_src_len[src_name]
        for delta in range(0, delta_cap + 1):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(cand_lens)
            for cl in cand_lens:
                bucket = s_map.get(cl, [])
                while bucket:
                    rep, s_lbl, homs = bucket[-1]
                    if rep in used_reps:
                        bucket.pop()
                        continue
                    return bucket.pop()
        return None

    for _, _, name, i in schedule:
        t_len = target_lengths[name][i]
        want_src = target_sources[name][i]
        rng = rngs[name]
        # Prefer the assigned source within tight <=25 aa length tolerance, then fallback to other sources
        # within <=25 aa before widening delta so Q(L) stays tight across every pool!
        picked = _pop_from_source(want_src, t_len, rng, delta_cap=25)
        if picked is None:
            other_srcs = [s for s in src_order if s != want_src]
            rng.shuffle(other_srcs)
            for alt_s in other_srcs:
                picked = _pop_from_source(alt_s, t_len, rng, delta_cap=25)
                if picked is not None:
                    break
        if picked is None:
            for try_s in [want_src] + [s for s in src_order if s != want_src]:
                picked = _pop_from_source(try_s, t_len, rng, delta_cap=max_delta)
                if picked is not None:
                    break
        if picked is None:
            raise RuntimeError(f"[{name}] Exhausted clean homolog clusters at slot {i}.")
        rep, s_lbl, homs = picked
        used_reps.add(rep)
        allocated[name].append(
            {
                "cluster_id": rep,
                "source": s_lbl,
                "target_len": t_len,
                "homologs": homs,
            }
        )
    return allocated


def allocate_disjoint_afdb_monomer_pools_readonly_cache(
    clean_monomers: Dict[str, str],
    fc_spans: Dict[str, Tuple[int, int]],
    pmf: Dict[int, float],
    specs: Sequence[Tuple[str, int, int, Path]],
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
    fetch_workers: int = 32,
) -> Dict[str, List[Dict[str, object]]]:
    """Allocate strictly disjoint Q(L)-matched AFDB monomer pools without modifying `round2/.natural_build/`."""
    by_len: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for acc, seq in clean_monomers.items():
        if MIN_LEN <= len(seq) <= MAX_LEN and acc in fc_spans:
            by_len[len(seq)].append((acc, seq))

    rng_global = random.Random(2026660)
    for bucket in by_len.values():
        rng_global.shuffle(bucket)

    qc_cache: Dict[str, Dict[str, object]] = {}
    for cache_p in (W55_AFDB_QC_CACHE_PATH, TMP_AFDB_QC_CACHE):
        if cache_p.is_file():
            try:
                qc_cache.update(json.loads(cache_p.read_text(encoding="utf-8")))
            except Exception:
                pass

    target_lengths: Dict[str, List[int]] = {}
    rngs: Dict[str, random.Random] = {}
    allocated: Dict[str, List[Dict[str, object]]] = {}
    pending_schedule: List[Tuple[float, int, str, int]] = []
    for p_idx, (name, seed, n_q, _) in enumerate(specs):
        target_lengths[name] = sample_target_lengths(pmf, n_q, seed=seed)
        rngs[name] = random.Random(seed + 91)
        allocated[name] = []
        for slot_i in range(n_q):
            pending_schedule.append(((slot_i + 0.5) / float(n_q), p_idx, name, slot_i))
    pending_schedule.sort()

    used_accs: Set[str] = set()
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1
    total_wanted = len(pending_schedule)
    wave = 0

    while pending_schedule:
        wave += 1
        wave_picks: List[Tuple[Tuple[float, int, str, int], str, str]] = []
        for sched_item in pending_schedule:
            _, _, name, i = sched_item
            t_len = target_lengths[name][i]
            rng = rngs[name]
            picked: Optional[Tuple[str, str]] = None
            for delta in range(0, max_delta):
                cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(cand_lens)
                for cl in cand_lens:
                    bucket = by_len.get(cl, [])
                    while bucket:
                        acc, seq = bucket[-1]
                        if acc in used_accs:
                            bucket.pop()
                            continue
                        cached = qc_cache.get(acc)
                        if cached is not None and not bool(cached.get("valid")):
                            used_accs.add(acc)
                            bucket.pop()
                            continue
                        picked = bucket.pop()
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is None:
                raise RuntimeError(f"[{name}] Exhausted clean AFDB monomers at slot {i} (wave {wave}).")
            acc, seq = picked
            used_accs.add(acc)
            wave_picks.append((sched_item, acc, seq))

        to_fetch = [(acc, seq) for _, acc, seq in wave_picks if acc not in qc_cache]
        if to_fetch:
            with concurrent.futures.ThreadPoolExecutor(max_workers=fetch_workers) as ex:
                fetched = list(
                    ex.map(
                        lambda item: (
                            item[0],
                            _fetch_and_validate_foldcomp_monomer(
                                item[0],
                                item[1],
                                fc_spans.get(item[0]),
                                min_mean_plddt=min_mean_plddt,
                                max_term_disorder=max_term_disorder,
                            ),
                        ),
                        to_fetch,
                    )
                )
            for acc_f, res_f in fetched:
                if res_f is not None:
                    qc_cache[acc_f] = res_f
            try:
                TMP_AFDB_QC_CACHE.write_text(json.dumps(qc_cache), encoding="utf-8")
            except Exception:
                pass

        still_pending: List[Tuple[float, int, str, int]] = []
        for sched_item, acc, seq in wave_picks:
            _, _, name, _ = sched_item
            res = qc_cache.get(acc) or {"valid": False}
            mp_val = float(res.get("mean_plddt", 0.0))
            td_val = float(res.get("term_dis", 1.0))
            if bool(res.get("valid")) and mp_val >= min_mean_plddt and td_val <= max_term_disorder:
                allocated[name].append(
                    {
                        "acc": acc,
                        "length": len(seq),
                        "mean_plddt": round(mp_val, 2),
                        "native_seq": seq,
                    }
                )
            else:
                still_pending.append(sched_item)

        n_done = sum(len(v) for v in allocated.values())
        print(
            f"[afdb-qc] Wave {wave}: verified {n_done:,}/{total_wanted:,} AFDB monomers "
            f"(mean_plddt>={min_mean_plddt:.0f}, term_dis<={max_term_disorder:.2f}; retrying {len(still_pending):,})"
        )
        pending_schedule = still_pending

    return allocated


def write_wave6_zymctrl_excludes() -> Tuple[int, int]:
    """Collect all ECs used in Waves 1-5.5 and write `exclude_zymctrl_ecs_w6.txt`."""
    ec_set: Set[str] = set()
    for prev_excl in (
        WAVE5_DIR / "exclude_zymctrl_ecs.txt",
        WAVE55_DIR / "exclude_zymctrl_ecs_w55.txt",
    ):
        if prev_excl.is_file():
            ec_set.update(l.strip() for l in prev_excl.read_text(encoding="utf-8").splitlines() if l.strip())

    for fdir in WAVE_ALL_FASTA_DIRS:
        if not fdir.is_dir():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            if "zymctrl" in fp.name.lower():
                ec_set.update(extract_regex_tokens(fp, ["EC"])["EC"])

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    total_ecs = len(manifest.get("zymctrl_ecs", []))
    ecs_sorted = sorted(ec_set)
    out_path = WAVE6_DIR / "exclude_zymctrl_ecs_w6.txt"
    out_path.write_text("\n".join(ecs_sorted) + "\n", encoding="utf-8")
    return len(ecs_sorted), total_ecs - len(ecs_sorted)


def verify_written_wave6_jsons(
    ref_sets: Dict[str, List[str]],
    excluded_accs: Set[str],
    excluded_reps: Set[str],
    mem_to_rep: Dict[str, str],
    mmseqs_bin: str,
    threads: int,
) -> Dict[str, int]:
    """Independently re-read all 7 Wave-6 JSON files on disk and assert 0 leakage at `fident >= 0.25`."""
    disk_queries: Dict[str, str] = {}
    seen_ids: Set[str] = set()
    seen_seqs: Set[str] = set()
    seq_to_pool: Dict[str, str] = {}

    for name, _, n_q, jp in HOMOLOG_SPECS:
        data = json.loads(jp.read_text(encoding="utf-8"))
        assert len(data) == n_q, f"{jp.name}: expected {n_q} clusters, got {len(data)}"
        for e in data:
            cid = str(e["cluster_id"])
            assert cid not in seen_ids, f"Duplicate cluster_id {cid} across Wave-6 pools"
            assert cid not in excluded_accs, f"Excluded accession {cid} leaked into {jp.name}"
            assert mem_to_rep.get(cid, cid) not in excluded_reps, f"Excluded sprot30 rep for {cid} in {jp.name}"
            seen_ids.add(cid)
            homs = e["homologs"]
            assert len(homs) >= 3, f"{jp.name} cluster {cid} has <3 homologs ({len(homs)})"
            for i_h, hs in enumerate(homs):
                assert is_valid_synthetic_seq(hs), f"Invalid homolog seq in {jp.name} ({cid})"
                assert hs not in seen_seqs, f"Duplicate homolog seq across Wave-6 pools in {jp.name}"
                seen_seqs.add(hs)
                qk = f"{name}:{cid}:{i_h}"
                disk_queries[qk] = hs
                seq_to_pool[qk] = name

    for name, _, n_q, jp in AFDB_SPECS:
        data = json.loads(jp.read_text(encoding="utf-8"))
        assert len(data) == n_q, f"{jp.name}: expected {n_q} monomers, got {len(data)}"
        for e in data:
            acc = str(e["acc"])
            nseq = str(e["native_seq"])
            assert acc not in seen_ids, f"Duplicate acc {acc} across Wave-6 pools"
            assert acc not in excluded_accs, f"Excluded acc {acc} leaked into {jp.name}"
            assert mem_to_rep.get(acc, acc) not in excluded_reps, f"Excluded sprot30 rep for {acc} in {jp.name}"
            assert float(e["mean_plddt"]) >= 70.0
            assert is_valid_synthetic_seq(nseq), f"Invalid monomer seq in {jp.name} ({acc})"
            assert nseq not in seen_seqs, f"Duplicate monomer seq across Wave-6 pools in {jp.name}"
            seen_ids.add(acc)
            seen_seqs.add(nseq)
            qk = f"{name}:{acc}"
            disk_queries[qk] = nseq
            seq_to_pool[qk] = name

    hit_counts: Dict[str, int] = {}
    for label, refs in ref_sets.items():
        if not refs:
            hit_counts[label] = 0
            continue
        flagged = mmseqs_flag_sequences_ge_fident(
            disk_queries,
            refs,
            mmseqs_bin=mmseqs_bin,
            label=f"verify_{label}",
            max_fident=MAX_FIDENT,
            sensitivity="7.5",
            threads=threads,
            bidirectional=(label in ("natural_strata_12k", "sprot_viral_holdout", "eval_synthetics_holdout")),
        )
        hit_counts[label] = len(flagged)
        if flagged:
            sample_bad = sorted(flagged)[:5]
            raise AssertionError(
                f"[FATAL LEAK] {len(flagged)} Wave-6 template sequences hit {label} at fident>={MAX_FIDENT}: {sample_bad}"
            )

    # Also verify 0 cross-pool hits >= 0.25 across the 7 distinct Wave-6 JSON files!
    tmp_root = Path(tempfile.mkdtemp(prefix="w6_verify_cross_"))
    try:
        q_fa = tmp_root / "w6.fa"
        res_tsv = tmp_root / "hits.tsv"
        scr = tmp_root / "scr"
        qid_to_qk: Dict[str, str] = {}
        with open(q_fa, "w", encoding="utf-8") as fh:
            for i, (qk, s) in enumerate(disk_queries.items(), 1):
                qid = f"vq{i}"
                qid_to_qk[qid] = qk
                fh.write(f">{qid}\n{s}\n")
        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(q_fa),
                str(q_fa),
                str(res_tsv),
                str(scr),
                "-s",
                "7.5",
                "-e",
                "1e-2",
                "--min-seq-id",
                str(MAX_FIDENT),
                "--max-seqs",
                "1000",
                "--format-output",
                "query,target,fident",
                "--threads",
                str(threads),
                "-v",
                "0",
            ],
            check=True,
        )
        cross_pool_hits = 0
        if res_tsv.exists():
            with open(res_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    q, t, fid_s = parts[:3]
                    qk_q = qid_to_qk[q]
                    qk_t = qid_to_qk[t]
                    if seq_to_pool[qk_q] == seq_to_pool[qk_t]:
                        continue
                    fid = float(fid_s)
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= MAX_FIDENT:
                        cross_pool_hits += 1
        hit_counts["cross_wave6_pools"] = cross_pool_hits
        assert cross_pool_hits == 0, f"[FATAL] {cross_pool_hits} cross-pool hits >=0.25 between Wave-6 JSONs!"
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return hit_counts


def repair_existing_wave6_jsons(
    ref_sets: Dict[str, List[str]],
    excluded_accs: Set[str],
    excluded_reps: Set[str],
    excluded_seqs: Set[str],
    sprot_seqs: Dict[str, str],
    clusters: Dict[str, List[str]],
    mem_to_rep: Dict[str, str],
    fc_spans: Dict[str, Tuple[int, int]],
    mmseqs_bin: str,
    threads: int,
) -> None:
    """Audit existing Wave-6 JSONs on disk and swap any flagged homolog clusters or AFDB monomers
    (including any cross-pool >=25%-ID hits) with clean length-matched replacements.
    """
    hom_data: Dict[str, List[Dict[str, object]]] = {}
    mon_data: Dict[str, List[Dict[str, object]]] = {}
    disk_queries: Dict[str, str] = {}
    seq_to_pool: Dict[str, str] = {}
    used_ids: Set[str] = set()
    used_reps: Set[str] = set()
    used_seqs: Set[str] = set()

    for name, _, n_q, jp in HOMOLOG_SPECS:
        entries = json.loads(jp.read_text(encoding="utf-8"))
        assert len(entries) == n_q, f"{jp.name}: expected {n_q} clusters, got {len(entries)}"
        hom_data[name] = entries
        for e in entries:
            cid = str(e["cluster_id"])
            used_ids.add(cid)
            used_reps.add(mem_to_rep.get(cid, cid))
            for i_h, hs in enumerate(e["homologs"]):
                used_seqs.add(hs)
                qk = f"{name}:{cid}:{i_h}"
                disk_queries[qk] = hs
                seq_to_pool[qk] = name

    for name, _, n_q, jp in AFDB_SPECS:
        entries = json.loads(jp.read_text(encoding="utf-8"))
        assert len(entries) == n_q, f"{jp.name}: expected {n_q} monomers, got {len(entries)}"
        mon_data[name] = entries
        for e in entries:
            acc = str(e["acc"])
            nseq = str(e["native_seq"])
            used_ids.add(acc)
            used_reps.add(mem_to_rep.get(acc, acc))
            used_seqs.add(nseq)
            qk = f"{name}:{acc}"
            disk_queries[qk] = nseq
            seq_to_pool[qk] = name

    flagged_clusters: Set[Tuple[str, str]] = set()
    flagged_monomers: Set[Tuple[str, str]] = set()
    for label, refs in ref_sets.items():
        if not refs:
            continue
        flagged = mmseqs_flag_sequences_ge_fident(
            disk_queries,
            refs,
            mmseqs_bin=mmseqs_bin,
            label=f"repair_audit_{label}",
            max_fident=MAX_FIDENT,
            sensitivity="7.5",
            threads=threads,
            bidirectional=(label in ("natural_strata_12k", "sprot_viral_holdout")),
            evalue="1e-2",
        )
        for qk in flagged:
            parts = qk.split(":")
            if parts[0] in hom_data:
                flagged_clusters.add((parts[0], parts[1]))
            else:
                flagged_monomers.add((parts[0], parts[1]))

    # Also check cross-pool >=25%-ID hits right now so we fix everything in one pass
    tmp_cross = Path(tempfile.mkdtemp(prefix="w6_repair_cross_"))
    try:
        q_fa = tmp_cross / "w6.fa"
        res_tsv = tmp_cross / "hits.tsv"
        scr = tmp_cross / "scr"
        qid_to_qk: Dict[str, str] = {}
        with open(q_fa, "w", encoding="utf-8") as fh:
            for i, (qk, s) in enumerate(disk_queries.items(), 1):
                qid = f"vq{i}"
                qid_to_qk[qid] = qk
                fh.write(f">{qid}\n{s}\n")
        subprocess.run(
            [
                mmseqs_bin,
                "easy-search",
                str(q_fa),
                str(q_fa),
                str(res_tsv),
                str(scr),
                "-s",
                "7.5",
                "-e",
                "1e-2",
                "--min-seq-id",
                str(MAX_FIDENT),
                "--max-seqs",
                "5000",
                "--format-output",
                "query,target,fident",
                "--threads",
                str(threads),
                "-v",
                "0",
            ],
            check=True,
        )
        n_cross_pairs = 0
        if res_tsv.exists():
            with open(res_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    q, t, fid_s = parts[:3]
                    qk_q, qk_t = qid_to_qk[q], qid_to_qk[t]
                    if seq_to_pool[qk_q] == seq_to_pool[qk_t]:
                        continue
                    fid = float(fid_s)
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= MAX_FIDENT:
                        n_cross_pairs += 1
                        pq, iq = qk_q.split(":")[0], qk_q.split(":")[1]
                        pt, it = qk_t.split(":")[0], qk_t.split(":")[1]
                        gq, gt = (pq, iq), (pt, it)
                        if gq in flagged_clusters or gq in flagged_monomers or gt in flagged_clusters or gt in flagged_monomers:
                            continue
                        drop_g = max(gq, gt)
                        if drop_g[0] in hom_data:
                            flagged_clusters.add(drop_g)
                        else:
                            flagged_monomers.add(drop_g)
        print(f"[repair] Cross-pool audit: {n_cross_pairs} raw hit pairs -> total flagged clusters={len(flagged_clusters)}, monomers={len(flagged_monomers)}")
    finally:
        shutil.rmtree(tmp_cross, ignore_errors=True)

    if not flagged_clusters and not flagged_monomers:
        print("[repair] 0 flagged clusters or monomers in existing Wave-6 JSONs; proceeding to final verification.")
        return

    print(
        f"[repair] Replacing {len(flagged_clusters)} homolog cluster(s): {sorted(flagged_clusters)} "
        f"and {len(flagged_monomers)} AFDB monomer(s): {sorted(flagged_monomers)}"
    )

    slots_hom: List[Tuple[str, int, str, int]] = []
    for name, cid in sorted(flagged_clusters):
        for idx, e in enumerate(hom_data[name]):
            if str(e["cluster_id"]) == cid:
                slots_hom.append((name, idx, cid, int(e["target_len"])))
                break

    slots_mon: List[Tuple[str, int, str, int]] = []
    for name, acc in sorted(flagged_monomers):
        for idx, e in enumerate(mon_data[name]):
            if str(e["acc"]) == acc:
                slots_mon.append((name, idx, acc, int(e["length"])))
                break

    # Build kept sequence reference (everything NOT being replaced) so replacements are <25%-ID to all Wave-6 pools too
    kept_w6_seqs: List[str] = []
    for name, entries in hom_data.items():
        for e in entries:
            if (name, str(e["cluster_id"])) in flagged_clusters:
                continue
            kept_w6_seqs.extend(e["homologs"])
    for name, entries in mon_data.items():
        for e in entries:
            if (name, str(e["acc"])) in flagged_monomers:
                continue
            kept_w6_seqs.append(str(e["native_seq"]))

    cand_queries: Dict[str, str] = {}
    cand_hom_clusters: Dict[str, List[str]] = {}
    cand_mon_seqs: Dict[str, str] = {}

    if slots_hom:
        supp_fastas = [p for p in DARK_RAW_FASTAS if p.is_file()]
        dm_clu, dm_seqs = _build_uniprot_fasta_clusters(
            supp_fastas,
            source_label="repair_dm",
            excluded_accs=excluded_accs | used_ids,
            excluded_seqs=excluded_seqs | used_seqs,
            skip_accs=set(sprot_seqs.keys()),
            mmseqs_bin=mmseqs_bin,
            threads=threads,
        )
        need_hom_lens = [t_len for _, _, _, t_len in slots_hom]
        rng_h = random.Random(2026698)
        dm_reps = list(dm_clu.keys())
        rng_h.shuffle(dm_reps)
        for rep in dm_reps:
            mems = dm_clu[rep]
            if len(mems) < 3 or rep in used_ids or rep in excluded_accs:
                continue
            div = [
                s for s in select_diverse_homologs(mems, dm_seqs, max_homologs=10)
                if s not in excluded_seqs and s not in used_seqs and is_valid_synthetic_seq(s)
            ]
            if len(div) < 3:
                continue
            med_l = sorted(len(x) for x in div)[len(div) // 2]
            if any(abs(med_l - nl) <= 25 for nl in need_hom_lens):
                cand_hom_clusters[rep] = div
                for i_m, sm in enumerate(div):
                    cand_queries[f"rhom:{rep}:{i_m}"] = sm
            if len(cand_hom_clusters) >= max(800, 100 * len(slots_hom)):
                break

    if slots_mon:
        need_mon_lens = [t_len for _, _, _, t_len in slots_mon]
        rng_m = random.Random(2026699)
        sp_reps = list(clusters.keys())
        rng_m.shuffle(sp_reps)
        for rep in sp_reps:
            if rep in excluded_reps or rep in excluded_accs or rep in used_ids or rep in used_reps:
                continue
            if rep not in fc_spans or rep not in sprot_seqs:
                continue
            rseq = sprot_seqs[rep]
            if rseq in excluded_seqs or rseq in used_seqs or not is_valid_synthetic_seq(rseq):
                continue
            if any(abs(len(rseq) - nl) <= 25 for nl in need_mon_lens):
                cand_mon_seqs[rep] = rseq
                cand_queries[f"rmon:{rep}"] = rseq
            if len(cand_mon_seqs) >= max(600, 150 * len(slots_mon)):
                break

    print(
        f"[repair] Screening {len(cand_hom_clusters)} replacement homolog clusters + "
        f"{len(cand_mon_seqs)} replacement AFDB monomers ({len(cand_queries)} seqs)..."
    )
    bad_groups: Set[Tuple[str, str]] = set()
    check_refs = dict(ref_sets)
    check_refs["existing_wave6_kept"] = kept_w6_seqs
    surv = dict(cand_queries)
    for label, refs in check_refs.items():
        if not refs or not surv:
            continue
        is_bidir = label in ("natural_strata_12k", "sprot_viral_holdout", "existing_wave6_kept")
        bad_q = mmseqs_flag_sequences_ge_fident(
            surv,
            refs,
            mmseqs_bin=mmseqs_bin,
            label=f"repair_cand_{label}",
            max_fident=MAX_FIDENT,
            sensitivity="7.5",
            threads=threads,
            bidirectional=is_bidir,
            evalue="1e-2",
        )
        for bk in bad_q:
            p = bk.split(":")
            bad_groups.add((p[0], p[1]))
        surv = {k: v for k, v in surv.items() if (k.split(":")[0], k.split(":")[1]) not in bad_groups}

    clean_hom_reps = {
        rep: ("DarkMatter", homs)
        for rep, homs in cand_hom_clusters.items()
        if ("rhom", rep) not in bad_groups
    }
    clean_mon_reps = {
        acc: seq
        for acc, seq in cand_mon_seqs.items()
        if ("rmon", acc) not in bad_groups
    }
    # Pairwise deduplicate replacement candidates against each other at <25%-ID (-e 5e-2)
    if len(clean_hom_reps) + len(clean_mon_reps) > 1:
        clean_hom_reps, clean_mon_reps = deduplicate_groups_pairwise_lt25(
            clean_hom_reps,
            clean_mon_reps,
            mmseqs_bin=mmseqs_bin,
            threads=threads,
            min_mon_keep=max(30, 10 * len(slots_mon)),
            evalue="5e-2",
        )

    print(f"[repair] Clean pairwise-disjoint replacements: homolog_clusters={len(clean_hom_reps)}, monomers={len(clean_mon_reps)}")
    if len(clean_hom_reps) < len(slots_hom):
        raise RuntimeError(f"Need {len(slots_hom)} clean homolog replacements, only {len(clean_hom_reps)} survived.")
    if len(clean_mon_reps) < len(slots_mon):
        raise RuntimeError(f"Need {len(slots_mon)} clean monomer replacements, only {len(clean_mon_reps)} survived.")

    hom_spec_by_name = {name: jp for name, _, _, jp in HOMOLOG_SPECS}
    mon_spec_by_name = {name: jp for name, _, _, jp in AFDB_SPECS}
    used_repl: Set[str] = set()
    modified_hom_pools: Set[str] = set()
    modified_mon_pools: Set[str] = set()

    for name, idx, old_cid, t_len in slots_hom:
        best_rep = min(
            (r for r in clean_hom_reps if r not in used_repl),
            key=lambda r: (abs(sorted(len(x) for x in clean_hom_reps[r][1])[len(clean_hom_reps[r][1]) // 2] - t_len), -len(clean_hom_reps[r][1])),
        )
        used_repl.add(best_rep)
        new_homs = clean_hom_reps[best_rep][1]
        med_new = sorted(len(x) for x in new_homs)[len(new_homs) // 2]
        hom_data[name][idx] = {
            "cluster_id": best_rep,
            "source": "DarkMatter",
            "target_len": t_len,
            "homologs": new_homs,
        }
        modified_hom_pools.add(name)
        print(f"[repair] Swapped {name}[{idx}] {old_cid} -> {best_rep} (target_len={t_len}, med_hom={med_new}, n_hom={len(new_homs)})")

    if slots_mon:
        qc_cache: Dict[str, Dict[str, object]] = {}
        for cache_p in (W55_AFDB_QC_CACHE_PATH, TMP_AFDB_QC_CACHE):
            if cache_p.is_file():
                try:
                    qc_cache.update(json.loads(cache_p.read_text(encoding="utf-8")))
                except Exception:
                    pass
        for name, idx, old_acc, t_len in slots_mon:
            ordered_mons = sorted(
                (a for a in clean_mon_reps if a not in used_repl),
                key=lambda a: abs(len(clean_mon_reps[a]) - t_len),
            )
            picked_entry: Optional[Dict[str, object]] = None
            for cand_acc in ordered_mons:
                cand_seq = clean_mon_reps[cand_acc]
                res = qc_cache.get(cand_acc)
                if res is None:
                    res = _fetch_and_validate_foldcomp_monomer(
                        cand_acc,
                        cand_seq,
                        fc_spans.get(cand_acc),
                        min_mean_plddt=70.0,
                        max_term_disorder=0.50,
                    )
                    if res is not None:
                        qc_cache[cand_acc] = res
                if res and bool(res.get("valid")) and float(res.get("mean_plddt", 0.0)) >= 70.0 and float(res.get("term_dis", 1.0)) <= 0.50:
                    used_repl.add(cand_acc)
                    picked_entry = {
                        "acc": cand_acc,
                        "length": len(cand_seq),
                        "mean_plddt": round(float(res["mean_plddt"]), 2),
                        "native_seq": cand_seq,
                    }
                    break
            if picked_entry is None:
                raise RuntimeError(f"Could not find QC-passing Foldcomp AFDB monomer replacement for {name}:{old_acc} (len={t_len})")
            mon_data[name][idx] = picked_entry
            modified_mon_pools.add(name)
            print(
                f"[repair] Swapped {name}[{idx}] {old_acc} -> {picked_entry['acc']} "
                f"(old_len={t_len}, new_len={picked_entry['length']}, pLDDT={picked_entry['mean_plddt']})"
            )

    for name in sorted(modified_hom_pools):
        jp = hom_spec_by_name[name]
        jp.write_text(json.dumps(hom_data[name]), encoding="utf-8")
        print(f"[repair] Updated {jp.name}")
    for name in sorted(modified_mon_pools):
        jp = mon_spec_by_name[name]
        jp.write_text(json.dumps(mon_data[name]), encoding="utf-8")
        print(f"[repair] Updated {jp.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--aux-v26-fasta",
        default=str(NAT_AUX_V26),
        help="Path to round2/natural_aux_hardmine_v26.fasta for matched-family overlap accounting.",
    )
    ap.add_argument(
        "--allow-missing-aux-v26",
        action="store_true",
        help="Allow dry-run test before natural_aux_hardmine_v26.fasta lands (NOT for final build).",
    )
    ap.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip fetching additional UniProt TrEMBL supplements (use only local cached FASTAs).",
    )
    ap.add_argument(
        "--verify-and-repair",
        action="store_true",
        help="Audit existing Wave-6 JSONs on disk, swap any flagged homolog clusters with clean replacements, then verify and write README.",
    )
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 8))
    args = ap.parse_args()

    aux_v26_path = Path(args.aux_v26_fasta).resolve()
    if not aux_v26_path.is_file() and not args.allow_missing_aux_v26:
        raise FileNotFoundError(
            f"Required auxiliary natural pool {aux_v26_path} not found! "
            "Coordinate with @v26-nat-builder or pass --allow-missing-aux-v26 for dry-run only."
        )
    if not NAT_STRATA_12K.is_file():
        raise FileNotFoundError(f"Missing {NAT_STRATA_12K}")
    if not VIRAL_HOLDOUT_FASTA.is_file():
        raise FileNotFoundError(f"Missing {VIRAL_HOLDOUT_FASTA}")

    WAVE6_DIR.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_bin()
    threads = args.threads
    print(f"[init] Using mmseqs binary: {mmseqs_bin} (threads={threads})")

    fc_spans = load_foldcomp_index_readonly()
    sprot_seqs, seq_to_accs = load_sprot_seqs(SPROT_FASTA)
    clusters, mem_to_rep = load_clusters(CLUSTER_TSV)
    print(f"[load] Loaded {len(sprot_seqs):,} Swiss-Prot seqs across {len(clusters):,} <30%-ID clusters.")

    excluded_accs, excluded_seqs, ref_sets, aux_v26_accs_diag = collect_exclusions_and_ref_sets(seq_to_accs, aux_v26_path)

    # Propagate Swiss-Prot secondary accessions and `<30%-ID` cluster memberships
    for acc in list(excluded_accs):
        s_acc = sprot_seqs.get(acc)
        if s_acc:
            for sacc in seq_to_accs.get(s_acc, []):
                excluded_accs.add(sacc)

    excluded_reps: Set[str] = {mem_to_rep[a] for a in excluded_accs if a in mem_to_rep}
    for rep, mems in clusters.items():
        if rep in excluded_accs or any(m in excluded_accs for m in mems):
            excluded_reps.add(rep)

    excl_member_seqs: Set[str] = set()
    for rep in list(excluded_reps):
        if rep in sprot_seqs:
            excl_member_seqs.add(sprot_seqs[rep])
        for m in clusters.get(rep, []):
            if m in sprot_seqs:
                excl_member_seqs.add(sprot_seqs[m])
    for seq_ex in excl_member_seqs:
        excluded_seqs.add(seq_ex)
        for sacc in seq_to_accs.get(seq_ex, []):
            excluded_accs.add(sacc)
            if sacc in mem_to_rep:
                excluded_reps.add(mem_to_rep[sacc])

    aux_v26_reps_diag: Set[str] = {mem_to_rep.get(a, a) for a in aux_v26_accs_diag}
    print(
        f"[exclude] Excluded {len(excluded_accs):,} accessions, {len(excluded_reps):,} Swiss-Prot <30%-ID "
        f"clusters, and {len(excluded_seqs):,} exact sequences against eval holdouts + W1-5.5 "
        f"(aux_v26 paired-family training overlap ALLOWED; tracking {len(aux_v26_reps_diag):,} aux_v26 clusters)."
    )

    if args.verify_and_repair:
        repair_existing_wave6_jsons(
            ref_sets=ref_sets,
            excluded_accs=excluded_accs,
            excluded_reps=excluded_reps,
            excluded_seqs=excluded_seqs,
            sprot_seqs=sprot_seqs,
            clusters=clusters,
            mem_to_rep=mem_to_rep,
            fc_spans=fc_spans,
            mmseqs_bin=mmseqs_bin,
            threads=threads,
        )
        summary_lines = []
        seen_hom_ids = set()
        for name, _, n_q, out_path in HOMOLOG_SPECS:
            entries = json.loads(out_path.read_text(encoding="utf-8"))
            cids = [str(e["cluster_id"]) for e in entries]
            assert len(cids) == len(set(cids)) == n_q
            assert seen_hom_ids.isdisjoint(cids)
            seen_hom_ids.update(cids)
            med_tlen = statistics.median(int(e["target_len"]) for e in entries)
            mean_homs = statistics.mean(len(e["homologs"]) for e in entries)
            n_sp = sum(1 for e in entries if e.get("source") == "SwissProt")
            n_p21 = sum(1 for e in entries if e.get("source") == "Post2021")
            n_dm = sum(1 for e in entries if e.get("source") == "DarkMatter")
            msg = (
                f"- `{out_path.name}`: {len(entries):,} clusters "
                f"(median target_len={med_tlen:.1f}, mean homologs={mean_homs:.2f}, "
                f"SwissProt={n_sp:,}, Post2021={n_p21:,}, DarkMatter={n_dm:,})"
            )
            summary_lines.append(msg)
            print(f"[summary] {msg}")
        seen_mon_accs = set()
        for name, _, n_q, out_path in AFDB_SPECS:
            entries = json.loads(out_path.read_text(encoding="utf-8"))
            accs = [str(e["acc"]) for e in entries]
            assert len(accs) == len(set(accs)) == n_q
            assert seen_mon_accs.isdisjoint(accs)
            assert seen_hom_ids.isdisjoint(accs)
            plddt_vals = [float(e["mean_plddt"]) for e in entries]
            assert min(plddt_vals) >= 70.0
            seen_mon_accs.update(accs)
            med_len = statistics.median(int(e["length"]) for e in entries)
            med_plddt = statistics.median(plddt_vals)
            msg = (
                f"- `{out_path.name}`: {len(entries):,} monomers "
                f"(median length={med_len:.1f}, min_plddt={min(plddt_vals):.2f}, med_plddt={med_plddt:.2f})"
            )
            summary_lines.append(msg)
            print(f"[summary] {msg}")
        n_excl_ecs, n_rem_ecs = write_wave6_zymctrl_excludes()
        ec_msg = f"- `exclude_zymctrl_ecs_w6.txt`: {n_excl_ecs:,} excluded ECs ({n_rem_ecs:,} clean unused ECs remaining)"
        summary_lines.append(ec_msg)
        print(f"[summary] {ec_msg}")
    else:
        # 1. Gather candidate sequences from unused Swiss-Prot (+ pre-2021 UniRef50 orthologs), Post-2021, and 100%-post-2022 DarkMatter
        sp_aug_clusters, sp_aug_seqs, reserved_mon_reps, p21_clusters, p21_seqs = enrich_sprot_and_build_post2021_clusters(
            sprot_clusters=clusters,
            excluded_reps=excluded_reps,
            excluded_accs=excluded_accs,
            excluded_seqs=excluded_seqs,
            sprot_seqs=sprot_seqs,
            fc_spans=fc_spans,
            mmseqs_bin=mmseqs_bin,
            threads=threads,
            skip_fetch=args.skip_fetch,
        )
        dm_clusters, dm_seqs = build_darkmatter_clusters(
            excluded_accs=excluded_accs,
            excluded_seqs=excluded_seqs,
            skip_accs=set(sp_aug_seqs.keys()) | set(p21_seqs.keys()),
            mmseqs_bin=mmseqs_bin,
            threads=threads,
            skip_fetch=args.skip_fetch,
        )

        raw_queries: Dict[str, str] = {}
        for rep, mems in sp_aug_clusters.items():
            if rep in excluded_reps or rep not in sprot_seqs:
                continue
            if rep in reserved_mon_reps:
                rseq = sprot_seqs[rep]
                if rep in fc_spans and rseq not in excluded_seqs and is_valid_synthetic_seq(rseq):
                    raw_queries[f"sp_mon:{rep}"] = rseq
                continue
            if len(mems) >= 3:
                div_pre = [
                    s for s in select_diverse_homologs(mems, sp_aug_seqs, max_homologs=14)
                    if s not in excluded_seqs and is_valid_synthetic_seq(s)
                ]
                if len(div_pre) >= 3:
                    for i_m, s_m in enumerate(div_pre):
                        raw_queries[f"sp_hom:{rep}:{i_m}"] = s_m
                    continue
            rseq = sprot_seqs[rep]
            if rep in fc_spans and rseq not in excluded_seqs and is_valid_synthetic_seq(rseq):
                raw_queries[f"sp_mon:{rep}"] = rseq

        for rep, mems in p21_clusters.items():
            if len(mems) < 3 or rep in excluded_accs:
                continue
            div_pre = [
                s for s in select_diverse_homologs(mems, p21_seqs, max_homologs=12)
                if s not in excluded_seqs and is_valid_synthetic_seq(s)
            ]
            if len(div_pre) >= 3:
                for i_m, s_m in enumerate(div_pre):
                    raw_queries[f"p21_hom:{rep}:{i_m}"] = s_m

        # Cap DarkMatter pre-screened clusters to 2,200 (only ~652 = 15% are needed + spares)
        dm_reps_ge3 = [rep for rep, mems in dm_clusters.items() if len(mems) >= 3 and rep not in excluded_accs]
        rng_dm_cap = random.Random(2026709)
        rng_dm_cap.shuffle(dm_reps_ge3)
        dm_kept = 0
        for rep in dm_reps_ge3:
            if dm_kept >= 2200:
                break
            mems = dm_clusters[rep]
            div_pre = [
                s for s in select_diverse_homologs(mems, dm_seqs, max_homologs=12)
                if s not in excluded_seqs and is_valid_synthetic_seq(s)
            ]
            if len(div_pre) >= 3:
                for i_m, s_m in enumerate(div_pre):
                    raw_queries[f"dm_hom:{rep}:{i_m}"] = s_m
                dm_kept += 1

        print(f"[candidates] Pre-MMseqs individual candidate sequences: {len(raw_queries):,}")

        # 2. Multi-pass undiluted MMseqs2 `fident < 0.25` (`-s 7.5 --min-seq-id 0.25`) screen against all 5 holdout/W1-5.5 ref sets
        #    (cached in `/tmp/w6_postref_surviving_queries_<sig>.json` so downstream tweaks never repeat the 15-min screen!).
        sig_h = hashlib.sha256()
        for qk_s in sorted(raw_queries.keys()):
            sig_h.update(f"{qk_s}:{len(raw_queries[qk_s])}\n".encode("utf-8"))
        for rn_s, rlist_s in sorted(ref_sets.items()):
            sig_h.update(f"ref:{rn_s}:{len(rlist_s)}\n".encode("utf-8"))
        surv_cache_p = Path(f"/tmp/w6_postref_surviving_{sig_h.hexdigest()[:16]}.json")

        if surv_cache_p.is_file():
            surviving_queries = json.loads(surv_cache_p.read_text(encoding="utf-8"))
            print(f"[cache] Loaded {len(surviving_queries):,}/{len(raw_queries):,} surviving post-ref sequences from {surv_cache_p.name}")
        else:
            surviving_queries = dict(raw_queries)
            for pass_name in (
                "natural_strata_12k",
                "sprot_viral_holdout",
                "eval_synthetics_holdout",
                "w1_w55_templates",
                "w1_w55_synthetics",
            ):
                refs = ref_sets[pass_name]
                if not refs:
                    continue
                is_eval_holdout = pass_name in ("natural_strata_12k", "sprot_viral_holdout", "eval_synthetics_holdout")
                bad_keys = mmseqs_flag_sequences_ge_fident(
                    surviving_queries,
                    refs,
                    mmseqs_bin=mmseqs_bin,
                    label=pass_name,
                    max_fident=MAX_FIDENT,
                    sensitivity="7.5",
                    threads=threads,
                    bidirectional=is_eval_holdout,
                    evalue=("1e-1" if is_eval_holdout else "1e-2"),
                )
                for bk in bad_keys:
                    surviving_queries.pop(bk, None)
            try:
                surv_cache_p.write_text(json.dumps(surviving_queries), encoding="utf-8")
            except Exception:
                pass

        # Reassemble clean >=3-homolog clusters and clean AFDB monomers from surviving individual sequences
        sp_hom_buckets: Dict[str, List[str]] = defaultdict(list)
        p21_hom_buckets: Dict[str, List[str]] = defaultdict(list)
        dm_hom_buckets: Dict[str, List[str]] = defaultdict(list)
        cand_monomers: Dict[str, str] = {}

        for qk, seq in surviving_queries.items():
            if qk.startswith("sp_mon:"):
                cand_monomers[qk.split(":", 1)[1]] = seq
            elif qk.startswith("sp_hom:"):
                rep = qk.split(":")[1]
                sp_hom_buckets[rep].append(seq)
            elif qk.startswith("p21_hom:"):
                rep = qk.split(":")[1]
                p21_hom_buckets[rep].append(seq)
            elif qk.startswith("dm_hom:"):
                rep = qk.split(":")[1]
                dm_hom_buckets[rep].append(seq)

        cand_hom_clusters: Dict[str, Tuple[str, List[str]]] = {}
        seen_hom_seq: Set[str] = set()
        for rep, seqs_list in sp_hom_buckets.items():
            uniq = [s for s in seqs_list if s not in seen_hom_seq][:10]
            if len(uniq) >= 3:
                cand_hom_clusters[rep] = ("SwissProt", uniq)
                seen_hom_seq.update(uniq)
                cand_monomers.pop(rep, None)

        for rep, seqs_list in p21_hom_buckets.items():
            if rep in cand_hom_clusters or rep in cand_monomers:
                continue
            uniq = [s for s in seqs_list if s not in seen_hom_seq][:10]
            if len(uniq) >= 3:
                cand_hom_clusters[rep] = ("Post2021", uniq)
                seen_hom_seq.update(uniq)

        for rep, seqs_list in dm_hom_buckets.items():
            if rep in cand_hom_clusters or rep in cand_monomers:
                continue
            uniq = [s for s in seqs_list if s not in seen_hom_seq][:10]
            if len(uniq) >= 3:
                cand_hom_clusters[rep] = ("DarkMatter", uniq)
                seen_hom_seq.update(uniq)

        cand_monomers = {a: s for a, s in cand_monomers.items() if s not in seen_hom_seq}
        print(
            f"[post-ref <25%-ID] Clean >=3-homolog clusters: {len(cand_hom_clusters):,} "
            f"(SwissProt={sum(1 for t, _ in cand_hom_clusters.values() if t == 'SwissProt'):,}, "
            f"Post2021={sum(1 for t, _ in cand_hom_clusters.values() if t == 'Post2021'):,}, "
            f"DarkMatter={sum(1 for t, _ in cand_hom_clusters.values() if t == 'DarkMatter'):,}) | "
            f"Clean AFDB monomers: {len(cand_monomers):,}"
        )

        # 3. Enforce `<25%-ID` (`-s 7.5`) pairwise disjointness across ALL candidate clusters & monomers
        clean_hom, clean_mon = deduplicate_groups_pairwise_lt25(
            cand_hom_clusters,
            cand_monomers,
            mmseqs_bin=mmseqs_bin,
            threads=threads,
            min_mon_keep=2200,
        )

        total_hom_needed = sum(n_q for _, _, n_q, _ in HOMOLOG_SPECS)
        total_mon_needed = sum(n_q for _, _, n_q, _ in AFDB_SPECS)
        if len(clean_hom) < total_hom_needed:
            raise RuntimeError(f"Need {total_hom_needed} clean >=3-homolog clusters, only {len(clean_hom)} survived.")
        if len(clean_mon) < total_mon_needed:
            raise RuntimeError(f"Need {total_mon_needed} clean AFDB monomers, only {len(clean_mon)} survived.")

        manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}

        # 4. Allocate stratified Q(L)-matched homolog cluster JSONs & AFDB monomer JSONs,
        #    then run exact final-DB-size MMseqs2 convergence pruning BEFORE writing to disk!
        hom_alloc = allocate_variable_q_matched_clusters(clean_hom, pmf, HOMOLOG_SPECS)
        mon_alloc = allocate_disjoint_afdb_monomer_pools_readonly_cache(clean_mon, fc_spans, pmf, AFDB_SPECS)

        used_hom_cids: Set[str] = {str(e["cluster_id"]) for name_h, _, _, _ in HOMOLOG_SPECS for e in hom_alloc[name_h]}
        used_mon_accs: Set[str] = {str(e["acc"]) for name_m, _, _, _ in AFDB_SPECS for e in mon_alloc[name_m]}
        qc_cache_conv: Dict[str, Dict[str, object]] = {}
        for cache_p in (W55_AFDB_QC_CACHE_PATH, TMP_AFDB_QC_CACHE):
            if cache_p.is_file():
                try:
                    qc_cache_conv.update(json.loads(cache_p.read_text(encoding="utf-8")))
                except Exception:
                    pass

        verified_clean_qks: Set[str] = set()
        for conv_pass in range(1, 6):
            alloc_q: Dict[str, str] = {}
            q_to_pool: Dict[str, str] = {}
            for name, _, _, _ in HOMOLOG_SPECS:
                for e in hom_alloc[name]:
                    cid = str(e["cluster_id"])
                    for i_h, hs in enumerate(e["homologs"]):
                        qk = f"{name}:{cid}:{i_h}"
                        alloc_q[qk] = str(hs)
                        q_to_pool[qk] = name
            for name, _, _, _ in AFDB_SPECS:
                for e in mon_alloc[name]:
                    acc = str(e["acc"])
                    qk = f"{name}:{acc}"
                    alloc_q[qk] = str(e["native_seq"])
                    q_to_pool[qk] = name

            check_q = {qk: s for qk, s in alloc_q.items() if qk not in verified_clean_qks}
            if not check_q:
                print(f"[converge] Pass {conv_pass}: 0 new sequences to check across {len(alloc_q):,} allocated sequences!")
                break

            flagged_qks: Set[str] = set()
            for lbl_c, refs_c in ref_sets.items():
                if not refs_c:
                    continue
                flagged_qks |= mmseqs_flag_sequences_ge_fident(
                    check_q,
                    refs_c,
                    mmseqs_bin=mmseqs_bin,
                    label=f"conv{conv_pass}_{lbl_c}",
                    max_fident=MAX_FIDENT,
                    sensitivity="7.5",
                    threads=threads,
                    bidirectional=(lbl_c in ("natural_strata_12k", "sprot_viral_holdout", "eval_synthetics_holdout")),
                    evalue="1.5e-2",
                )

            # Catch cross-pool >=0.25 pairs (full self-search on pass 1; check_q vs alloc_q bidirectional on pass >=2)
            tmp_cc = Path(tempfile.mkdtemp(prefix=f"w6_conv{conv_pass}_cross_"))
            try:
                q_fa_c = tmp_cc / "check.fa"
                t_fa_c = tmp_cc / "alloc.fa"
                res_tsv_c = tmp_cc / "hits.tsv"
                scr_c = tmp_cc / "scr"
                qid_map_c: Dict[str, str] = {}
                tid_map_c: Dict[str, str] = {}
                with open(q_fa_c, "w", encoding="utf-8") as fh_c:
                    for idx_c, (qk_c, s_c) in enumerate(check_q.items(), 1):
                        qid_c = f"cq{idx_c}"
                        qid_map_c[qid_c] = qk_c
                        fh_c.write(f">{qid_c}\n{s_c}\n")
                if conv_pass == 1:
                    t_fa_c = q_fa_c
                    tid_map_c = qid_map_c
                else:
                    with open(t_fa_c, "w", encoding="utf-8") as tfh_c:
                        for idx_t, (qk_t, s_t) in enumerate(alloc_q.items(), 1):
                            tid_c = f"ct{idx_t}"
                            tid_map_c[tid_c] = qk_t
                            tfh_c.write(f">{tid_c}\n{s_t}\n")
                subprocess.run(
                    [
                        mmseqs_bin, "easy-search", str(q_fa_c), str(t_fa_c), str(res_tsv_c), str(scr_c),
                        "-s", "7.5", "-e", "1.5e-2", "--min-seq-id", str(MAX_FIDENT), "--max-seqs", "1000",
                        "--format-output", "query,target,fident", "--threads", str(threads), "-v", "0",
                    ],
                    check=True,
                )
                if res_tsv_c.exists():
                    with open(res_tsv_c, "r", encoding="utf-8") as rfh_c:
                        for ln_c in rfh_c:
                            pts = ln_c.strip().split("\t")
                            if len(pts) < 3:
                                continue
                            qk_a, qk_b = qid_map_c[pts[0]], tid_map_c[pts[1]]
                            if q_to_pool[qk_a] == q_to_pool[qk_b]:
                                continue
                            fid_c = float(pts[2])
                            if fid_c > 1.0:
                                fid_c /= 100.0
                            if fid_c >= MAX_FIDENT and qk_a not in flagged_qks and qk_b not in flagged_qks:
                                flagged_qks.add(qk_a if conv_pass > 1 else max(qk_a, qk_b))
                if conv_pass > 1:
                    res_rev_c = tmp_cc / "hits_rev.tsv"
                    scr_rev_c = tmp_cc / "scr_rev"
                    subprocess.run(
                        [
                            mmseqs_bin, "easy-search", str(t_fa_c), str(q_fa_c), str(res_rev_c), str(scr_rev_c),
                            "-s", "7.5", "-e", "1.5e-2", "--min-seq-id", str(MAX_FIDENT), "--max-seqs", "1000",
                            "--format-output", "query,target,fident", "--threads", str(threads), "-v", "0",
                        ],
                        check=True,
                    )
                    if res_rev_c.exists():
                        with open(res_rev_c, "r", encoding="utf-8") as rfh_r:
                            for ln_r in rfh_r:
                                pts = ln_r.strip().split("\t")
                                if len(pts) < 3:
                                    continue
                                qk_t, qk_q = tid_map_c[pts[0]], qid_map_c[pts[1]]
                                if q_to_pool[qk_t] == q_to_pool[qk_q]:
                                    continue
                                fid_c = float(pts[2])
                                if fid_c > 1.0:
                                    fid_c /= 100.0
                                if fid_c >= MAX_FIDENT and qk_t not in flagged_qks and qk_q not in flagged_qks:
                                    flagged_qks.add(qk_q)
            finally:
                shutil.rmtree(tmp_cc, ignore_errors=True)

            verified_clean_qks |= (set(check_q.keys()) - flagged_qks)
            if not flagged_qks:
                print(f"[converge] Pass {conv_pass}: 0 boundary/cross-pool hits across {len(alloc_q):,} allocated sequences!")
                break

            n_trimmed_hom, n_swapped_hom, n_swapped_mon = 0, 0, 0
            for name, _, _, _ in HOMOLOG_SPECS:
                for idx_e, e in enumerate(hom_alloc[name]):
                    cid = str(e["cluster_id"])
                    bad_ih = {
                        i_h for i_h in range(len(e["homologs"])) if f"{name}:{cid}:{i_h}" in flagged_qks
                    }
                    if not bad_ih:
                        continue
                    kept_h = [h for i_h, h in enumerate(e["homologs"]) if i_h not in bad_ih]
                    if len(kept_h) >= 3:
                        e["homologs"] = kept_h
                        n_trimmed_hom += 1
                        continue
                    want_s = str(e.get("source", "SwissProt"))
                    t_len = int(e["target_len"])
                    spares = [
                        r for r, (s_lbl, _) in clean_hom.items()
                        if r not in used_hom_cids and r not in used_mon_accs and s_lbl == want_s
                    ]
                    if not spares:
                        spares = [
                            r for r in clean_hom
                            if r not in used_hom_cids and r not in used_mon_accs
                        ]
                    if not spares:
                        raise RuntimeError(f"Exhausted spare homolog clusters during convergence pass {conv_pass}")
                    best_r = min(
                        spares,
                        key=lambda r: (
                            abs(sorted(len(x) for x in clean_hom[r][1])[len(clean_hom[r][1]) // 2] - t_len),
                            -len(clean_hom[r][1]),
                        ),
                    )
                    used_hom_cids.add(best_r)
                    s_lbl_new, homs_new = clean_hom[best_r]
                    hom_alloc[name][idx_e] = {
                        "cluster_id": best_r,
                        "source": s_lbl_new,
                        "target_len": t_len,
                        "homologs": list(homs_new),
                    }
                    n_swapped_hom += 1

            for name, _, _, _ in AFDB_SPECS:
                for idx_e, e in enumerate(mon_alloc[name]):
                    acc = str(e["acc"])
                    if f"{name}:{acc}" not in flagged_qks:
                        continue
                    t_len = int(e["length"])
                    cand_ms = sorted(
                        (a for a in clean_mon if a not in used_mon_accs and a not in used_hom_cids and a in fc_spans),
                        key=lambda a: abs(len(clean_mon[a]) - t_len),
                    )
                    picked_m: Optional[Dict[str, object]] = None
                    for ca in cand_ms:
                        cs = clean_mon[ca]
                        res_m = qc_cache_conv.get(ca)
                        if res_m is None:
                            res_m = _fetch_and_validate_foldcomp_monomer(
                                ca, cs, fc_spans.get(ca), min_mean_plddt=70.0, max_term_disorder=0.50
                            )
                            if res_m is not None:
                                qc_cache_conv[ca] = res_m
                        used_mon_accs.add(ca)
                        if res_m and bool(res_m.get("valid")) and float(res_m.get("mean_plddt", 0.0)) >= 70.0 and float(res_m.get("term_dis", 1.0)) <= 0.50:
                            picked_m = {
                                "acc": ca,
                                "length": len(cs),
                                "mean_plddt": round(float(res_m["mean_plddt"]), 2),
                                "native_seq": cs,
                            }
                            break
                    if picked_m is None:
                        raise RuntimeError(f"Exhausted spare AFDB monomers during convergence pass {conv_pass}")
                    mon_alloc[name][idx_e] = picked_m
                    n_swapped_mon += 1

            print(
                f"[converge] Pass {conv_pass}: pruned {len(flagged_qks)} boundary seqs "
                f"(trimmed_clusters={n_trimmed_hom}, swapped_clusters={n_swapped_hom}, swapped_monomers={n_swapped_mon})."
            )

        summary_lines = []
        seen_hom_ids = set()
        prompted_hom_seqs: Set[str] = set()
        selected_source_by_cid: Dict[str, str] = {}
        for name, _, n_q, out_path in HOMOLOG_SPECS:
            entries = hom_alloc[name]
            cids = [str(e["cluster_id"]) for e in entries]
            assert len(cids) == len(set(cids)) == n_q
            assert seen_hom_ids.isdisjoint(cids)
            seen_hom_ids.update(cids)
            for e in entries:
                selected_source_by_cid[str(e["cluster_id"])] = str(e.get("source", ""))
                prompted_hom_seqs.update(str(h) for h in e.get("homologs", []))
            out_path.write_text(json.dumps(entries), encoding="utf-8")
            med_tlen = statistics.median(int(e["target_len"]) for e in entries)
            mean_homs = statistics.mean(len(e["homologs"]) for e in entries)
            n_sp = sum(1 for e in entries if e.get("source") == "SwissProt")
            n_p21 = sum(1 for e in entries if e.get("source") == "Post2021")
            n_dm = sum(1 for e in entries if e.get("source") == "DarkMatter")
            msg = (
                f"- `{out_path.name}`: {len(entries):,} clusters "
                f"(median target_len={med_tlen:.1f}, mean homologs={mean_homs:.2f}, "
                f"SwissProt={n_sp:,}, Post2021={n_p21:,}, DarkMatter={n_dm:,})"
            )
            summary_lines.append(msg)
            print(f"[write] {msg}")

        # Write full un-prompted sibling cluster members of all selected homolog clusters (`w6_trembl_cluster_members_ref.fasta.gz`)
        # so `run_wave6_all.sh`'s `COMBINED_NAT_REF` catches >=0.90 near-natural copies of un-prompted sibling orthologs!
        sibling_written = 0
        seen_sibling_seq: Set[str] = set(prompted_hom_seqs)
        with gzip.open(TREMBL_SIBLING_REF_GZ, "wt", encoding="utf-8") as gzh:
            for cid, src_lbl in sorted(selected_source_by_cid.items()):
                if src_lbl == "SwissProt":
                    mems_all = sp_aug_clusters.get(cid, [])
                    smap = sp_aug_seqs
                elif src_lbl == "Post2021":
                    mems_all = p21_clusters.get(cid, [])
                    smap = p21_seqs
                else:
                    mems_all = dm_clusters.get(cid, [])
                    smap = dm_seqs
                for m_acc in mems_all:
                    m_seq = smap.get(m_acc)
                    if m_seq and m_seq not in seen_sibling_seq and is_valid_synthetic_seq(m_seq):
                        seen_sibling_seq.add(m_seq)
                        sibling_written += 1
                        gzh.write(f">W6Sibling_{sibling_written:06d} cluster={cid} acc={m_acc} source={src_lbl}\n{m_seq}\n")
        sib_msg = (
            f"- `{TREMBL_SIBLING_REF_GZ.name}`: {sibling_written:,} un-prompted sibling cluster member sequences "
            "(loaded by `run_wave6_all.sh` for `<0.90` near-natural sibling-copy filtering)"
        )
        summary_lines.append(sib_msg)
        print(f"[write] {sib_msg}")

        seen_mon_accs = set()
        for name, _, n_q, out_path in AFDB_SPECS:
            entries = mon_alloc[name]
            accs = [str(e["acc"]) for e in entries]
            assert len(accs) == len(set(accs)) == n_q
            assert seen_mon_accs.isdisjoint(accs)
            assert seen_hom_ids.isdisjoint(accs)
            plddt_vals = [float(e["mean_plddt"]) for e in entries]
            assert min(plddt_vals) >= 70.0
            seen_mon_accs.update(accs)
            out_path.write_text(json.dumps(entries), encoding="utf-8")
            med_len = statistics.median(int(e["length"]) for e in entries)
            med_plddt = statistics.median(plddt_vals)
            msg = (
                f"- `{out_path.name}`: {len(entries):,} monomers "
                f"(median length={med_len:.1f}, min_plddt={min(plddt_vals):.2f}, med_plddt={med_plddt:.2f})"
            )
            summary_lines.append(msg)
            print(f"[write] {msg}")

        n_excl_ecs, n_rem_ecs = write_wave6_zymctrl_excludes()
        ec_msg = f"- `exclude_zymctrl_ecs_w6.txt`: {n_excl_ecs:,} excluded ECs ({n_rem_ecs:,} clean unused ECs remaining)"
        summary_lines.append(ec_msg)
        print(f"[write] {ec_msg}")

    # 5. Independent Post-Write Disk Verification Audit
    print("[verify] Running independent MMseqs2 (-s 7.5, fident < 0.25) audit on written JSONs...")
    verify_counts = verify_written_wave6_jsons(
        ref_sets=ref_sets,
        excluded_accs=excluded_accs,
        excluded_reps=excluded_reps,
        mem_to_rep=mem_to_rep,
        mmseqs_bin=mmseqs_bin,
        threads=threads,
    )

    n_hom_paired_aux = sum(1 for cid in seen_hom_ids if mem_to_rep.get(cid, cid) in aux_v26_reps_diag)
    n_mon_paired_aux = sum(1 for acc in seen_mon_accs if mem_to_rep.get(acc, acc) in aux_v26_reps_diag)
    print(
        f"[paired-family] Wave-6 conditioning overlap with `{aux_v26_path.name}` (intentionally allowed): "
        f"homolog_clusters={n_hom_paired_aux:,}/{len(seen_hom_ids):,}, "
        f"afdb_monomers={n_mon_paired_aux:,}/{len(seen_mon_accs):,}"
    )

    aux_v26_note = (
        f"Intentionally **allowed** to share protein families with `{aux_v26_path.name}` "
        f"({len(aux_v26_reps_diag):,} aux natural clusters; paired-family overlap: "
        f"`{n_hom_paired_aux:,}/{len(seen_hom_ids):,}` homolog clusters, "
        f"`{n_mon_paired_aux:,}/{len(seen_mon_accs):,}` AFDB monomers) to eliminate protein-family shortcuts "
        "(`run_wave6_all.sh` enforces `<0.90` near-natural identity filtering against `natural_aux_hardmine_v26.fasta`)."
        if aux_v26_reps_diag
        else "Intentionally **allowed** to share protein families with `natural_aux_hardmine_v26.fasta` (not yet present)."
    )
    readme_lines = [
        "# Wave 6 Disjoint Conditioning Inputs (`round2/inputs_cache/wave6/`)",
        "",
        "Generated deterministically and independently leak-verified by `round2/build_wave6_inputs.py`.",
        "",
        "## Zero-Leakage & Strict `<25%-ID` Guarantees",
        "- Zero accession, secondary-accession exact sequence, `<30%`-ID Swiss-Prot cluster (`sprot30_cluster.tsv`), AFDB backbone, or EC overlap with all evaluation & cross-wave holdouts:",
        "  - `round2/natural_strata_12k.fasta` (all 12,000 naturals across `Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`, and `Excised_Domains`),",
        "  - `round2/.natural_build/sprot_viral_holdout_ref.fasta` (all 17,932 held-out viral proteins + `VIRAL_KEYWORDS`/`(fragment)` filter),",
        "  - ALL Wave 1–5.5 conditioning template files (`manifest.json`, `protmamba_clusters.json`, `inputs_cache/wave5/*.json`, `inputs_cache/wave55/*.json`), and",
        "  - ALL Wave 1–5.5 synthetic FASTAs (`sequences`, `sequences_pilot`, `sequences_round2`, `sequences_wave3`, `sequences_wave4*`, `sequences_wave5*`, `sequences_wave55*`).",
        f"- **Matched-family training design:** {aux_v26_note}",
        "- Screened via multi-pass undiluted `mmseqs easy-search -s 7.5 -e 1e-2 --max-seqs 1000` (`fident < 0.25`) against every holdout set above AND cross-pool pairwise deduplicated at `<25%-ID` (`-s 7.5`) so all 5 homolog pools and 2 AFDB monomer pools have `0` cross-pool alignments `>= 0.25`.",
        "- Strictly matched to continuous `[50, 500]` aa monomer length distribution $Q(L)$ via smooth weighted round-robin, with `100%` passing `common.is_valid_synthetic_seq`.",
        "",
        "## Artifacts",
        *summary_lines,
        "",
        "## Independent Post-Write MMseqs2 (`-s 7.5`, `fident >= 0.25`) Audit Counts",
        *[f"- `{k}`: `{v}` hits" for k, v in verify_counts.items()],
        "",
    ]
    (WAVE6_DIR / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    print("[DONE] All Wave-6 conditioning JSONs + README.md built and verified with 0 >=25%-ID hits.")


if __name__ == "__main__":
    main()
