#!/usr/bin/env python3
"""Build the v2.6 4-stratum, strictly eval-disjoint (<25%-ID) auxiliary natural negative pool.

Constructs `round2/natural_aux_hardmine_v26.fasta` (~24.5k-25.5k Q(L)-matched natural proteins across
all 4 benchmark natural strata: `DarkMatter_Metagenomic`, `Pre2021_InDist`, `Post2021_Temporal`,
and `Excised_Domains`) + provenance `round2/README_aux_natural_v26.md`.

Leaves `round2/build_aux_natural_pool.py`, `round2/natural_aux_hardmine_pool.fasta`,
`round2/natural_strata_12k.fasta`, and all pre-existing `round2/.natural_build/` files untouched.
All MMseqs2 scratch files live strictly under `/tmp/v26_nat_build_<pid>` and are cleaned up on exit.

Zero-leakage, matched-family, & quality guarantees:
  1. Zero accession, `<30%`-ID Swiss-Prot cluster (`sprot30_cluster.tsv`), 4-char PDB entry,
     parent protein ORF, or exact-sequence overlap with:
     - `natural_strata_12k.fasta`, `natural_stratum_excised_domains_3k.fasta`,
       `natural_strata_9k.fasta`, `natural_strata_combined.fasta`, `natural_pool_matched.fasta`,
       `Natural_SwissProt_Disjoint.fasta`,
     - `sprot_viral_holdout_ref.fasta` + all Swiss-Prot viral/phage/fragment entries,
     - exact-sequence exclusion against all emitted synthetic FASTAs across Waves 1-5.5.
  2. Matched-family training design: Waves 1-6 conditioning templates/homologs are intentionally
     ALLOWED to share protein families with `natural_aux_hardmine_v26.fasta` so the detector
     cannot exploit a protein-family shortcut between synthetic templates and training naturals.
  3. Strict `<25%` bidirectional MMseqs2 sequence identity (`easy-search -s 7.5 -e 1e-2 --max-seqs 1000`,
     `fident < 0.25`) verified against:
     - `natural_strata_12k.fasta` (all 12,000 benchmark naturals across all 4 strata, undiluted),
     - `sprot_viral_holdout_ref.fasta` (17,932 viral/phage/capsid proteins, undiluted).
  4. Strict `<30%` internal & cross-stratum MMseqs2 pairwise non-redundancy (`-s 7.5 -e 1e-2
     --max-seqs 1000`, zero pairs with `fident >= 0.30`), zero duplicate sequences, and `<= 1`
     sequence per parent UniProt accession / `<30%` cluster / 4-char PDB entry across the pool.
  5. 100% post-2022 `DarkMatter_Metagenomic` across all `[50, 500]` aa; 100% pass
     `common.is_valid_synthetic_seq`; `Excised_Domains` 100% strip-invariant under
     `construct_normalizer.normalize_construct_seq`, matched to $Q(L)$.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

from common import (  # noqa: E402
    CANONICAL_AA,
    MAX_LEN,
    MIN_LEN,
    is_valid_synthetic_seq,
    parse_fasta,
    sample_target_lengths,
)
from construct_normalizer import normalize_construct_seq  # noqa: E402
from build_natural_pool import (  # noqa: E402
    VIRAL_KEYWORDS,
    _clean_acc,
    fetch_uniprot_paginated,
)
from build_excised_domains_pool import (  # noqa: E402
    CandidateDomain,
    gather_candidates_from_sifts_and_ft_domains,
    parse_sprot_for_exclusion_and_refs,
    passes_quality_and_strip_gate,
)
from build_wave5_inputs import (  # noqa: E402
    CLUSTER_TSV,
    INPUTS_CACHE,
    MANIFEST_JSON,
    NAT_DISJOINT,
    NAT_STRATA_9K,
    NAT_STRATA_COMBINED,
    PROTMAMBA_JSON,
    SPROT_FASTA,
    WAVE5_DIR,
    extract_regex_tokens,
    find_mmseqs_bin,
    load_clusters,
    load_sprot_seqs,
    select_diverse_homologs,
)

WAVE55_DIR = INPUTS_CACHE / "wave55"
NAT_STRATA_12K = ROUND2_DIR / "natural_strata_12k.fasta"
NAT_EXCISED_3K = ROUND2_DIR / "natural_stratum_excised_domains_3k.fasta"
NAT_POOL_MATCHED = ROUND2_DIR / "natural_pool_matched.fasta"
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"

NAT_AUX_V1 = ROUND2_DIR / "natural_aux_hardmine_pool.fasta"
INDIST_REPS_FASTA = NAT_BUILD_DIR / "clean_reps_Pre2021_InDist_vs_Templates_Viral_n35772_r11993128_s6.0.fasta"
DARK_REPS_FASTA = NAT_BUILD_DIR / "clean_reps_DarkMatter_Metagenomic_NonViral_n33168_r129746111_s6.0.fasta"
DARK_LONG_FETCH_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_long250_500_v26.fasta"
DARK_ENV_ANYDATE_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_env_anydate_250_500_v26.fasta"
DARK_TREMBL_POST2022_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_trembl_250_500_v26.fasta"
DARK_PROK_BAC_250_500_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_bac_250_500_v26.fasta"
DARK_PROK_ARC_250_500_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_arc_250_500_v26.fasta"
DARK_EUK_50_249_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_euk_50_249_v26.fasta"
DARK_EUK_250_500_FASTA = NAT_BUILD_DIR / "uniprot_dark_matter_post2022_euk_250_500_v26.fasta"
POST_REPS_FASTA = NAT_BUILD_DIR / "clean_reps_Post2021_Temporal_NonViral_n107976_r125655881_s6.0.fasta"
POST_RAW_FASTA = NAT_BUILD_DIR / "uniprot_post2021_temporal_raw_anystart_v2.fasta"
EXCISED_COMBINED_REF_FASTA = NAT_BUILD_DIR / "excised_domains_combined_ref.fasta"
VIRAL_REF_FASTA = NAT_BUILD_DIR / "sprot_viral_holdout_ref.fasta"
SPROT_GZ = NAT_BUILD_DIR / "uniprot_sprot.fasta.gz"
PDB_SEQRES_GZ = NAT_BUILD_DIR / "pdb_seqres.txt.gz"
SIFTS_TSV_GZ = NAT_BUILD_DIR / "pdb_chain_uniprot.tsv.gz"
FT_DOM_TSV_GZ = NAT_BUILD_DIR / "sprot_gt500_ft_domain.tsv.gz"
TREMBL_FT_DOM_TSV_GZ = NAT_BUILD_DIR / "trembl_gt500_ft_domain_v26.tsv.gz"
AFDB_QC_CACHE_JSON = NAT_BUILD_DIR / "afdb_qc_cache_w55.json"
FOLDCOMP_LOOKUP = NAT_BUILD_DIR / "foldcomp_db" / "afdb_swissprot_v4.lookup"

OUT_FASTA = ROUND2_DIR / "natural_aux_hardmine_v26.fasta"
OUT_README = ROUND2_DIR / "README_aux_natural_v26.md"

TARGET_PRE2021 = 7500
TARGET_DARK = 12000
DARK_MAX_DELTA = 25  # Strict Q(L) parity supported by targeted taxonomy-balanced DarkMatter UniProt fetch
DEFAULT_DARK_EUK_FRAC = 0.20  # Length-invariant 20% Eukaryota / 80% Prokaryota split across [50, 500] aa
TARGET_POST2021 = 3000
POST2021_MAX_DELTA = 30
TARGET_EXCISED = 3000
EXCISED_MAX_DELTA = 30  # Matched strictly on excised ESM-2 input length (no unbounded fallback)

MAX_FIDENT_REF = 0.25
MAX_FIDENT_INTRA = 0.30

# Locked Wave 1-5.5 synthetic directories for deterministic reproducibility
WAVE_LOCKED_FASTA_DIRS: Tuple[Path, ...] = (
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
)

CANONICAL_STRATA: Tuple[str, ...] = (
    "Pre2021_InDist",
    "DarkMatter_Metagenomic",
    "Post2021_Temporal",
    "Excised_Domains",
)


def _add_acc_variants(acc_set: Set[str], raw_val: str) -> None:
    v = raw_val.strip()
    if not v:
        return
    acc_set.add(v)
    c = _clean_acc(v)
    if c:
        acc_set.add(c)
        if "-" in c:
            base = c.split("-", 1)[0]
            if base:
                acc_set.add(base)


def collect_all_exclusions(
    seq_to_accs: Dict[str, List[str]],
    sprot_wt_seqs: Dict[str, str],
) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    """Collect `(forbidden_accs, forbidden_pdb4, forbidden_exact_seqs, w1_w55_tmpl_accs_diag)`.

    Eval holdouts (`natural_strata_12k.fasta` + viral/fragment entries) are strictly excluded at
    accession, `<30%`-ID cluster, 4-char PDB, exact-sequence, and bidirectional `<25%`-ID MMseqs2
    levels. Emitted synthetic sequences across Waves 1-5.5 are exact-sequence excluded.

    Waves 1-5.5 conditioning templates/homologs are intentionally NOT excluded from training
    auxiliary naturals so the detector sees matched-family natural counterparts (eliminating
    the protein-family shortcut); their accessions are returned solely for provenance diagnostics.
    """
    forbidden_accs: Set[str] = set()
    forbidden_pdb4: Set[str] = set()
    forbidden_seqs: Set[str] = set()
    w1_w55_tmpl_accs_diag: Set[str] = set()

    def _add_seq_exclusions(s: str, exclude_accs: bool = True) -> None:
        if not s:
            return
        forbidden_seqs.add(s)
        norm_s = normalize_construct_seq(s)
        if norm_s:
            forbidden_seqs.add(norm_s)
        if exclude_accs:
            for sacc in seq_to_accs.get(s, []):
                _add_acc_variants(forbidden_accs, sacc)
            if norm_s and norm_s != s:
                for sacc in seq_to_accs.get(norm_s, []):
                    _add_acc_variants(forbidden_accs, sacc)

    for nat_p in (NAT_STRATA_12K, NAT_EXCISED_3K, NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT, NAT_POOL_MATCHED):
        if not nat_p.exists():
            continue
        for hdr, seq in parse_fasta(nat_p):
            _add_seq_exclusions(seq, exclude_accs=True)
            for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
                _add_acc_variants(forbidden_accs, m)
            for m in re.findall(r"(?:^|\s)pdb=(\S+)", hdr):
                forbidden_accs.add(m)
                p4 = m.split("_", 1)[0].lower()
                if len(p4) == 4:
                    forbidden_pdb4.add(p4)
            for tok in hdr.split():
                if "|" in tok:
                    for part in tok.split("|"):
                        if part:
                            _add_acc_variants(forbidden_accs, part)

    # Track W1-5.5 conditioning template accessions purely for matched-family provenance reporting
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for pool in manifest.get("afdb_pools", {}).values():
        for entry in pool:
            acc = str(entry.get("acc") or "")
            if acc:
                _add_acc_variants(w1_w55_tmpl_accs_diag, acc)

    json_files: List[Path] = []
    if PROTMAMBA_JSON.exists():
        json_files.append(PROTMAMBA_JSON)
    for wdir in (WAVE5_DIR, WAVE55_DIR):
        if wdir.exists():
            json_files.extend(sorted(wdir.glob("*.json")))
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        for entry in data:
            if not isinstance(entry, dict):
                continue
            for k_acc in ("cluster_id", "acc"):
                val = str(entry.get(k_acc) or "")
                if val:
                    _add_acc_variants(w1_w55_tmpl_accs_diag, val)
            for hseq in entry.get("homologs", []):
                hs = str(hseq).strip().upper().replace("-", "")
                for sacc in seq_to_accs.get(hs, []):
                    _add_acc_variants(w1_w55_tmpl_accs_diag, sacc)

    # Exact-sequence exclusion of all emitted synthetic FASTAs across Waves 1-5.5 and Pilot
    for fdir in WAVE_LOCKED_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            for _, seq in parse_fasta(fp):
                _add_seq_exclusions(seq, exclude_accs=False)

    return forbidden_accs, forbidden_pdb4, forbidden_seqs, w1_w55_tmpl_accs_diag


def mmseqs_search_pairs(
    queries: Dict[str, str],
    targets: Dict[str, str],
    mmseqs_bin: str,
    tmp_dir: Path,
    min_fident: float,
    evalue: str = "1e-2",
    max_seqs: int = 1000,
    sensitivity: str = "7.5",
    threads: int = 8,
) -> List[Tuple[str, str, float]]:
    """Run `mmseqs easy-search` and return `(query_key, target_key, fident)` with `fident >= min_fident`."""
    if not queries or not targets:
        return []
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_fa = tmp_dir / "queries.fasta"
    t_fa = tmp_dir / "targets.fasta"
    hits_tsv = tmp_dir / "hits.tsv"
    scr = tmp_dir / "scratch"
    scr.mkdir(parents=True, exist_ok=True)

    qid_to_key: Dict[str, str] = {}
    tid_to_key: Dict[str, str] = {}
    try:
        with open(q_fa, "w", encoding="utf-8") as qfh:
            for i, (k, s) in enumerate(queries.items(), 1):
                qid = f"q{i}"
                qid_to_key[qid] = k
                qfh.write(f">{qid}\n{s}\n")
        with open(t_fa, "w", encoding="utf-8") as tfh:
            for j, (k, s) in enumerate(targets.items(), 1):
                tid = f"t{j}"
                tid_to_key[tid] = k
                tfh.write(f">{tid}\n{s}\n")

        cmd = [
            mmseqs_bin,
            "easy-search",
            str(q_fa),
            str(t_fa),
            str(hits_tsv),
            str(scr),
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--min-seq-id",
            str(min_fident),
            "--max-seqs",
            str(max_seqs),
            "--format-output",
            "query,target,fident",
            "--threads",
            str(threads),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True)
        out: List[Tuple[str, str, float]] = []
        if hits_tsv.exists():
            with open(hits_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    qid, tid, fid_s = parts[:3]
                    fid = float(fid_s)
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= min_fident:
                        qk = qid_to_key.get(qid)
                        tk = tid_to_key.get(tid)
                        if qk is not None and tk is not None:
                            out.append((qk, tk, fid))
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def screen_bidirectional_lt25(
    candidates: Dict[str, str],
    ref_seqs: Sequence[str],
    tag: str,
    mmseqs_bin: str,
    tmp_base: Path,
    threads: int,
    evalue: str = "1e-2",
    max_seqs: int = 1000,
    bidirectional: bool = True,
) -> Set[str]:
    """Drop any candidate key that has `fident >= 0.25` in `cand -> ref` (and `ref -> cand` if bidirectional)."""
    if not candidates or not ref_seqs:
        return set()
    dedup_ref: Dict[str, str] = {}
    seen_r: Set[str] = set()
    for idx, s in enumerate(ref_seqs, 1):
        if s and s not in seen_r:
            seen_r.add(s)
            dedup_ref[f"r{idx}"] = s
    if not dedup_ref:
        return set()

    t0 = time.time()
    fwd = mmseqs_search_pairs(
        candidates,
        dedup_ref,
        mmseqs_bin=mmseqs_bin,
        tmp_dir=tmp_base / f"fwd_{tag}",
        min_fident=MAX_FIDENT_REF,
        evalue=evalue,
        max_seqs=max_seqs,
        sensitivity="7.5",
        threads=threads,
    )
    flagged: Set[str] = {qk for qk, _, _ in fwd}
    rem = {k: v for k, v in candidates.items() if k not in flagged}
    if bidirectional and rem:
        rev = mmseqs_search_pairs(
            dedup_ref,
            rem,
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / f"rev_{tag}",
            min_fident=MAX_FIDENT_REF,
            evalue=evalue,
            max_seqs=max_seqs,
            sensitivity="7.5",
            threads=threads,
        )
        flagged |= {tk for _, tk, _ in rev}
    print(
        f"[mmseqs <25% vs {tag:<16}] dropped {len(flagged):>6,} / {len(candidates):>6,} "
        f"({len(candidates) - len(flagged):>6,} remain, {time.time() - t0:.1f}s)"
    )
    return flagged


def greedy_dedup_lt30(
    ordered_keys: Sequence[str],
    seq_map: Dict[str, str],
    mmseqs_bin: str,
    tmp_dir: Path,
    threads: int,
    same_parent_fn=None,
    evalue: str = "1e-2",
    max_seqs: int = 1000,
) -> List[str]:
    """Return an independent-set subset of `ordered_keys` with zero pairwise hits at `fident >= 0.30`."""
    sub_q = {k: seq_map[k] for k in ordered_keys}
    pairs = mmseqs_search_pairs(
        sub_q,
        sub_q,
        mmseqs_bin=mmseqs_bin,
        tmp_dir=tmp_dir,
        min_fident=MAX_FIDENT_INTRA,
        evalue=evalue,
        max_seqs=max_seqs,
        sensitivity="7.5",
        threads=threads,
    )
    adj: Dict[str, Set[str]] = defaultdict(set)
    for qk, tk, _ in pairs:
        if qk != tk:
            if same_parent_fn is not None and same_parent_fn(qk, tk):
                # Same-parent short/long domain alternatives don't block each other here;
                # `match_excised_to_lengths` strictly enforces <=1 per parent acc.
                continue
            adj[qk].add(tk)
            adj[tk].add(qk)

    kept: List[str] = []
    kept_set: Set[str] = set()
    for k in ordered_keys:
        if any(nb in kept_set for nb in adj.get(k, ())):
            continue
        kept_set.add(k)
        kept.append(k)
    return kept


def collect_wave6_reserve_homolog_seqs(
    sprot_seqs: Dict[str, str],
    seq_to_accs: Dict[str, List[str]],
    clusters: Dict[str, List[str]],
    mem_to_rep: Dict[str, str],
) -> List[str]:
    """Collect homolog sequences of unused >=3-member Swiss-Prot clusters (after emitted W1-5.5 + 12k)
    so `Pre2021_InDist` and `Excised_Domains` preferentially avoid colliding (>=25% ID) with Wave-6
    homolog conditioning clusters."""
    emitted_accs: Set[str] = set()
    for nat_p in (NAT_STRATA_12K, NAT_EXCISED_3K, NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT):
        if not nat_p.exists():
            continue
        for hdr, seq in parse_fasta(nat_p):
            for a in seq_to_accs.get(seq, []):
                emitted_accs.add(_clean_acc(a))
            for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
                emitted_accs.add(_clean_acc(m))
    if PROTMAMBA_JSON.exists():
        for e in json.loads(PROTMAMBA_JSON.read_text(encoding="utf-8")):
            if e.get("cluster_id"):
                emitted_accs.add(_clean_acc(str(e["cluster_id"])))
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for pool in manifest.get("afdb_pools", {}).values():
        for e in pool:
            if e.get("acc"):
                emitted_accs.add(_clean_acc(str(e["acc"])))
    for fdir in WAVE_LOCKED_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            toks = extract_regex_tokens(fp, ["ctx", "pdb", "src"])
            for v in toks["ctx"] + toks["src"] + toks["pdb"]:
                emitted_accs.add(_clean_acc(v))

    emitted_reps = {mem_to_rep.get(a, a) for a in emitted_accs}
    for rep, mems in clusters.items():
        if rep in emitted_accs or any(m in emitted_accs for m in mems):
            emitted_reps.add(rep)

    w6_seqs: List[str] = []
    seen_s: Set[str] = set()
    for rep, mems in clusters.items():
        if rep in emitted_reps or len(mems) < 3:
            continue
        for hs in select_diverse_homologs(mems, sprot_seqs, max_homologs=10):
            if hs not in seen_s:
                seen_s.add(hs)
                w6_seqs.append(hs)
    return w6_seqs


def _extract_hard_tier(prio: object) -> int:
    """Extract outer hard-priority tier (0 = preferred/safe, 1+ = reserve/avoid) from priority_fn result."""
    if isinstance(prio, tuple) and prio:
        return int(prio[0])
    if isinstance(prio, int):
        return prio
    return 0


def match_prioritized_q_lengths(
    pool: Dict[str, str],
    pmf: Dict[int, float],
    target_n: int,
    seed: int,
    max_delta: int,
    priority_fn=None,
    used_reps: Optional[Set[str]] = None,
    mem_to_rep: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str]]:
    """Select up to `target_n` unique `(acc, seq)` entries matched to $Q(L)$ within `max_delta` aa.

    Hard-tier priority (`priority_fn(acc)[0]`, e.g., `0` for `csize <= 2` vs `1` for `csize >= 3`)
    is enforced OUTSIDE the `delta <= max_delta` length loop so `<=2`-member clusters are exhausted
    across `delta <= max_delta` BEFORE touching any `>=3`-member reserve cluster.
    """
    def _rep_of(acc: str) -> str:
        c_acc = _clean_acc(acc)
        return mem_to_rep.get(c_acc, c_acc) if mem_to_rep is not None else c_acc

    rng = random.Random(seed)
    by_tier_len: Dict[int, Dict[int, List[Tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for acc, seq in pool.items():
        if MIN_LEN <= len(seq) <= MAX_LEN:
            tier = _extract_hard_tier(priority_fn(acc)) if priority_fn is not None else 0
            by_tier_len[tier][len(seq)].append((acc, seq))

    sorted_tiers = sorted(by_tier_len.keys())
    for tier in sorted_tiers:
        for bkt in by_tier_len[tier].values():
            rng.shuffle(bkt)
            if priority_fn is not None:
                # Sort descending so lowest priority_fn value (best) sits at bkt[-1] for .pop()
                bkt.sort(key=lambda item: priority_fn(item[0]), reverse=True)

    t_lens = sample_target_lengths(pmf, target_n, seed=seed + 19)
    used: Set[str] = set()
    selected: List[Tuple[str, str]] = []

    for t_len in t_lens:
        picked: Optional[Tuple[str, str]] = None
        for tier in sorted_tiers:
            t_map = by_tier_len[tier]
            for delta in range(0, max_delta + 1):
                c_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(c_lens)
                for cl in c_lens:
                    bkt = t_map.get(cl, [])
                    while bkt:
                        acc, seq = bkt[-1]
                        if acc in used or (used_reps is not None and _rep_of(acc) in used_reps):
                            bkt.pop()
                            continue
                        picked = bkt.pop()
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is not None:
            used.add(picked[0])
            if used_reps is not None:
                used_reps.add(_rep_of(picked[0]))
            selected.append(picked)

    rng.shuffle(selected)
    return selected


def match_excised_q_lengths(
    cands: List[CandidateDomain],
    target_lengths: List[int],
    seed: int,
    max_delta: int,
    used_accs: Set[str],
    used_pdb4: Set[str],
    priority_fn=None,
    used_reps: Optional[Set[str]] = None,
    mem_to_rep: Optional[Dict[str, str]] = None,
) -> List[CandidateDomain]:
    """Select unique `CandidateDomain` entries matched to `target_lengths` on ESM-2 input length (`len(c.seq)`).

    Strictly enforces:
      - `<= 1` per parent accession, `sprot30` cluster rep, and 4-char PDB entry
      - Hard-tier priority (`priority_fn(c)[0]`) outside `delta <= max_delta`
      - Bounded length tolerance `|len(c.seq) - t_len| <= max_delta` (no unbounded fallback).
    """
    def _rep_of(acc: str) -> str:
        c_acc = _clean_acc(acc)
        return mem_to_rep.get(c_acc, c_acc) if mem_to_rep is not None else c_acc

    rng = random.Random(seed)
    shuffled = list(cands)
    rng.shuffle(shuffled)

    by_tier_len: Dict[int, Dict[int, List[CandidateDomain]]] = defaultdict(lambda: defaultdict(list))
    for c in shuffled:
        tier = _extract_hard_tier(priority_fn(c)) if priority_fn is not None else 0
        by_tier_len[tier][len(c.seq)].append(c)
    sorted_tiers = sorted(by_tier_len.keys())
    if priority_fn is not None:
        for tier in sorted_tiers:
            for bkt in by_tier_len[tier].values():
                bkt.sort(key=lambda c: priority_fn(c), reverse=True)

    used_ids: Set[str] = set()
    selected: List[CandidateDomain] = []

    # Match >=320 aa first so rarer long domain cassettes aren't consumed by nearby shorter draws
    hi_targets = [t for t in target_lengths if t >= 320]
    lo_targets = [t for t in target_lengths if t < 320]
    rng.shuffle(hi_targets)
    rng.shuffle(lo_targets)

    for t_len in hi_targets + lo_targets:
        picked: Optional[CandidateDomain] = None
        for tier in sorted_tiers:
            t_map = by_tier_len[tier]
            for delta in range(0, max_delta + 1):
                c_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(c_lens)
                for cl in c_lens:
                    bkt = t_map.get(cl, [])
                    while bkt:
                        cand = bkt.pop()
                        p4 = cand.pdb_chain.split("_", 1)[0].lower() if cand.pdb_chain else None
                        if (
                            cand.cand_id in used_ids
                            or cand.acc in used_accs
                            or (p4 and p4 in used_pdb4)
                            or (used_reps is not None and _rep_of(cand.acc) in used_reps)
                        ):
                            continue
                        picked = cand
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is not None:
            used_ids.add(picked.cand_id)
            used_accs.add(picked.acc)
            if used_reps is not None:
                used_reps.add(_rep_of(picked.acc))
            if picked.pdb_chain:
                used_pdb4.add(picked.pdb_chain.split("_", 1)[0].lower())
            selected.append(picked)

    rng.shuffle(selected)
    return selected


def load_foldcomp_afdb_accs() -> Set[str]:
    """Load all Swiss-Prot accessions present in the local Foldcomp AFDB v4 lookup index."""
    accs: Set[str] = set()
    if not FOLDCOMP_LOOKUP.is_file():
        return accs
    with open(FOLDCOMP_LOOKUP, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("AF-") and "-F1-" in parts[1]:
                accs.add(_clean_acc(parts[1][3:].split("-", 1)[0]))
    return accs


def load_aux_v1_indist_accs() -> Set[str]:
    """Load Pre2021_InDist accessions from `round2/natural_aux_hardmine_pool.fasta` for zero-net-new reuse."""
    accs: Set[str] = set()
    if not NAT_AUX_V1.is_file():
        return accs
    for hdr, _ in parse_fasta(NAT_AUX_V1):
        if "stratum=Pre2021_InDist" not in hdr:
            continue
        m = re.search(r"(?:^|\s)acc=(\S+)", hdr)
        if m:
            accs.add(_clean_acc(m.group(1)))
    return accs


def find_post2021_ge3_accs(
    mmseqs_bin: str,
    tmp_base: Path,
    threads: int,
) -> Set[str]:
    """Cluster `POST_RAW_FASTA` at <30%-ID to identify accessions in >=3-member clusters reserved for Wave-6."""
    if not POST_RAW_FASTA.is_file():
        return set()
    raw_seqs: Dict[str, str] = {}
    for hdr, seq in parse_fasta(POST_RAW_FASTA):
        h_low = hdr.lower()
        if "(fragment)" in h_low or "(fragments)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
            continue
        acc = _clean_acc(hdr.split()[0])
        if is_valid_synthetic_seq(seq) and acc not in raw_seqs:
            raw_seqs[acc] = seq
    if not raw_seqs:
        return set()
    c_dir = tmp_base / "post2021_clu30_sizes"
    c_dir.mkdir(parents=True, exist_ok=True)
    in_fa = c_dir / "post_raw.fa"
    clu_pre = c_dir / "clu"
    scr = c_dir / "scr"
    with open(in_fa, "w", encoding="utf-8") as fh:
        for acc, seq in raw_seqs.items():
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
    by_rep: Dict[str, List[str]] = defaultdict(list)
    with open(f"{clu_pre}_cluster.tsv", "r", encoding="utf-8") as cfh:
        for line in cfh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                by_rep[parts[0]].append(parts[1])
    ge3_accs: Set[str] = set()
    n_ge3_clu = 0
    for rep, mems in by_rep.items():
        if len(mems) >= 3:
            n_ge3_clu += 1
            ge3_accs.add(rep)
            ge3_accs.update(mems)
    print(f"[v26-aux-nat] Identified {n_ge3_clu:,} Post2021 >=3-member clusters ({len(ge3_accs):,} accs) to deprioritize for Wave-6.")
    return ge3_accs


def fetch_and_clean_long_darkmatter_v26(
    max_records: int,
    mmseqs_bin: str,
    tmp_base: Path,
    threads: int,
    forb_accs: Set[str],
    forb_reps: Set[str],
    mem_to_rep: Dict[str, str],
    seen_exact: Set[str],
    sprot_ref_seqs: Sequence[str],
    viral_ref_seqs: Sequence[str],
    post_ref_seqs: Sequence[str],
    dark_euk_frac: float = DEFAULT_DARK_EUK_FRAC,
    skip_fetch: bool = False,
) -> Tuple[Dict[str, str], Set[str], Set[str]]:
    """Fetch expanded strictly post-2022 taxonomy-controlled DarkMatter proteins (no Pfam/InterPro,
    uncharacterized, non-viral, out-of-ESM-2-UniRef) from UniProt across:
      1. Post-2022 environmental/MAG 250-500 aa (`Candidatus / uncultured / MAG / metagenome`)
      2. Post-2022 prokaryotic TrEMBL 250-500 aa (`taxonomy_id:2` Bacteria + `taxonomy_id:2157` Archaea)
      3. Post-2022 eukaryotic TrEMBL 50-249 aa & 250-500 aa (`taxonomy_id:2759`, when `dark_euk_frac > 0`)
    Cluster at <30%-ID and screen <25%-ID (`-s 7.5 -e 1e-2`) against Swiss-Prot + Viral + Post2021.
    Returns `(clean_map, env_accs_set, euk_accs_set)` so downstream selection enforces a length-invariant
    Eukaryota/Prokaryota ratio across `[50, 500]` aa while prioritizing environmental/MAG reps first.
    """
    env_post2022_query = (
        "(organism_name:Candidatus OR organism_name:uncultured OR organism_name:MAG OR organism_name:metagenome) "
        "AND (protein_name:Uncharacterized) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[250 TO 500]) AND (fragment:false) "
        "NOT (taxonomy_id:10239) NOT (database:pfam) NOT (database:interpro)"
    )
    bac_post2022_query = (
        "(protein_name:Uncharacterized) AND (reviewed:false) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[250 TO 500]) AND (fragment:false) AND (taxonomy_id:2) "
        "NOT (taxonomy_id:10239) NOT (database:pfam) NOT (database:interpro)"
    )
    arc_post2022_query = (
        "(protein_name:Uncharacterized) AND (reviewed:false) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[250 TO 500]) AND (fragment:false) AND (taxonomy_id:2157) "
        "NOT (taxonomy_id:10239) NOT (database:pfam) NOT (database:interpro)"
    )
    euk_50_249_query = (
        "(protein_name:Uncharacterized) AND (reviewed:false) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[50 TO 249]) AND (fragment:false) AND (taxonomy_id:2759) "
        "NOT (taxonomy_id:10239) NOT (database:pfam) NOT (database:interpro)"
    )
    euk_250_500_query = (
        "(protein_name:Uncharacterized) AND (reviewed:false) AND (date_created:[2022-01-01 TO *]) "
        "AND (length:[250 TO 500]) AND (fragment:false) AND (taxonomy_id:2759) "
        "NOT (taxonomy_id:10239) NOT (database:pfam) NOT (database:interpro)"
    )

    cand_raw: Dict[str, str] = {}
    env_accs: Set[str] = set()
    euk_accs: Set[str] = set()

    def _ingest_map(
        raw_map: Dict[str, str],
        *,
        min_l: int,
        max_l: int,
        is_env: bool,
        is_euk: bool,
    ) -> int:
        added = 0
        for raw_acc, seq in raw_map.items():
            acc = _clean_acc(raw_acc)
            if not (min_l <= len(seq) <= max_l) or not is_valid_synthetic_seq(seq):
                continue
            if acc in forb_accs or mem_to_rep.get(acc, acc) in forb_reps or seq in seen_exact:
                continue
            if acc in cand_raw:
                continue
            cand_raw[acc] = seq
            if is_env:
                env_accs.add(acc)
            if is_euk:
                euk_accs.add(acc)
            added += 1
        return added

    if not (skip_fetch and not DARK_LONG_FETCH_FASTA.is_file()):
        print("[v26-aux-nat] Loading/fetching 250-500 aa post-2022 environmental/MAG DarkMatter supplement...")
        raw_env = fetch_uniprot_paginated(
            env_post2022_query,
            DARK_LONG_FETCH_FASTA,
            max_records=15000,
            require_m_start=False,
        )
        n_env = _ingest_map(raw_env, min_l=250, max_l=MAX_LEN, is_env=True, is_euk=False)
        print(f"  Added {n_env:,} net-new 250-500 aa post-2022 environmental/MAG DarkMatter raw candidates.")

    bac_max = max(35000, int(round(max_records * 0.85)))
    if not (skip_fetch and not DARK_PROK_BAC_250_500_FASTA.is_file()):
        print(
            f"[v26-aux-nat] Loading/fetching 250-500 aa post-2022 Bacteria TrEMBL Uncharacterized "
            f"(no Pfam/InterPro, max={bac_max:,})..."
        )
        raw_bac = fetch_uniprot_paginated(
            bac_post2022_query,
            DARK_PROK_BAC_250_500_FASTA,
            max_records=bac_max,
            require_m_start=False,
        )
        n_bac = _ingest_map(raw_bac, min_l=250, max_l=MAX_LEN, is_env=False, is_euk=False)
        print(f"  Added {n_bac:,} net-new 250-500 aa post-2022 Bacteria DarkMatter raw candidates.")

    arc_max = 6000
    if not (skip_fetch and not DARK_PROK_ARC_250_500_FASTA.is_file()):
        print(
            f"[v26-aux-nat] Loading/fetching 250-500 aa post-2022 Archaea TrEMBL Uncharacterized "
            f"(no Pfam/InterPro, max={arc_max:,})..."
        )
        raw_arc = fetch_uniprot_paginated(
            arc_post2022_query,
            DARK_PROK_ARC_250_500_FASTA,
            max_records=arc_max,
            require_m_start=False,
        )
        n_arc = _ingest_map(raw_arc, min_l=250, max_l=MAX_LEN, is_env=False, is_euk=False)
        print(f"  Added {n_arc:,} net-new 250-500 aa post-2022 Archaea DarkMatter raw candidates.")

    if dark_euk_frac > 0.0:
        euk_each_max = max(15000, int(round(TARGET_DARK * dark_euk_frac * 6.0)))
        if not (skip_fetch and not DARK_EUK_50_249_FASTA.is_file()):
            print(
                f"[v26-aux-nat] Loading/fetching 50-249 aa post-2022 Eukaryota TrEMBL Uncharacterized "
                f"(no Pfam/InterPro, max={euk_each_max:,})..."
            )
            raw_euk_lo = fetch_uniprot_paginated(
                euk_50_249_query,
                DARK_EUK_50_249_FASTA,
                max_records=euk_each_max,
                require_m_start=False,
            )
            n_euk_lo = _ingest_map(raw_euk_lo, min_l=MIN_LEN, max_l=249, is_env=False, is_euk=True)
            print(f"  Added {n_euk_lo:,} net-new 50-249 aa post-2022 Eukaryota DarkMatter raw candidates.")

        if not (skip_fetch and not DARK_EUK_250_500_FASTA.is_file()):
            print(
                f"[v26-aux-nat] Loading/fetching 250-500 aa post-2022 Eukaryota TrEMBL Uncharacterized "
                f"(no Pfam/InterPro, max={euk_each_max:,})..."
            )
            raw_euk_hi = fetch_uniprot_paginated(
                euk_250_500_query,
                DARK_EUK_250_500_FASTA,
                max_records=euk_each_max,
                require_m_start=False,
            )
            n_euk_hi = _ingest_map(raw_euk_hi, min_l=250, max_l=MAX_LEN, is_env=False, is_euk=True)
            print(f"  Added {n_euk_hi:,} net-new 250-500 aa post-2022 Eukaryota DarkMatter raw candidates.")

    if not cand_raw:
        return {}, set(), set()

    # Cluster fetched DarkMatter supplements at <30%-ID, preferring env/MAG -> prokaryotic -> eukaryotic reps
    c_dir = tmp_base / "dark_long_clu30"
    c_dir.mkdir(parents=True, exist_ok=True)
    in_fa = c_dir / "dark_long.fa"
    clu_pre = c_dir / "clu"
    scr = c_dir / "scr"
    with open(in_fa, "w", encoding="utf-8") as fh:
        for acc, seq in cand_raw.items():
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
    by_clu: Dict[str, List[str]] = defaultdict(list)
    with open(f"{clu_pre}_cluster.tsv", "r", encoding="utf-8") as cfh:
        for line in cfh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in cand_raw:
                by_clu[parts[0]].append(parts[1])
    reps: Dict[str, str] = {}
    for rep_id, mems in by_clu.items():
        env_mems = [m for m in mems if m in env_accs]
        prok_mems = [m for m in mems if m not in euk_accs]
        if env_mems:
            chosen = env_mems[0]
        elif prok_mems:
            chosen = rep_id if (rep_id in cand_raw and rep_id not in euk_accs) else prok_mems[0]
        else:
            chosen = rep_id if rep_id in cand_raw else mems[0]
        if chosen not in reps:
            reps[chosen] = cand_raw[chosen]
    print(
        f"[v26-aux-nat] Clustered {len(cand_raw):,} fetched DarkMatter seqs -> "
        f"{len(reps):,} <30%-ID reps "
        f"(env/MAG={sum(1 for k in reps if k in env_accs):,}, "
        f"prok_TrEMBL={sum(1 for k in reps if k not in env_accs and k not in euk_accs):,}, "
        f"euk_TrEMBL={sum(1 for k in reps if k in euk_accs):,})."
    )

    # Screen <25%-ID against Swiss-Prot (one-way vs 430k DB for speed, matching build_natural_pool.py)
    # plus Viral & Post2021 (bidirectional)
    bad: Set[str] = set()
    for r_tag, r_seqs, is_bidir in (
        ("dark_long_vs_sprot", sprot_ref_seqs, False),
        ("dark_long_vs_viral", viral_ref_seqs, True),
        ("dark_long_vs_post21", post_ref_seqs, False),
    ):
        rem_r = {k: v for k, v in reps.items() if k not in bad}
        if not rem_r or not r_seqs:
            continue
        bad |= screen_bidirectional_lt25(
            rem_r,
            r_seqs,
            tag=r_tag,
            mmseqs_bin=mmseqs_bin,
            tmp_base=tmp_base,
            threads=threads,
            evalue="1e-2",
            max_seqs=1000,
            bidirectional=is_bidir,
        )
    clean_long = {k: v for k, v in reps.items() if k not in bad}
    clean_env = {k for k in clean_long if k in env_accs}
    clean_euk = {k for k in clean_long if k in euk_accs}
    print(
        f"[v26-aux-nat] Supplement DarkMatter reps surviving Swiss-Prot/Viral/Post2021 <25%-ID screen: "
        f"{len(clean_long):,} (env/MAG={len(clean_env):,}, "
        f"prok_TrEMBL={len(clean_long) - len(clean_env) - len(clean_euk):,}, euk_TrEMBL={len(clean_euk):,})"
    )
    return clean_long, clean_env, clean_euk


def fetch_and_extract_trembl_excised_domains_v26(
    max_records: int,
    forb_accs: Set[str],
    forb_reps: Set[str],
    mem_to_rep: Dict[str, str],
    seen_exact: Set[str],
    existing_accs: Set[str],
    seed: int = 2026277,
    skip_fetch: bool = False,
) -> Dict[str, CandidateDomain]:
    """Fetch & cache TrEMBL `>500 aa` proteins with curated `FT DOMAIN` annotations and excise
    valid `[50, 500]` aa wild-type domains using the exact `build_excised_domains_pool.py` criteria.
    """
    cache_path = TREMBL_FT_DOM_TSV_GZ
    complete_marker = cache_path.with_suffix(".complete")
    if not (cache_path.is_file() and cache_path.stat().st_size > 0 and complete_marker.is_file()):
        if skip_fetch:
            print("[v26-aux-nat] --skip-dark-fetch set and no cached TrEMBL FT DOMAIN TSV found; skipping TrEMBL domains.")
            return {}
        query = (
            "(reviewed:false) AND (ft_domain:*) AND (length:[501 TO 2000]) "
            "AND (fragment:false) NOT (taxonomy_id:10239)"
        )
        print(f"[v26-aux-nat] Streaming up to {max_records:,} TrEMBL >500aa FT DOMAIN entries from UniProt -> {cache_path.name}...")
        t0 = time.time()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = cache_path.with_suffix(".tsv.gz.tmp")
        kept_rows = 0
        stream_url = (
            "https://rest.uniprot.org/uniprotkb/stream?query="
            + urllib.parse.quote(query)
            + "&fields=accession,ft_domain,sequence&format=tsv&compressed=true"
        )
        stream_ok = False
        try:
            req = urllib.request.Request(stream_url, headers={"User-Agent": "pangram-bio-v26/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                with gzip.GzipFile(fileobj=resp) as gz_in, gzip.open(tmp_out, "wt", encoding="utf-8") as gz_out:
                    header_line = gz_in.readline().decode("utf-8", errors="replace").strip()
                    gz_out.write((header_line or "Entry\tDomain [FT]\tSequence") + "\n")
                    for raw_line in gz_in:
                        line = raw_line.decode("utf-8", errors="replace").rstrip("\n")
                        if not line:
                            continue
                        parts = line.split("\t")
                        if len(parts) < 3 or "DOMAIN " not in parts[1]:
                            continue
                        gz_out.write(line + "\n")
                        kept_rows += 1
                        if kept_rows % 10000 == 0:
                            print(f"    Streamed {kept_rows:,} TrEMBL >500aa FT DOMAIN entries ({time.time() - t0:.1f}s)")
                        if kept_rows >= max_records:
                            break
            stream_ok = kept_rows > 0
            print(f"  UniProt TrEMBL FT DOMAIN stream finished: kept {kept_rows:,} rows ({time.time() - t0:.1f}s)")
        except Exception as exc:
            print(f"  [warn] TrEMBL FT DOMAIN /stream interrupted ({exc}); falling back to cursor pagination...")

        if not stream_ok:
            kept_rows = 0
            url: Optional[str] = (
                "https://rest.uniprot.org/uniprotkb/search?query="
                + urllib.parse.quote(query)
                + "&fields=accession,ft_domain,sequence&format=tsv&size=500"
            )
            with gzip.open(tmp_out, "wt", encoding="utf-8") as gz_out:
                gz_out.write("Entry\tDomain [FT]\tSequence\n")
                while url and kept_rows < max_records:
                    req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio-v26/1.0"})
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        body = resp.read().decode("utf-8", errors="replace")
                        link_hdr = resp.headers.get("Link", "")
                    for line in body.splitlines()[1:]:
                        parts = line.split("\t")
                        if len(parts) < 3 or "DOMAIN " not in parts[1]:
                            continue
                        gz_out.write(line + "\n")
                        kept_rows += 1
                        if kept_rows >= max_records:
                            break
                    m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
                    url = m_next.group(1) if m_next else None
            print(f"  UniProt TrEMBL FT DOMAIN pagination finished: kept {kept_rows:,} rows ({time.time() - t0:.1f}s)")

        tmp_out.replace(cache_path)
        if kept_rows > 0:
            complete_marker.write_text(str(kept_rows), encoding="utf-8")

    rng = random.Random(seed)
    cands: Dict[str, CandidateDomain] = {}
    n_rows = 0
    with gzip.open(cache_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        col_idx = {name: i for i, name in enumerate(header)}
        i_acc = col_idx.get("Entry", 0)
        i_dom = col_idx.get("Domain [FT]", 1)
        i_seq = col_idx.get("Sequence", 2)
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(i_acc, i_dom, i_seq):
                continue
            n_rows += 1
            acc = _clean_acc(parts[i_acc])
            if (
                not acc
                or acc in forb_accs
                or acc in existing_accs
                or mem_to_rep.get(acc, acc) in forb_reps
            ):
                continue
            seq = parts[i_seq].strip().upper()
            parent_len = len(seq)
            if parent_len <= 500 or any(c not in CANONICAL_AA for c in seq):
                continue
            ft_dom = parts[i_dom].strip()
            raw_spans: List[Tuple[int, int]] = []
            for m in re.finditer(r"DOMAIN\s+(\d+)\.\.(\d+)", ft_dom):
                st, en = int(m.group(1)), int(m.group(2))
                if st >= 15 and en <= parent_len and st < en:
                    raw_spans.append((st, en))
            raw_spans.sort()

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
                if dom_seq in seen_exact or not passes_quality_and_strip_gate(dom_seq, normalize_construct_seq):
                    continue
                cd_obj = CandidateDomain(
                    cand_id=f"trdom__{acc}__{st}_{en}",
                    source="TrEMBL_Domain",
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

            if long_slices:
                pick_l = rng.choice(long_slices)
                cands[pick_l.cand_id] = pick_l
            if short_slices:
                pick_s = rng.choice(short_slices)
                cands[pick_s.cand_id] = pick_s

    print(
        f"[v26-aux-nat] Extracted {len(cands):,} TrEMBL_Domain (>500aa FT DOMAIN) candidates "
        f"from {n_rows:,} cached rows ({len({c.acc for c in cands.values()}):,} unique parents)."
    )
    return cands


def format_len_stats(lens: Sequence[int]) -> Tuple[float, float, float, float]:
    q1, med, q3 = statistics.quantiles(lens, n=4)
    return med, q1, q3, statistics.mean(lens)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--max-dark-long-raw",
        type=int,
        default=50000,
        help="Max raw 250-500 aa post-2022 prokaryotic TrEMBL DarkMatter proteins to fetch from UniProt (cached).",
    )
    ap.add_argument(
        "--dark-euk-frac",
        type=float,
        default=DEFAULT_DARK_EUK_FRAC,
        help="Target length-invariant Eukaryota fraction for DarkMatter_Metagenomic across [50, 500] aa (default 0.20).",
    )
    ap.add_argument(
        "--max-trembl-dom-raw",
        type=int,
        default=35000,
        help="Max raw >500 aa TrEMBL FT DOMAIN proteins to fetch from UniProt for Excised_Domains (cached).",
    )
    ap.add_argument(
        "--skip-dark-fetch",
        action="store_true",
        help="Skip live UniProt fetches if supplementary DarkMatter / TrEMBL caches are absent.",
    )
    ap.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Re-audit, prune any E-value boundary hits, re-verify, and write README for an existing OUT_FASTA.",
    )
    cli_args = ap.parse_args()

    t_start = time.time()
    tmp_base = Path(f"/tmp/v26_nat_build_{os.getpid()}")
    if tmp_base.exists():
        shutil.rmtree(tmp_base)
    tmp_base.mkdir(parents=True, exist_ok=True)

    try:
        mmseqs_bin = find_mmseqs_bin()
        threads = min(16, os.cpu_count() or 8)
        print(f"[v26-aux-nat] Using mmseqs: {mmseqs_bin} (threads={threads}, scratch={tmp_base})")

        required_inputs = (
            NAT_STRATA_12K,
            DARK_REPS_FASTA,
            POST_REPS_FASTA,
            VIRAL_REF_FASTA,
            SPROT_GZ,
            PDB_SEQRES_GZ,
            SIFTS_TSV_GZ,
            FT_DOM_TSV_GZ,
            CLUSTER_TSV,
            SPROT_FASTA,
            MANIFEST_JSON,
        )
        for req_p in required_inputs:
            if not req_p.exists():
                raise FileNotFoundError(f"Missing required read-only input: {req_p}")

        # 1. Load Swiss-Prot sequences, <30%-ID clusters, viral holdout, and full WT ORFs
        sprot_seqs, seq_to_accs = load_sprot_seqs(SPROT_FASTA)
        clusters, mem_to_rep = load_clusters(CLUSTER_TSV)
        for rep in list(clusters.keys()):
            mem_to_rep.setdefault(rep, rep)

        print("[v26-aux-nat] Scanning uniprot_sprot.fasta.gz (read-only) for viral/fragment exclusions & WT ORFs ...")
        sprot_excl_accs, _, _sprot_lengths, sprot_wt_seqs = parse_sprot_for_exclusion_and_refs(SPROT_GZ, set())
        viral_seqs_map = {h.split()[0]: s for h, s in parse_fasta(VIRAL_REF_FASTA)}
        viral_accs = {_clean_acc(k.replace("viral_", "")) for k in viral_seqs_map}

        forb_accs, forb_pdb4, forb_seqs, w1_w55_tmpl_accs_diag = collect_all_exclusions(
            seq_to_accs=seq_to_accs,
            sprot_wt_seqs=sprot_wt_seqs,
        )
        for vacc in viral_accs | sprot_excl_accs:
            _add_acc_variants(forb_accs, vacc)
        for vseq in viral_seqs_map.values():
            forb_seqs.add(vseq)

        # Propagate eval-holdout exclusions (natural_strata_12k + viral/fragment) across Swiss-Prot <30%-ID clusters
        forb_reps: Set[str] = {mem_to_rep[a] for a in forb_accs if a in mem_to_rep}
        for rep, mems in clusters.items():
            if rep in forb_accs or any(m in forb_accs for m in mems):
                forb_reps.add(rep)
        for rep in list(forb_reps):
            _add_acc_variants(forb_accs, rep)
            if rep in sprot_wt_seqs:
                forb_seqs.add(sprot_wt_seqs[rep])
            for m in clusters.get(rep, []):
                _add_acc_variants(forb_accs, m)
                if m in sprot_wt_seqs:
                    forb_seqs.add(sprot_wt_seqs[m])
                if m in sprot_seqs:
                    for sacc in seq_to_accs.get(sprot_seqs[m], []):
                        _add_acc_variants(forb_accs, sacc)
                        if sacc in mem_to_rep:
                            forb_reps.add(mem_to_rep[sacc])

        w1_w55_tmpl_reps_diag: Set[str] = {
            mem_to_rep.get(_clean_acc(a), _clean_acc(a)) for a in w1_w55_tmpl_accs_diag
        }

        print(
            f"[v26-aux-nat] Excluded eval holdouts: {len(forb_accs):,} accessions, {len(forb_reps):,} <30%-ID clusters, "
            f"{len(forb_pdb4):,} 4-char PDBs, {len(forb_seqs):,} exact sequences, {len(viral_seqs_map):,} viral refs "
            f"(W1-5.5 conditioning templates intentionally ALLOWED for matched-family natural coverage: "
            f"{len(w1_w55_tmpl_reps_diag):,} template clusters tracked for diagnostics)."
        )

        nat_12k_seqs = [s for _, s in parse_fasta(NAT_STRATA_12K)]
        viral_ref_seqs = list(viral_seqs_map.values())

        def _finalize_and_write(
            records: List[Tuple[str, str, str, str]],
            n_ind_matched_tmpl: int,
            n_dark_env_sel: int,
            n_long_dark_added: int,
            n_dark_euk_sel: int = 0,
        ) -> None:
            # Final iterative audit check on exact assembled records against eval holdouts + self <30%
            # (Use e=1.5e-2 on pass 1 to absorb target-DB shrinkage on rev pass, then loop at e=1e-2 until 0 hits.)
            for audit_pass in range(1, 5):
                audit_eval = "1.5e-2" if audit_pass == 1 else "1e-2"
                rec_q = {f"rec_{i}": r[3] for i, r in enumerate(records)}
                bad_rec_keys: Set[str] = set()

                for v_tag, v_refs in (
                    (f"audit_12k_p{audit_pass}", nat_12k_seqs),
                    (f"audit_viral_p{audit_pass}", viral_ref_seqs),
                ):
                    bad_rec_keys |= screen_bidirectional_lt25(
                        {k: v for k, v in rec_q.items() if k not in bad_rec_keys},
                        v_refs,
                        tag=v_tag,
                        mmseqs_bin=mmseqs_bin,
                        tmp_base=tmp_base,
                        threads=threads,
                        evalue=audit_eval,
                        max_seqs=1000,
                        bidirectional=True,
                    )

                rem_rec_q = {k: v for k, v in rec_q.items() if k not in bad_rec_keys}
                self_audit = mmseqs_search_pairs(
                    rem_rec_q,
                    rem_rec_q,
                    mmseqs_bin=mmseqs_bin,
                    tmp_dir=tmp_base / f"audit_self30_p{audit_pass}",
                    min_fident=MAX_FIDENT_INTRA,
                    evalue=audit_eval,
                    max_seqs=1000,
                    sensitivity="7.5",
                    threads=threads,
                )
                for qk, tk, _ in self_audit:
                    if qk != tk and qk not in bad_rec_keys and tk not in bad_rec_keys:
                        bad_rec_keys.add(tk)

                if bad_rec_keys:
                    print(
                        f"[audit pass {audit_pass}] Pruned {len(bad_rec_keys)} residual boundary sequences "
                        f"(e={audit_eval}; {len(records) - len(bad_rec_keys):,} remain)."
                    )
                    records = [r for i, r in enumerate(records) if f"rec_{i}" not in bad_rec_keys]
                else:
                    print(f"[audit pass {audit_pass}] Converged with 0 residual hits ({len(records):,} records).")
                    break

            # Strict Python invariant checks prior to writing
            assert 21000 <= len(records) <= 38000, f"Total records {len(records)} outside [21000, 38000]"
            seen_final_seqs: Set[str] = set()
            seen_final_accs: Set[str] = set()
            seen_final_reps: Set[str] = set()
            for st_name, acc, meta_s, seq in records:
                assert st_name in CANONICAL_STRATA, f"Invalid stratum {st_name}"
                assert is_valid_synthetic_seq(seq), f"Failed is_valid_synthetic_seq for {acc}"
                assert seq not in forb_seqs, f"Forbidden exact seq leaked for {acc}"
                assert seq not in seen_final_seqs, f"Duplicate sequence for {acc}"
                seen_final_seqs.add(seq)
                c_acc = _clean_acc(acc)
                assert c_acc not in forb_accs, f"Forbidden acc leaked: {c_acc}"
                assert c_acc not in seen_final_accs, f"Duplicate acc across pool: {c_acc}"
                seen_final_accs.add(c_acc)
                rep = mem_to_rep.get(c_acc, c_acc)
                assert rep not in forb_reps, f"Forbidden <30% cluster leaked: {rep}"
                assert rep not in seen_final_reps, f"Duplicate <30% cluster across pool: {rep}"
                seen_final_reps.add(rep)
                if st_name == "Excised_Domains":
                    assert normalize_construct_seq(seq) == seq, f"Excised domain failed strip-invariance: {acc}"

            # 7. Write `round2/natural_aux_hardmine_v26.fasta`
            with open(OUT_FASTA, "w", encoding="utf-8") as fh:
                for idx, (_st_name, _acc, meta_s, seq) in enumerate(records, 1):
                    fh.write(f">AuxNatV26_{idx:05d} {meta_s} len={len(seq)}\n{seq}\n")

            # 8. Verify exact parser compatibility (`load_aux_natural_mining_pool` & `extract_stratum`)
            from grand_pooled_benchmark import extract_stratum
            from train_pertoken_detector import load_aux_natural_mining_pool

            parsed_back = parse_fasta(OUT_FASTA)
            assert len(parsed_back) == len(records)
            extracted_strata = Counter(extract_stratum(h) for h, _ in parsed_back)
            assert set(extracted_strata.keys()) == set(CANONICAL_STRATA), (
                f"Unexpected stratum keys from extract_stratum: {dict(extracted_strata)}"
            )

            loaded_pools = load_aux_natural_mining_pool(OUT_FASTA, cap_per_stratum=20000, extra_seen=nat_12k_seqs)
            assert set(loaded_pools.keys()) == set(CANONICAL_STRATA), (
                f"Unexpected keys from load_aux_natural_mining_pool: {list(loaded_pools.keys())}"
            )
            assert sum(len(p.seqs) for p in loaded_pools.values()) == len(records), (
                "Mismatch between written FASTA count and load_aux_natural_mining_pool count!"
            )

            # Final post-write BIDIRECTIONAL MMseqs2 verification directly on `OUT_FASTA` vs eval holdouts
            out_q = {h.split()[0]: s for h, s in parsed_back}
            hits_vs_12k_final = screen_bidirectional_lt25(
                out_q,
                nat_12k_seqs,
                tag="verify_12k",
                mmseqs_bin=mmseqs_bin,
                tmp_base=tmp_base,
                threads=threads,
                evalue="1e-2",
                max_seqs=1000,
                bidirectional=True,
            )
            hits_vs_viral_final = screen_bidirectional_lt25(
                out_q,
                viral_ref_seqs,
                tag="verify_viral",
                mmseqs_bin=mmseqs_bin,
                tmp_base=tmp_base,
                threads=threads,
                evalue="1e-2",
                max_seqs=1000,
                bidirectional=True,
            )
            hits_self_final = [
                (q, t, f)
                for q, t, f in mmseqs_search_pairs(
                    out_q,
                    out_q,
                    mmseqs_bin=mmseqs_bin,
                    tmp_dir=tmp_base / "verify_out_self",
                    min_fident=MAX_FIDENT_INTRA,
                    evalue="1e-2",
                    max_seqs=1000,
                    sensitivity="7.5",
                    threads=threads,
                )
                if q != t
            ]
            assert len(hits_vs_12k_final) == 0, f"Found {len(hits_vs_12k_final)} >=25%-ID hits vs 12k!"
            assert len(hits_vs_viral_final) == 0, f"Found {len(hits_vs_viral_final)} >=25%-ID hits vs viral!"
            assert len(hits_self_final) == 0, f"Found {len(hits_self_final)} >=30%-ID internal pairs!"

            # Compute per-stratum statistics & write README
            lens_by_st: Dict[str, List[int]] = defaultdict(list)
            exc_sources = Counter()
            for h, s in parsed_back:
                st = extract_stratum(h)
                lens_by_st[st].append(len(s))
                if st == "Excised_Domains":
                    m_src = re.search(r"\bsource=(\S+)", h)
                    if m_src:
                        exc_sources[m_src.group(1)] += 1

            all_lens = [len(s) for _, s in parsed_back]
            tot_med, tot_q1, tot_q3, tot_mean = format_len_stats(all_lens)
            q_ref_med = statistics.median([len(s) for s in nat_12k_seqs])

            print(f"\n[SUCCESS] Wrote {OUT_FASTA} ({len(records):,} sequences in {time.time() - t_start:.1f}s; ref 12k median={q_ref_med:.1f} aa):")
            table_rows: List[str] = []
            for st in ("DarkMatter_Metagenomic", "Pre2021_InDist", "Post2021_Temporal", "Excised_Domains"):
                st_lens = lens_by_st[st]
                med, q1, q3, mn = format_len_stats(st_lens)
                if abs(med - q_ref_med) > 25.0:
                    print(f"  [WARN] {st} median ({med:.1f} aa) differs from 12k Q(L) median ({q_ref_med:.1f} aa) by >25 aa!")
                extra_note = ""
                if st == "Excised_Domains":
                    extra_note = (
                        f" (`PDB_Crystal={exc_sources['PDB_Crystal']:,}`, "
                        f"`UniProt_Domain={exc_sources['UniProt_Domain']:,}`, "
                        f"`TrEMBL_Domain={exc_sources['TrEMBL_Domain']:,}`, bounded `|dL|<={EXCISED_MAX_DELTA}`)"
                    )
                elif st == "DarkMatter_Metagenomic":
                    n_dark_prok_tr = max(0, len(st_lens) - n_dark_env_sel - n_dark_euk_sel)
                    extra_note = (
                        f" (bounded $Q(L)$ match `$|\\Delta L| \\le {DARK_MAX_DELTA}$` aa, "
                        f"env/MAG={n_dark_env_sel:,}, prok-TrEMBL={n_dark_prok_tr:,}, euk-TrEMBL={n_dark_euk_sel:,})"
                    )
                print(
                    f"  - {st:<24}: n={len(st_lens):>6,}, median={med:5.1f}, "
                    f"IQR=({q1:5.1f}, {q3:5.1f}), mean={mn:5.1f}{extra_note}"
                )
                table_rows.append(
                    f"| `{st}` | `{len(st_lens):,}` | `{med:.1f}` | `{q1:.1f} – {q3:.1f}` (`{q3 - q1:.1f}`) | `{mn:.1f}` |"
                )

            readme_lines = [
                "# v2.6 4-Stratum Disjoint Auxiliary Natural Hard-Mining Pool (`round2/natural_aux_hardmine_v26.fasta`)",
                "",
                "Built deterministically by `round2/build_aux_natural_pool_v26.py` from cached inputs in",
                "`round2/.natural_build/`, leaving `round2/natural_strata_12k.fasta`, `round2/build_aux_natural_pool.py`,",
                "and `round2/natural_aux_hardmine_pool.fasta` (`v2.2`–`v2.5`) completely untouched.",
                "",
                "## Motivation & Matched-Family Design (`v2.5` -> `v2.6`)",
                "In `v2.5` (`round2/train_lora_detector_v2_5_report.txt`), raw `lora_r32_qkv_ffn` (14.66M LoRA params)",
                "overfit the natural right tail (`Nat q99 = +5.60`), and even after WiSE-FT (`alpha=0.5`),",
                "`DarkMatter_Metagenomic` lagged (`CB@1%Dark = 38.7%`, `Dark@InD1% = 1.50%`) because auxiliary",
                "hard-negative mining only covered `4,500` `Pre2021_InDist` + `4,500` `DarkMatter_Metagenomic`",
                "sequences (`0` `Post2021_Temporal`, `0` `Excised_Domains`).",
                "",
                f"`natural_aux_hardmine_v26.fasta` expands the auxiliary natural pool to **`{len(records):,}`**",
                "sequences across **all 4 benchmark natural strata** (strictly `<25%-ID` disjoint from all evaluation",
                "holdouts: `natural_strata_12k.fasta` and `sprot_viral_holdout_ref.fasta`). Conditioning templates/homologs",
                "from Waves 1–6 are **intentionally allowed** to share protein families with `natural_aux_hardmine_v26.fasta`",
                "so the detector cannot exploit a protein-family shortcut between synthetic templates and training naturals",
                f"(`{n_ind_matched_tmpl:,}` `Pre2021_InDist` sequences share `<30%`-ID Swiss-Prot families with W1–5.5 templates).",
                "",
                "## Stratum Counts & Length Statistics (`[50, 500]` aa)",
                "",
                "| Stratum | Count | Median Length (aa) | IQR (`Q25 – Q75`) | Mean Length (aa) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                *table_rows,
                f"| **Total (`All 4 Strata`)** | **`{len(records):,}`** | **`{tot_med:.1f}`** | **`{tot_q1:.1f} – {tot_q3:.1f}` (`{tot_q3 - tot_q1:.1f}`)** | **`{tot_mean:.1f}`** |",
                "",
                f"- **`Excised_Domains` sub-source breakdown:** `{exc_sources['PDB_Crystal']:,}` `PDB_Crystal` (wild-type-verified SIFTS + `pdb_seqres` excised constructs, `<= 1` per 4-char PDB entry & parent ORF, `start >= 12`, `len <= parent_len - 25`) + `{exc_sources['UniProt_Domain']:,}` `UniProt_Domain` (`>500` aa Swiss-Prot `FT DOMAIN`) + `{exc_sources['TrEMBL_Domain']:,}` `TrEMBL_Domain` (`>500` aa TrEMBL `FT DOMAIN`, `start >= 15`, `len <= parent_len - 25`, `<= 1` per parent ORF).",
                f"- **`DarkMatter_Metagenomic` $Q(L)$ coverage (`100%` post-2022, length-invariant Euk/Prok split):** Combined existing post-2022 environmental/MAG reps with `{n_long_dark_added:,}` net-new `<25%`-ID-cleaned post-2022 DarkMatter supplement reps (`date_created:[2022-01-01 TO *]`, `NOT pfam NOT interpro`, explicitly partitioned into Prokaryota [`env/MAG` + `taxonomy_id:2/2157`] and Eukaryota [`taxonomy_id:2759`] and matched independently to $Q(L)$ within `$|\\Delta L| \\le {DARK_MAX_DELTA}$` aa), achieving `{len(lens_by_st['DarkMatter_Metagenomic']):,}` clean sequences (`Prokaryota={len(lens_by_st['DarkMatter_Metagenomic']) - n_dark_euk_sel:,}` [`env/MAG={n_dark_env_sel:,}`, `prok-TrEMBL={max(0, len(lens_by_st['DarkMatter_Metagenomic']) - n_dark_env_sel - n_dark_euk_sel):,}`], `Eukaryota={n_dark_euk_sel:,}`, `{100.0 * n_dark_euk_sel / max(1, len(lens_by_st['DarkMatter_Metagenomic'])):.1f}%` Euk / `{100.0 * (len(lens_by_st['DarkMatter_Metagenomic']) - n_dark_euk_sel) / max(1, len(lens_by_st['DarkMatter_Metagenomic'])):.1f}%` Prok).",
                "",
                "## FASTA Header Format & Parser Compatibility",
                "- Monomer strata (`Pre2021_InDist`, `DarkMatter_Metagenomic`, `Post2021_Temporal`):",
                "  `>AuxNatV26_00001 stratum=<StratumName> acc=<ACC> len=<L>`",
                "- `Excised_Domains` stratum:",
                "  `>AuxNatV26_00002 stratum=Excised_Domains source=<PDB_Crystal|UniProt_Domain|TrEMBL_Domain> acc=<ACC> [pdb=<PDB_CHAIN>] span=<S>..<E> parent_len=<PL> len=<L>`",
                "- Verified 100% compatible with `grand_pooled_benchmark.extract_stratum` and `train_pertoken_detector.load_aux_natural_mining_pool(..., cap_per_stratum=20000)` (`0` `'Natural_All'` / `'other'` / `'unknown'` keys).",
                "",
                "## Strict Zero-Leakage & MMseqs2 Verification Results",
                "- **Sequence quality & strip-invariance:** `100%` (`" + f"{len(records):,}/{len(records):,}" + "`) pass `common.is_valid_synthetic_seq` (`50 <= L <= 500`, canonical 20 AAs, `entropy >= 2.85`, `max_run <= 9`, `max_single_aa_frac <= 0.35`); `100%` of `Excised_Domains` pass `construct_normalizer.normalize_construct_seq(seq) == seq`.",
                "- **Zero accession / `<30%` Swiss-Prot cluster / PDB4 / parent ORF / exact-sequence overlap** against `natural_strata_12k.fasta` and `sprot_viral_holdout_ref.fasta`, plus zero exact-sequence overlap against all emitted synthetic FASTAs across Waves 1–5.5.",
                "- **Post-write MMseqs2 `-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 1000` verification (`OUT_FASTA` audited directly):**",
                f"  - vs `natural_strata_12k.fasta` (12,000 benchmark naturals, undiluted, bidirectional): **`{len(hits_vs_12k_final)}` hits at `fident >= 0.25`**",
                f"  - vs `sprot_viral_holdout_ref.fasta` (17,932 viral/phage/capsid seqs, undiluted, bidirectional): **`{len(hits_vs_viral_final)}` hits at `fident >= 0.25`**",
                f"  - Self-vs-self across all `{len(records):,}` sequences (`query != target`): **`{len(hits_self_final)}` pairs at `fident >= 0.30`** (`0` duplicate sequences, `0` shared parent accessions or `<30%` clusters).",
                "",
                "## Reproduction Command",
                "```bash",
                "/home/iodide/projects/pangram-bio/.venv/bin/python /home/iodide/projects/pangram-bio/round2/build_aux_natural_pool_v26.py",
                "```",
                "",
            ]
            OUT_README.write_text("\n".join(readme_lines), encoding="utf-8")
            print(f"[write] {OUT_README}")

        if cli_args.finalize_existing:
            if not OUT_FASTA.is_file():
                raise FileNotFoundError(f"--finalize-existing requested but {OUT_FASTA} does not exist")
            from grand_pooled_benchmark import extract_stratum as _ext_st

            existing_records: List[Tuple[str, str, str, str]] = []
            base_dark_set: Set[str] = {_clean_acc(h.split()[0]) for h, _ in parse_fasta(DARK_REPS_FASTA)}
            dark_env_set: Set[str] = set(base_dark_set)
            if DARK_LONG_FETCH_FASTA.is_file():
                dark_env_set |= {_clean_acc(h.split()[0]) for h, _ in parse_fasta(DARK_LONG_FETCH_FASTA)}
            for hdr, seq in parse_fasta(OUT_FASTA):
                st_name = _ext_st(hdr)
                m_acc = re.search(r"\bacc=(\S+)", hdr)
                acc = m_acc.group(1) if m_acc else hdr.split()[0]
                parts_hdr = hdr.split(None, 1)
                meta_raw = parts_hdr[1] if len(parts_hdr) > 1 else f"stratum={st_name} acc={acc}"
                meta_clean = re.sub(r"\s+len=\d+\s*$", "", meta_raw).strip()
                existing_records.append((st_name, acc, meta_clean, seq))
            n_ind_m = sum(
                1
                for st_n, acc, _, _ in existing_records
                if st_n == "Pre2021_InDist"
                and mem_to_rep.get(_clean_acc(acc), _clean_acc(acc)) in w1_w55_tmpl_reps_diag
            )
            n_dark_e = sum(
                1
                for st_n, acc, _, _ in existing_records
                if st_n == "DarkMatter_Metagenomic" and _clean_acc(acc) in dark_env_set
            )
            n_long_d = sum(
                1
                for st_n, acc, _, _ in existing_records
                if st_n == "DarkMatter_Metagenomic" and _clean_acc(acc) not in base_dark_set
            )
            dark_euk_set: Set[str] = set()
            for _ep in (DARK_EUK_50_249_FASTA, DARK_EUK_250_500_FASTA):
                if _ep.is_file():
                    dark_euk_set |= {_clean_acc(h.split()[0]) for h, _ in parse_fasta(_ep)}
            n_dark_euk_ex = sum(
                1
                for st_n, acc, _, _ in existing_records
                if st_n == "DarkMatter_Metagenomic" and _clean_acc(acc) in dark_euk_set
            )
            print(f"[finalize-existing] Loaded {len(existing_records):,} records from {OUT_FASTA} for convergence audit.")
            _finalize_and_write(existing_records, n_ind_m, n_dark_e, n_long_d, n_dark_euk_ex)
            return

        # 2. Gather initial candidates across all 4 strata
        seen_exact: Set[str] = set(forb_seqs)

        cand_post: Dict[str, str] = {}
        for hdr, seq in parse_fasta(POST_REPS_FASTA):
            acc = _clean_acc(hdr.split()[0])
            h_low = hdr.lower()
            if "(fragment)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            if acc in forb_accs or mem_to_rep.get(acc, acc) in forb_reps:
                continue
            if seq in seen_exact or not is_valid_synthetic_seq(seq):
                continue
            seen_exact.add(seq)
            cand_post[acc] = seq

        # Pre2021_InDist: draw from ALL non-viral Swiss-Prot <30%-ID cluster reps (not just template-stripped cache)
        # so aux naturals cover the same Swiss-Prot fold/family space as synthetic conditioning templates!
        cand_indist: Dict[str, str] = {}
        for rep in sorted(clusters.keys()):
            if rep in forb_accs or rep in forb_reps or rep in cand_post:
                continue
            seq = sprot_seqs.get(rep)
            if not seq or seq in seen_exact or not is_valid_synthetic_seq(seq):
                continue
            seen_exact.add(seq)
            cand_indist[rep] = seq

        dark_euk_frac = float(cli_args.dark_euk_frac)
        if not (0.0 <= dark_euk_frac <= 1.0):
            raise ValueError(f"--dark-euk-frac must lie in [0.0, 1.0], got {dark_euk_frac}")

        cand_dark: Dict[str, str] = {}
        dark_env_priority_accs: Set[str] = set()
        dark_euk_accs: Set[str] = set()
        for hdr, seq in parse_fasta(DARK_REPS_FASTA):
            acc = _clean_acc(hdr.split()[0])
            if acc in forb_accs or acc in cand_post or acc in cand_indist or mem_to_rep.get(acc, acc) in forb_reps:
                continue
            if seq in seen_exact or not is_valid_synthetic_seq(seq):
                continue
            seen_exact.add(seq)
            cand_dark[acc] = seq
            dark_env_priority_accs.add(acc)

        long_dark_cands, long_dark_env_accs, long_dark_euk_accs = fetch_and_clean_long_darkmatter_v26(
            max_records=int(cli_args.max_dark_long_raw),
            mmseqs_bin=mmseqs_bin,
            tmp_base=tmp_base,
            threads=threads,
            forb_accs=forb_accs | set(cand_post.keys()) | set(cand_indist.keys()) | set(cand_dark.keys()),
            forb_reps=forb_reps,
            mem_to_rep=mem_to_rep,
            seen_exact=seen_exact,
            sprot_ref_seqs=list(sprot_seqs.values()),
            viral_ref_seqs=list(viral_seqs_map.values()),
            post_ref_seqs=list(cand_post.values()),
            dark_euk_frac=dark_euk_frac,
            skip_fetch=bool(cli_args.skip_dark_fetch),
        )
        n_long_dark_added = 0
        for acc, seq in long_dark_cands.items():
            if acc not in cand_dark and seq not in seen_exact:
                seen_exact.add(seq)
                cand_dark[acc] = seq
                if acc in long_dark_env_accs:
                    dark_env_priority_accs.add(acc)
                if acc in long_dark_euk_accs:
                    dark_euk_accs.add(acc)
                n_long_dark_added += 1
        print(
            f"[v26-aux-nat] Combined DarkMatter candidates: {len(cand_dark):,} "
            f"(+{n_long_dark_added:,} fresh supplement reps; env/MAG={len(dark_env_priority_accs):,}, "
            f"prok_TrEMBL={len(cand_dark) - len(dark_env_priority_accs) - len(dark_euk_accs):,}, "
            f"euk_TrEMBL={len(dark_euk_accs):,}; "
            f"total L>300 = {sum(1 for s in cand_dark.values() if len(s) > 300):,})"
        )

        print("[v26-aux-nat] Gathering Excised_Domains candidates from SIFTS + PDB SEQRES + Swiss-Prot & TrEMBL FT DOMAIN ...")
        forb_for_excised = set(forb_accs) | set(cand_post.keys()) | {f"{p}_A" for p in forb_pdb4}
        for p4 in forb_pdb4:
            forb_for_excised.add(p4)
        pdb_cands_map, uniprot_dom_cands_map, exc_funnel = gather_candidates_from_sifts_and_ft_domains(
            sifts_tsv_gz=SIFTS_TSV_GZ,
            ft_dom_tsv_gz=FT_DOM_TSV_GZ,
            pdb_seqres_gz=PDB_SEQRES_GZ,
            sprot_wt_seqs=sprot_wt_seqs,
            forbidden_accs=forb_for_excised,
            forbidden_reps=forb_reps,
            acc_to_rep=mem_to_rep,
            normalize_fn=normalize_construct_seq,
            seed=2026267,
        )
        cand_excised: Dict[str, CandidateDomain] = {}
        existing_exc_accs: Set[str] = set()
        for acc_p, cd in pdb_cands_map.items():
            p4 = cd.pdb_chain.split("_", 1)[0].lower() if cd.pdb_chain else ""
            if p4 in forb_pdb4 or cd.seq in seen_exact:
                continue
            if normalize_construct_seq(cd.seq) != cd.seq or not is_valid_synthetic_seq(cd.seq):
                continue
            cand_excised[cd.cand_id] = cd
            existing_exc_accs.add(cd.acc)
        for cid, cd in uniprot_dom_cands_map.items():
            if cd.acc in pdb_cands_map or cd.seq in seen_exact:
                continue
            if normalize_construct_seq(cd.seq) != cd.seq or not is_valid_synthetic_seq(cd.seq):
                continue
            cand_excised[cid] = cd
            existing_exc_accs.add(cd.acc)

        trembl_dom_cands = fetch_and_extract_trembl_excised_domains_v26(
            max_records=int(cli_args.max_trembl_dom_raw),
            forb_accs=forb_for_excised,
            forb_reps=forb_reps,
            mem_to_rep=mem_to_rep,
            seen_exact=seen_exact,
            existing_accs=existing_exc_accs,
            seed=2026277,
            skip_fetch=bool(cli_args.skip_dark_fetch),
        )
        for cid, cd in trembl_dom_cands.items():
            if cid not in cand_excised and cd.seq not in seen_exact:
                cand_excised[cid] = cd

        print(
            f"[v26-aux-nat] Initial valid disjoint candidates:\n"
            f"  Post2021_Temporal      = {len(cand_post):,}\n"
            f"  Pre2021_InDist         = {len(cand_indist):,}\n"
            f"  DarkMatter_Metagenomic = {len(cand_dark):,}\n"
            f"  Excised_Domains        = {len(cand_excised):,} "
            f"(PDB_Crystal={sum(1 for c in cand_excised.values() if c.source == 'PDB_Crystal'):,}, "
            f"UniProt_Domain={sum(1 for c in cand_excised.values() if c.source == 'UniProt_Domain'):,}, "
            f"TrEMBL_Domain={sum(1 for c in cand_excised.values() if c.source == 'TrEMBL_Domain'):,})"
        )

        # 3. Strict undiluted bidirectional <25%-ID MMseqs2 screens (`-s 7.5 -e 1e-2`) against EVAL holdouts ONLY
        combined_q: Dict[str, str] = {}
        for acc, s in cand_post.items():
            combined_q[f"pst:{acc}"] = s
        for acc, s in cand_indist.items():
            combined_q[f"ind:{acc}"] = s
        for acc, s in cand_dark.items():
            combined_q[f"drk:{acc}"] = s
        for cid, cd in cand_excised.items():
            combined_q[f"exc:{cid}"] = cd.seq

        nat_12k_seqs = [s for _, s in parse_fasta(NAT_STRATA_12K)]
        viral_ref_seqs = list(viral_seqs_map.values())

        dropped_keys: Set[str] = set()
        for ref_tag, ref_list in (
            ("nat_strata_12k", nat_12k_seqs),
            ("viral_holdout", viral_ref_seqs),
        ):
            rem_q = {k: v for k, v in combined_q.items() if k not in dropped_keys}
            dropped_keys |= screen_bidirectional_lt25(
                rem_q,
                ref_list,
                tag=ref_tag,
                mmseqs_bin=mmseqs_bin,
                tmp_base=tmp_base,
                threads=threads,
                evalue="1e-2",
                max_seqs=1000,
                bidirectional=True,
            )

        surv_post = {acc: s for acc, s in cand_post.items() if f"pst:{acc}" not in dropped_keys}
        surv_indist = {acc: s for acc, s in cand_indist.items() if f"ind:{acc}" not in dropped_keys}
        surv_dark = {acc: s for acc, s in cand_dark.items() if f"drk:{acc}" not in dropped_keys}
        surv_excised = {cid: cd for cid, cd in cand_excised.items() if f"exc:{cid}" not in dropped_keys}

        print(
            f"[v26-aux-nat] Surviving strict <25%-ID vs eval holdouts (12k + viral):\n"
            f"  Post2021_Temporal      = {len(surv_post):,}\n"
            f"  Pre2021_InDist         = {len(surv_indist):,}\n"
            f"  DarkMatter_Metagenomic = {len(surv_dark):,}\n"
            f"  Excised_Domains        = {len(surv_excised):,}"
        )

        aux_v1_indist_accs = load_aux_v1_indist_accs()
        manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}

        selected_seqs_so_far: List[str] = []
        used_accs_global: Set[str] = set()
        used_reps_global: Set[str] = set()
        used_pdb4_global: Set[str] = set(forb_pdb4)

        def _mark_acc_used(acc: str) -> None:
            c = _clean_acc(acc)
            used_accs_global.add(c)
            rep = mem_to_rep.get(c, c)
            used_reps_global.add(rep)
            for m in clusters.get(rep, []):
                used_accs_global.add(m)

        # 5A. Select Stratum 1: Post2021_Temporal
        post_ordered = sorted(surv_post.keys())
        post_keys_dedup = greedy_dedup_lt30(
            post_ordered,
            surv_post,
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "dedup_post",
            threads=threads,
            evalue="1e-2",
            max_seqs=1000,
        )
        clean_post = {k: surv_post[k] for k in post_keys_dedup}
        sel_post = match_prioritized_q_lengths(
            clean_post,
            pmf=pmf,
            target_n=TARGET_POST2021,
            seed=2026801,
            max_delta=POST2021_MAX_DELTA,
            used_reps=used_reps_global,
            mem_to_rep=mem_to_rep,
        )
        if not (2000 <= len(sel_post) <= 5500):
            raise RuntimeError(f"Post2021_Temporal count {len(sel_post)} outside expected [2000, 5500].")
        for acc, seq in sel_post:
            _mark_acc_used(acc)
            selected_seqs_so_far.append(seq)
        print(
            f"[select] Post2021_Temporal: {len(sel_post):,} selected "
            f"(from {len(clean_post):,} <30%-ID reps)"
        )

        # 5B. Select Stratum 2: Excised_Domains (selected BEFORE Pre2021_InDist so Swiss-Prot PDB_Crystal
        #     and UniProt_Domain get first priority, supplemented cleanly by TrEMBL_Domain to hit 3,000!)
        selected_seqs_set = set(selected_seqs_so_far)
        exc_elig: Dict[str, CandidateDomain] = {}
        for cid, cd in surv_excised.items():
            rep = mem_to_rep.get(cd.acc, cd.acc)
            p4 = cd.pdb_chain.split("_", 1)[0].lower() if cd.pdb_chain else None
            if cd.acc in used_accs_global or rep in used_reps_global:
                continue
            if p4 and p4 in used_pdb4_global:
                continue
            if cd.seq in selected_seqs_set:
                continue
            exc_elig[cid] = cd

        exc_seq_map = {cid: cd.seq for cid, cd in exc_elig.items()}
        cross_exc = mmseqs_search_pairs(
            exc_seq_map,
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_exc_fwd",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_exc_drop = {qk for qk, _, _ in cross_exc}
        cross_exc_rev = mmseqs_search_pairs(
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            {k: v for k, v in exc_seq_map.items() if k not in cross_exc_drop},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_exc_rev",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_exc_drop |= {tk for _, tk, _ in cross_exc_rev}
        exc_elig = {cid: cd for cid, cd in exc_elig.items() if cid not in cross_exc_drop}

        exc_fa = tmp_base / "exc_surv.fasta"
        with open(exc_fa, "w", encoding="utf-8") as efh:
            for cid, cd in exc_elig.items():
                efh.write(f">{cid}\n{cd.seq}\n")
        clu_pref = tmp_base / "exc_clu30"
        clu_scr = tmp_base / "exc_clu_scr"
        clu_scr.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                mmseqs_bin,
                "easy-cluster",
                str(exc_fa),
                str(clu_pref),
                str(clu_scr),
                "--min-seq-id",
                "0.3",
                "-c",
                "0.8",
                "--cov-mode",
                "0",
                "--threads",
                str(threads),
                "-v",
                "0",
            ],
            check=True,
        )
        exc_clusters: Dict[str, List[str]] = defaultdict(list)
        with open(f"{clu_pref}_cluster.tsv", "r", encoding="utf-8") as cfh:
            for line in cfh:
                r_id, m_id = line.rstrip("\n").split("\t")[:2]
                exc_clusters[r_id].append(m_id)

        def _exc_source_rank(cd: CandidateDomain) -> int:
            if cd.source == "PDB_Crystal":
                return 0
            if cd.source == "UniProt_Domain":
                return 1
            return 2  # TrEMBL_Domain

        def _exc_cand_priority(cd: CandidateDomain) -> Tuple[int, int]:
            # Prefer Swiss-Prot PDB_Crystal / UniProt_Domain over TrEMBL_Domain within max_delta
            return (0 if cd.source in ("PDB_Crystal", "UniProt_Domain") else 1, _exc_source_rank(cd))

        prelim_exc: Dict[str, CandidateDomain] = {}
        seen_acc_bkt: Set[Tuple[str, str]] = set()
        for r_id, m_ids in exc_clusters.items():
            c_list = [exc_elig[r_id]] + [exc_elig[m] for m in m_ids if m != r_id]
            c_list.sort(key=lambda c: (_exc_source_rank(c), c.cand_id))
            pdb_first = [c for c in c_list if c.source == "PDB_Crystal" and (c.acc, "any") not in seen_acc_bkt]
            if pdb_first:
                ch = pdb_first[0]
                seen_acc_bkt.update({(ch.acc, "any"), (ch.acc, "short"), (ch.acc, "long")})
                prelim_exc[ch.cand_id] = ch
            else:
                for c in c_list:
                    bkt = "long" if len(c.seq) >= 320 else "short"
                    if (c.acc, "any") not in seen_acc_bkt and (c.acc, bkt) not in seen_acc_bkt:
                        seen_acc_bkt.add((c.acc, bkt))
                        prelim_exc[c.cand_id] = c
                        break

        ordered_prelim_ids = sorted(
            prelim_exc.keys(),
            key=lambda cid: (
                _exc_source_rank(prelim_exc[cid]),
                0 if len(prelim_exc[cid].seq) >= 320 else 1,
                cid,
            ),
        )
        dedup_exc_ids = greedy_dedup_lt30(
            ordered_prelim_ids,
            {cid: prelim_exc[cid].seq for cid in ordered_prelim_ids},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "dedup_exc_self",
            threads=threads,
            same_parent_fn=lambda a, b: prelim_exc[a].acc == prelim_exc[b].acc,
            evalue="1e-2",
            max_seqs=1000,
        )
        clean_exc_list = [prelim_exc[cid] for cid in dedup_exc_ids]
        clean_pdb = [c for c in clean_exc_list if c.source == "PDB_Crystal"]
        clean_dom = [c for c in clean_exc_list if c.source != "PDB_Crystal"]
        clean_dom_accs = {c.acc for c in clean_dom}

        n_half_exc = TARGET_EXCISED // 2
        n_pdb = min(n_half_exc, len(clean_pdb))
        n_dom = min(TARGET_EXCISED - n_half_exc, len(clean_dom_accs))
        shortfall_exc = TARGET_EXCISED - (n_pdb + n_dom)
        if shortfall_exc > 0:
            add_p = min(shortfall_exc, max(0, len(clean_pdb) - n_pdb))
            n_pdb += add_p
            shortfall_exc -= add_p
            add_d = min(shortfall_exc, max(0, len(clean_dom_accs) - n_dom))
            n_dom += add_d
            shortfall_exc -= add_d
        if n_pdb + n_dom < 2000:
            raise RuntimeError(
                f"Insufficient clean Excised_Domains reps ({n_pdb + n_dom} < 2000): "
                f"PDB_Crystal={len(clean_pdb)}, Domain_accs={len(clean_dom_accs)}"
            )

        targets_pdb = sample_target_lengths(pmf, n_pdb, seed=2026811)
        targets_dom = sample_target_lengths(pmf, n_dom, seed=2026812)
        sel_pdb = match_excised_q_lengths(
            clean_pdb,
            targets_pdb,
            seed=2026821,
            max_delta=EXCISED_MAX_DELTA,
            used_accs=used_accs_global,
            used_pdb4=used_pdb4_global,
            priority_fn=_exc_cand_priority,
            used_reps=used_reps_global,
            mem_to_rep=mem_to_rep,
        )
        sel_dom = match_excised_q_lengths(
            clean_dom,
            targets_dom,
            seed=2026822,
            max_delta=EXCISED_MAX_DELTA,
            used_accs=used_accs_global,
            used_pdb4=used_pdb4_global,
            priority_fn=_exc_cand_priority,
            used_reps=used_reps_global,
            mem_to_rep=mem_to_rep,
        )
        sel_excised = sel_pdb + sel_dom
        if len(sel_excised) < 2000:
            raise RuntimeError(f"Excised_Domains matched {len(sel_excised)} < 2000")
        for cd in sel_excised:
            _mark_acc_used(cd.acc)
            selected_seqs_so_far.append(cd.seq)

        exc_sel_counts = Counter(c.source for c in sel_excised)
        print(
            f"[select] Excised_Domains: {len(sel_excised):,} selected "
            f"(PDB_Crystal={exc_sel_counts['PDB_Crystal']:,}, "
            f"UniProt_Domain={exc_sel_counts['UniProt_Domain']:,}, "
            f"TrEMBL_Domain={exc_sel_counts['TrEMBL_Domain']:,}; "
            f"clean pool PDB={len(clean_pdb):,}, Dom_accs={len(clean_dom_accs):,})"
        )

        # 5C. Select Stratum 3: Pre2021_InDist (full Swiss-Prot fold/family space, including natural
        #     counterparts of W1-5.5 conditioning template families; strictly <25%-ID vs 12k & viral)
        def _indist_priority(acc: str) -> Tuple[int, int]:
            c_acc = _clean_acc(acc)
            # Soft preference to retain clean aux_v1 Pre2021 reps for continuity, no hard exclusion of template families
            v1_reuse = 0 if c_acc in aux_v1_indist_accs else 1
            return (0, v1_reuse)

        ind_elig = {
            acc: s
            for acc, s in surv_indist.items()
            if acc not in used_accs_global and mem_to_rep.get(acc, acc) not in used_reps_global
        }
        cross_ind = mmseqs_search_pairs(
            ind_elig,
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_ind_fwd",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_ind_drop = {qk for qk, _, _ in cross_ind}
        cross_ind_rev = mmseqs_search_pairs(
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            {k: v for k, v in ind_elig.items() if k not in cross_ind_drop},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_ind_rev",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_ind_drop |= {tk for _, tk, _ in cross_ind_rev}
        ind_elig = {k: v for k, v in ind_elig.items() if k not in cross_ind_drop}

        ind_ordered = sorted(ind_elig.keys(), key=lambda a: (_indist_priority(a), a))
        ind_keys_dedup = greedy_dedup_lt30(
            ind_ordered,
            ind_elig,
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "dedup_indist",
            threads=threads,
            evalue="1e-2",
            max_seqs=1000,
        )
        clean_indist = {k: ind_elig[k] for k in ind_keys_dedup}
        sel_indist = match_prioritized_q_lengths(
            clean_indist,
            pmf=pmf,
            target_n=TARGET_PRE2021,
            seed=2026802,
            max_delta=25,
            priority_fn=_indist_priority,
            used_reps=used_reps_global,
            mem_to_rep=mem_to_rep,
        )
        if len(sel_indist) < 5500:
            raise RuntimeError(f"Pre2021_InDist shortfall: {len(sel_indist)}/5500 (target={TARGET_PRE2021})")
        for acc, seq in sel_indist:
            _mark_acc_used(acc)
            selected_seqs_so_far.append(seq)
        n_ind_matched_tmpl = sum(
            1 for acc, _ in sel_indist if mem_to_rep.get(_clean_acc(acc), _clean_acc(acc)) in w1_w55_tmpl_reps_diag
        )
        print(
            f"[select] Pre2021_InDist: {len(sel_indist):,} selected "
            f"(from {len(clean_indist):,} <30%-ID reps; matched-family with W1-5.5 templates={n_ind_matched_tmpl:,})"
        )

        # 5D. Select Stratum 4: DarkMatter_Metagenomic with length-invariant Euk/Prok split across [50, 500] aa
        #     (prioritizing environmental/MAG -> prokaryotic TrEMBL -> eukaryotic TrEMBL in joint <30%-ID dedup,
        #     then matching Prokaryota and Eukaryota independently against Q(L)!)
        def _dark_priority(acc: str) -> Tuple[int, int]:
            c_acc = _clean_acc(acc)
            if c_acc in dark_env_priority_accs:
                return (0, 0)
            if c_acc not in dark_euk_accs:
                return (1, 0)
            return (2, 0)

        dark_elig = {
            acc: s
            for acc, s in surv_dark.items()
            if acc not in used_accs_global and mem_to_rep.get(acc, acc) not in used_reps_global
        }
        cross_drk = mmseqs_search_pairs(
            dark_elig,
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_drk_fwd",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_drk_drop = {qk for qk, _, _ in cross_drk}
        cross_drk_rev = mmseqs_search_pairs(
            {f"s{i}": s for i, s in enumerate(selected_seqs_so_far, 1)},
            {k: v for k, v in dark_elig.items() if k not in cross_drk_drop},
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "cross_drk_rev",
            min_fident=MAX_FIDENT_INTRA,
            evalue="1e-2",
            max_seqs=1000,
            threads=threads,
        )
        cross_drk_drop |= {tk for _, tk, _ in cross_drk_rev}
        dark_elig = {k: v for k, v in dark_elig.items() if k not in cross_drk_drop}

        dark_ordered = sorted(dark_elig.keys(), key=lambda a: (_dark_priority(a), a))
        dark_keys_dedup = greedy_dedup_lt30(
            dark_ordered,
            dark_elig,
            mmseqs_bin=mmseqs_bin,
            tmp_dir=tmp_base / "dedup_dark",
            threads=threads,
            evalue="1e-2",
            max_seqs=1000,
        )
        clean_dark = {k: dark_elig[k] for k in dark_keys_dedup}
        clean_dark_prok = {k: v for k, v in clean_dark.items() if _clean_acc(k) not in dark_euk_accs}
        clean_dark_euk = {k: v for k, v in clean_dark.items() if _clean_acc(k) in dark_euk_accs}

        target_dark_euk = int(round(TARGET_DARK * dark_euk_frac))
        target_dark_prok = TARGET_DARK - target_dark_euk

        sel_dark_prok: List[Tuple[str, str]] = []
        if target_dark_prok > 0:
            sel_dark_prok = match_prioritized_q_lengths(
                clean_dark_prok,
                pmf=pmf,
                target_n=target_dark_prok,
                seed=2026803,
                max_delta=DARK_MAX_DELTA,
                priority_fn=_dark_priority,
                used_reps=used_reps_global,
                mem_to_rep=mem_to_rep,
            )

        sel_dark_euk: List[Tuple[str, str]] = []
        if target_dark_euk > 0:
            sel_dark_euk = match_prioritized_q_lengths(
                clean_dark_euk,
                pmf=pmf,
                target_n=target_dark_euk,
                seed=2026804,
                max_delta=DARK_MAX_DELTA,
                priority_fn=None,
                used_reps=used_reps_global,
                mem_to_rep=mem_to_rep,
            )

        sel_dark = sel_dark_prok + sel_dark_euk
        if len(sel_dark) < 8500:
            raise RuntimeError(f"DarkMatter_Metagenomic clean pool unexpectedly small: {len(sel_dark)}")
        for acc, seq in sel_dark:
            _mark_acc_used(acc)
            selected_seqs_so_far.append(seq)
        n_dark_env_sel = sum(1 for acc, _ in sel_dark if _clean_acc(acc) in dark_env_priority_accs)
        n_dark_euk_sel = len(sel_dark_euk)
        n_dark_prok_tr_sel = len(sel_dark_prok) - n_dark_env_sel
        print(
            f"[select] DarkMatter_Metagenomic: {len(sel_dark):,} selected "
            f"(strict bounded-Q(L) delta<={DARK_MAX_DELTA}aa from {len(clean_dark):,} <30%-ID reps; "
            f"Prok={len(sel_dark_prok):,} [env/MAG={n_dark_env_sel:,}, prok-TrEMBL={n_dark_prok_tr_sel:,}], "
            f"Euk={n_dark_euk_sel:,} [{100.0 * n_dark_euk_sel / max(1, len(sel_dark)):.1f}%])"
        )
        for lo_b, hi_b in ((50, 250), (250, 350), (350, 450), (450, 501)):
            np_b = sum(1 for _, s in sel_dark_prok if lo_b <= len(s) < hi_b)
            ne_b = sum(1 for _, s in sel_dark_euk if lo_b <= len(s) < hi_b)
            tot_b = np_b + ne_b
            print(
                f"  [DarkMatter {lo_b:>3}-{hi_b - 1:<3}aa] Prok={np_b:>4,} ({100.0 * np_b / max(1, tot_b):4.1f}%), "
                f"Euk={ne_b:>4,} ({100.0 * ne_b / max(1, tot_b):4.1f}%)"
            )

        # 6. Assemble all records & run final end-to-end MMseqs2 verification BEFORE writing
        records: List[Tuple[str, str, str, str]] = []
        for acc, seq in sel_post:
            records.append(("Post2021_Temporal", acc, f"stratum=Post2021_Temporal acc={acc}", seq))
        for acc, seq in sel_indist:
            records.append(("Pre2021_InDist", acc, f"stratum=Pre2021_InDist acc={acc}", seq))
        for acc, seq in sel_dark:
            records.append(("DarkMatter_Metagenomic", acc, f"stratum=DarkMatter_Metagenomic acc={acc}", seq))
        for cd in sel_excised:
            records.append(("Excised_Domains", cd.acc, cd.to_meta(), cd.seq))

        rng_out = random.Random(2026899)
        rng_out.shuffle(records)

        _finalize_and_write(records, n_ind_matched_tmpl, n_dark_env_sel, n_long_dark_added, n_dark_euk_sel)

    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)


if __name__ == "__main__":
    main()
