#!/usr/bin/env python3
"""Build a strictly disjoint, <25%-ID auxiliary natural negative pool for hard-negative mining.

Constructs `round2/natural_aux_hardmine_pool.fasta` (9,000 Q(L)-matched natural proteins:
4,500 `Pre2021_InDist` + 4,500 `DarkMatter_Metagenomic`) + provenance `round2/README_aux_natural_pool.md`.

Zero-leakage guarantees:
  1. Zero accession, `<30%`-ID Swiss-Prot cluster (`sprot30_cluster.tsv`), or exact-sequence overlap with:
     - `natural_strata_12k.fasta`, `natural_strata_9k.fasta`, `natural_strata_combined.fasta`, `Natural_SwissProt_Disjoint.fasta`,
     - `manifest.json`, `protmamba_clusters.json`, `inputs_cache/wave5/*.json`, `inputs_cache/wave55/*.json`,
     - all emitted synthetic FASTAs across Waves 1-5 (`sequences*/*.fasta`).
  2. Strict `<25%` MMseqs2 sequence identity (`easy-search -s 7.5 -e 1e-2 --max-seqs 1000`, `fident < 0.25`)
     directly against `natural_strata_12k.fasta` (undiluted) AND against all Wave 1-5.5 conditioning templates.
  3. Passes `is_valid_synthetic_seq` (`50 <= L <= 500`, canonical AAs, `entropy >= 2.85`, `max_run <= 9`,
     `max_single_aa_frac <= 0.35`) and matches continuous monomer length distribution $Q(L)$.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))

from common import (  # noqa: E402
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
    SPROT_FASTA,
    WAVE5_DIR,
    extract_regex_tokens,
    find_mmseqs_bin,
    load_clusters,
    load_sprot_seqs,
)

WAVE55_DIR = INPUTS_CACHE / "wave55"
NAT_STRATA_12K = ROUND2_DIR / "natural_strata_12k.fasta"
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"

INDIST_REPS_FASTA = NAT_BUILD_DIR / "clean_reps_Pre2021_InDist_vs_Templates_Viral_n35772_r11993128_s6.0.fasta"
DARK_REPS_FASTA = NAT_BUILD_DIR / "clean_reps_DarkMatter_Metagenomic_NonViral_n33168_r129746111_s6.0.fasta"

OUT_FASTA = ROUND2_DIR / "natural_aux_hardmine_pool.fasta"
OUT_README = ROUND2_DIR / "README_aux_natural_pool.md"

TARGET_PER_STRATUM = 4500
MAX_FIDENT = 0.25

WAVE_ALL_FASTA_DIRS = [
    REPO_ROOT / "sequences",
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4",
    REPO_ROOT / "sequences_wave4_filtered",
    REPO_ROOT / "sequences_wave5",
    REPO_ROOT / "sequences_wave5_filtered",
    ROUND2_DIR / "sequences_pilot",
]


def collect_forbidden_accs_and_seqs(seq_to_accs: Dict[str, List[str]]) -> Tuple[Set[str], Set[str], List[str]]:
    """Return `(forbidden_accs, forbidden_exact_seqs, template_seqs_for_mmseqs)`."""
    forbidden_accs: Set[str] = set()
    forbidden_seqs: Set[str] = set()
    template_seqs: List[str] = []
    seen_tmpl: Set[str] = set()

    def _add_tmpl(s: str) -> None:
        if s and s not in seen_tmpl:
            seen_tmpl.add(s)
            template_seqs.append(s)

    for nat_p in (NAT_STRATA_12K, NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT):
        if not nat_p.exists():
            continue
        for hdr, seq in parse_fasta(nat_p):
            forbidden_seqs.add(seq)
            for acc in seq_to_accs.get(seq, []):
                forbidden_accs.add(acc)
            for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
                forbidden_accs.add(m)
            for tok in hdr.split():
                if "|" in tok:
                    for part in tok.split("|"):
                        if part:
                            forbidden_accs.add(part)

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for pool in manifest.get("afdb_pools", {}).values():
        for e in pool:
            acc = str(e.get("acc") or "")
            if acc:
                forbidden_accs.add(acc)
            nseq = str(e.get("native_seq") or "")
            if nseq:
                forbidden_seqs.add(nseq)
                _add_tmpl(nseq)
                for sacc in seq_to_accs.get(nseq, []):
                    forbidden_accs.add(sacc)

    json_files: List[Path] = []
    if PROTMAMBA_JSON.exists():
        json_files.append(PROTMAMBA_JSON)
    for wdir in (WAVE5_DIR, WAVE55_DIR):
        if wdir.exists():
            json_files.extend(sorted(wdir.glob("*.json")))

    for jf in json_files:
        for e in json.loads(jf.read_text(encoding="utf-8")):
            cid = str(e.get("cluster_id") or e.get("acc") or "")
            if cid:
                forbidden_accs.add(cid)
            if "homologs" in e:
                for hseq in e["homologs"]:
                    forbidden_seqs.add(hseq)
                    _add_tmpl(hseq)
                    for sacc in seq_to_accs.get(hseq, []):
                        forbidden_accs.add(sacc)
            if "native_seq" in e:
                nseq = str(e["native_seq"])
                forbidden_seqs.add(nseq)
                _add_tmpl(nseq)
                for sacc in seq_to_accs.get(nseq, []):
                    forbidden_accs.add(sacc)

    for fdir in WAVE_ALL_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            toks = extract_regex_tokens(fp, ["ctx", "pdb", "src"])
            for val in toks["ctx"] + toks["src"]:
                forbidden_accs.add(val)
            for val in toks["pdb"]:
                forbidden_accs.add(val)
                if val.startswith("AF-"):
                    forbidden_accs.add(val[3:])
            for _, seq in parse_fasta(fp):
                forbidden_seqs.add(seq)
                for sacc in seq_to_accs.get(seq, []):
                    forbidden_accs.add(sacc)

    return forbidden_accs, forbidden_seqs, template_seqs


def mmseqs_drop_hits(
    queries: Dict[str, str],
    targets: Sequence[str],
    mmseqs_bin: str,
    tmp_root: Path,
    max_fident: float = MAX_FIDENT,
    threads: int = 16,
) -> Set[str]:
    """Return query keys that have ANY alignment with `fident >= max_fident` (`-s 7.5 -e 1e-2`)."""
    if not queries or not targets:
        return set()
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    q_fa = tmp_root / "queries.fasta"
    t_fa = tmp_root / "targets.fasta"
    hits_tsv = tmp_root / "hits.tsv"
    scr = tmp_root / "scratch"
    scr.mkdir(parents=True, exist_ok=True)

    qid_to_key: Dict[str, str] = {}
    try:
        with open(q_fa, "w", encoding="utf-8") as qfh:
            for i, (k, seq) in enumerate(queries.items(), 1):
                qid = f"q{i}"
                qid_to_key[qid] = k
                qfh.write(f">{qid}\n{seq}\n")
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
            str(hits_tsv),
            str(scr),
            "-s",
            "7.5",
            "-e",
            "1e-2",
            "--max-seqs",
            "1000",
            "--format-output",
            "query,target,fident",
            "--threads",
            str(threads),
            "-v",
            "0",
        ]
        subprocess.run(cmd, check=True)
        flagged: Set[str] = set()
        if hits_tsv.exists():
            with open(hits_tsv, "r", encoding="utf-8") as rfh:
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
        return flagged
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def match_q_lengths(
    pool: Dict[str, str],
    pmf: Dict[int, float],
    target_n: int,
    seed: int,
) -> List[Tuple[str, str]]:
    """Select `target_n` unique `(acc, seq)` entries matched to $Q(L)$."""
    by_len: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for acc, seq in pool.items():
        if MIN_LEN <= len(seq) <= MAX_LEN:
            by_len[len(seq)].append((acc, seq))
    rng = random.Random(seed)
    for bkt in by_len.values():
        rng.shuffle(bkt)

    t_lens = sample_target_lengths(pmf, target_n, seed=seed + 19)
    used: Set[str] = set()
    selected: List[Tuple[str, str]] = []
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1

    for t_len in t_lens:
        picked: Optional[Tuple[str, str]] = None
        for delta in range(0, max_delta):
            c_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(c_lens)
            for cl in c_lens:
                bkt = by_len.get(cl, [])
                while bkt:
                    acc, seq = bkt[-1]
                    if acc in used:
                        bkt.pop()
                        continue
                    picked = bkt.pop()
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is None:
            raise RuntimeError(f"Exhausted clean auxiliary natural pool ({len(selected)}/{target_n}).")
        used.add(picked[0])
        selected.append(picked)

    rng.shuffle(selected)
    return selected


def main() -> None:
    mmseqs_bin = find_mmseqs_bin()
    threads = min(16, os.cpu_count() or 8)
    print(f"[aux-nat] Using mmseqs: {mmseqs_bin} (threads={threads})")

    for req_p in (INDIST_REPS_FASTA, DARK_REPS_FASTA, NAT_STRATA_12K):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required input file: {req_p}")

    sprot_seqs, seq_to_accs = load_sprot_seqs(SPROT_FASTA)
    clusters, mem_to_rep = load_clusters(CLUSTER_TSV)
    forb_accs, forb_seqs, tmpl_seqs = collect_forbidden_accs_and_seqs(seq_to_accs)

    forb_reps: Set[str] = {mem_to_rep[a] for a in forb_accs if a in mem_to_rep}
    for rep, mems in clusters.items():
        if rep in forb_accs or any(m in forb_accs for m in mems):
            forb_reps.add(rep)
    print(
        f"[aux-nat] Excluded {len(forb_accs):,} accessions, {len(forb_reps):,} <30%-ID clusters, "
        f"{len(forb_seqs):,} exact sequences, and {len(tmpl_seqs):,} template sequences."
    )

    cand_indist: Dict[str, str] = {}
    seen_seqs = set(forb_seqs)
    for hdr, seq in parse_fasta(INDIST_REPS_FASTA):
        acc = hdr.split()[0]
        if acc in forb_accs or mem_to_rep.get(acc, acc) in forb_reps:
            continue
        if seq in seen_seqs or not is_valid_synthetic_seq(seq):
            continue
        seen_seqs.add(seq)
        cand_indist[acc] = seq

    cand_dark: Dict[str, str] = {}
    for hdr, seq in parse_fasta(DARK_REPS_FASTA):
        acc = hdr.split()[0]
        if acc in forb_accs or seq in seen_seqs or not is_valid_synthetic_seq(seq):
            continue
        seen_seqs.add(seq)
        cand_dark[acc] = seq

    print(
        f"[aux-nat] Initial valid disjoint candidates: "
        f"Pre2021_InDist={len(cand_indist):,}, DarkMatter_Metagenomic={len(cand_dark):,}"
    )

    combined_q: Dict[str, str] = {}
    for acc, s in cand_indist.items():
        combined_q[f"ind:{acc}"] = s
    for acc, s in cand_dark.items():
        combined_q[f"drk:{acc}"] = s

    nat_12k_seqs = [s for _, s in parse_fasta(NAT_STRATA_12K)]
    hits_12k = mmseqs_drop_hits(
        combined_q,
        nat_12k_seqs,
        mmseqs_bin=mmseqs_bin,
        tmp_root=NAT_BUILD_DIR / "_tmp_aux_vs_12k",
        max_fident=MAX_FIDENT,
        threads=threads,
    )
    print(f"[aux-nat] Dropped {len(hits_12k):,} candidates with >=25% ID to natural_strata_12k.fasta")

    rem_q = {k: v for k, v in combined_q.items() if k not in hits_12k}
    extra_nat_seqs: List[str] = list(tmpl_seqs)
    for nf in (NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT):
        if nf.exists():
            extra_nat_seqs.extend(s for _, s in parse_fasta(nf))
    hits_tmpl = mmseqs_drop_hits(
        rem_q,
        extra_nat_seqs,
        mmseqs_bin=mmseqs_bin,
        tmp_root=NAT_BUILD_DIR / "_tmp_aux_vs_tmpl",
        max_fident=MAX_FIDENT,
        threads=threads,
    )
    print(f"[aux-nat] Dropped {len(hits_tmpl):,} candidates with >=25% ID to Wave 1-5.5 templates / extra naturals")

    all_hits = hits_12k | hits_tmpl
    clean_indist = {acc: s for acc, s in cand_indist.items() if f"ind:{acc}" not in all_hits}
    clean_dark = {acc: s for acc, s in cand_dark.items() if f"drk:{acc}" not in all_hits}

    # Ensure <25% cross-stratum identity between clean_dark and clean_indist as well
    cross_hits = mmseqs_drop_hits(
        {f"drk:{acc}": s for acc, s in clean_dark.items()},
        list(clean_indist.values()),
        mmseqs_bin=mmseqs_bin,
        tmp_root=NAT_BUILD_DIR / "_tmp_aux_cross",
        max_fident=MAX_FIDENT,
        threads=threads,
    )
    if cross_hits:
        clean_dark = {acc: s for acc, s in clean_dark.items() if f"drk:{acc}" not in cross_hits}
        print(f"[aux-nat] Dropped {len(cross_hits):,} cross-stratum >=25%-ID overlaps.")

    print(
        f"[aux-nat] Clean <25%-ID pool surviving: "
        f"Pre2021_InDist={len(clean_indist):,}, DarkMatter_Metagenomic={len(clean_dark):,}"
    )

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}

    n_ind = min(TARGET_PER_STRATUM, len(clean_indist))
    n_drk = min(TARGET_PER_STRATUM, len(clean_dark))
    n_each = min(n_ind, n_drk)
    if n_each < 2500:
        raise RuntimeError(f"Insufficient clean auxiliary naturals per stratum: {n_each}")

    sel_ind = match_q_lengths(clean_indist, pmf, n_each, seed=2026701)
    sel_drk = match_q_lengths(clean_dark, pmf, n_each, seed=2026702)

    records: List[Tuple[str, str, str]] = (
        [("Pre2021_InDist", acc, seq) for acc, seq in sel_ind]
        + [("DarkMatter_Metagenomic", acc, seq) for acc, seq in sel_drk]
    )
    rng_out = random.Random(2026703)
    rng_out.shuffle(records)

    with open(OUT_FASTA, "w", encoding="utf-8") as fh:
        for idx, (st_name, acc, seq) in enumerate(records, 1):
            fh.write(f">AuxNat_{idx:04d} stratum={st_name} acc={acc} len={len(seq)}\n{seq}\n")

    ind_lens = [len(s) for _, s in sel_ind]
    drk_lens = [len(s) for _, s in sel_drk]
    print(
        f"[write] {OUT_FASTA.name}: {len(records):,} total sequences "
        f"(Pre2021_InDist={len(sel_ind):,} med_len={statistics.median(ind_lens):.1f}, "
        f"DarkMatter_Metagenomic={len(sel_drk):,} med_len={statistics.median(drk_lens):.1f})"
    )

    readme_lines = [
        "# Auxiliary Disjoint Natural Hard-Mining Pool (`round2/natural_aux_hardmine_pool.fasta`)",
        "",
        "Built deterministically by `round2/build_aux_natural_pool.py` from unused `<30%`-ID cluster",
        "representatives in `round2/.natural_build/`.",
        "",
        "## Purpose",
        "Provides strictly out-of-benchmark natural negatives for the `v2.2` **Pos-Only vs. Pos+Neg**",
        "hard-mining comparison (`v22_mined_{scr,wrm}` vs. `v22_posneg_{scr,wrm}`) in `round2/train_pertoken_detector.py`,",
        "covering the two highest-scoring natural strata (`Pre2021_InDist` and `DarkMatter_Metagenomic`) while",
        "keeping `natural_strata_12k.fasta` 100% untouched for fold-local preprocessing and OOF 1% FPR evaluation.",
        "",
        "## Zero-Leakage & Quality Guarantees",
        f"- **Strata (`{len(records):,}` total):** `{len(sel_ind):,}` `Pre2021_InDist` (median length `{statistics.median(ind_lens):.1f}` aa) + `{len(sel_drk):,}` `DarkMatter_Metagenomic` (median length `{statistics.median(drk_lens):.1f}` aa), matched to $Q(L)$ over `[50, 500]` aa.",
        "- **Quality filter:** 100% pass `common.is_valid_synthetic_seq` (`entropy >= 2.85`, `max_run <= 9`, `max_single_aa_frac <= 0.35`).",
        "- **Strict `<25%` MMseqs2 sequence identity (`-s 7.5 -e 1e-2 --max-seqs 1000`):** Zero hits at `fident >= 0.25` against `natural_strata_12k.fasta` (all 12,000 benchmark naturals across all 4 strata, undiluted), `natural_strata_9k.fasta`, `natural_strata_combined.fasta`, `Natural_SwissProt_Disjoint.fasta`, and all Wave 1–5.5 conditioning templates (`manifest.json`, `protmamba_clusters.json`, `inputs_cache/wave5/*.json`, `inputs_cache/wave55/*.json`).",
        "- **Artifact-guarded mining band in `train_pertoken_detector.py`:** Mined strictly from `[thr_oob_q85, thr_oob_q995]` (excluding the extreme top `0.5%` `> q99.5` unannotated MAG/frameshift outlier tail).",
        "",
    ]
    OUT_README.write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"[write] {OUT_README.name}")


if __name__ == "__main__":
    main()
