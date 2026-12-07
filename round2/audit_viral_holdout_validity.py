#!/usr/bin/env python3
"""Forensic Validity Audit of the Viral Natural Holdout (`sprot_viral_holdout_ref.fasta`)
across ALL natural pools, synthetic pools (Waves 1-7.1 + pilot), conditioning inputs,
and the exact active v3 / Pangram-LoRA Fold-0 training mix.

Read-only lockbox-safe audit: NEVER runs any trained detector or inspects model scores
on viral sequences. Only audits sequence provenance, taxonomy, composition, cluster
diversity, and bidirectional MMseqs2 homology.

Outputs:
  - round2/viral_holdout_audit_report.txt
  - round2/viral_holdout_audit_summary.json
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import train_pangram_lora_shootout as pls  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from build_natural_pool import VIRAL_KEYWORDS  # noqa: E402
from common import CANONICAL_AA, MAX_LEN, MIN_LEN, is_valid_synthetic_seq, parse_fasta  # noqa: E402

NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
SPROT_GZ = NAT_BUILD_DIR / "uniprot_sprot.fasta.gz"
VIRAL_REF_FASTA = NAT_BUILD_DIR / "sprot_viral_holdout_ref.fasta"

OS_RE = re.compile(r" OS=(.+?) OX=(\d+)")
# Clear viral organism indicators in UniProt OS= strings
VIRAL_OS_TOKENS = (
    "virus",
    "viral",
    "viridae",
    "virales",
    "viricetes",
    "viricota",
    "viria",
    "phage",
    "viroid",
    "virophage",
    "satellite",
)
# Viral Swiss-Prot entry-name organism codes (for checking false negatives in Swiss-Prot)
VIRAL_ENTRY_PREFIXES = (
    "BP", "9VIR", "9CAUD", "9PHAG", "9HIV", "9FLAV", "9CORO", "9INFL",
    "9HERP", "9POXV", "9ADEN", "9RETRO", "9PARV", "9PAPI", "9POLY",
    "9BACU", "9RHAB", "9PICO", "9TOGA", "9BUNY", "9AREN", "9REOV",
    "9HEPA", "9CALI", "9ASTR", "9NIDO", "9FILO", "9PARA", "9ORTH",
    "9TOTO", "9GEMI", "9POTY", "9TOMB", "9BROM", "9CUCU", "9TOBA",
    "9LEVI", "9INOV", "9MICR", "9TECT", "9FUSE", "9RUDI", "9LIPO",
    "9GIANT", "9MIMIV", "9PAND",
)

PROPHAGE_HINTS = ("prophage", "phage-derived", "phage-like", "phage-related", "lambdoid", "cryptic phage")
ERV_HINTS = ("retrovir", "endogenous", "transpos", "copia-like", "gypsy", "ty1", "ty3", "gag-pol", "provir")


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("ascii", errors="ignore")).hexdigest()


def extract_acc_from_hdr(hdr: str) -> str:
    m = re.search(r"\bacc=([A-Za-z0-9_.-]+)", hdr)
    if m:
        return m.group(1)
    tok = hdr.split()[0]
    parts = tok.split("|")
    if len(parts) >= 3:
        return parts[1]
    if tok.startswith("viral_"):
        return tok[6:]
    return tok


def extract_stratum_from_hdr(hdr: str) -> str:
    m = re.search(r"\bstratum=([A-Za-z0-9_.-]+)", hdr)
    return m.group(1) if m else "unknown"


def extract_pdb_from_hdr(hdr: str) -> Optional[str]:
    m = re.search(r"\bpdb=([A-Za-z0-9_.-]+)", hdr)
    return m.group(1) if m else None


def classify_viral_group(os_str: str, desc: str) -> str:
    s = (os_str + " " + desc).lower()
    if any(k in s for k in ("phage", "bacteriophage", "caudovir", "inovir", "microvir", "levivir", "tectivir", "corticovir")):
        return "Bacteriophage/ArchaealPhage"
    if any(k in s for k in ("hiv", "siv", "htlv", "lentivir", "retrovir", "foamy virus", "spumavir", "leukemia virus", "sarcoma virus", "mammary tumor virus")):
        return "Retrovirus"
    if any(k in s for k in ("influenza", "coronavirus", "sars", "mers", "ebola", "marburg", "dengue", "zika", "hepatitis c", "poliovirus", "rhinovirus", "picorna", "flavi", "toga", "rhabdo", "rabies", "measles", "mumps", "rubella", "bunya", "arena", "reovir", "rotavir", "norovir", "calici", "poty", "tobamo", "bromo", "cucumo", "tombus", "rna virus", "lyssavir", "paramyxo", "orthomyxo", "filovir", "nidovir", "astrovir", "hepevir", "alphavir", "rubivir", "hantavir", "lassa", "vesicular stomatitis", "sendai", "newcastle", "respiratory syncytial")):
        return "RNA_Virus"
    if any(k in s for k in ("herpes", "pox", "vaccinia", "variola", "adeno", "papilloma", "polyoma", "sv40", "parvo", "baculo", "irido", "mimi", "pandora", "marseille", "asfar", "african swine fever", "cytomegalo", "epstein-barr", "varicella", "hepatitis b", "hepadna", "circo", "gemini", "begomo", "caulimo", "badnavir", "nucleocytovir", "giant virus")):
        return "DNA_Virus"
    if "viroid" in s or "satellite" in s:
        return "Viroid/Satellite"
    return "Other_Virus"


def run_mmseqs_search(
    mmseqs_bin: str,
    query_items: Sequence[Tuple[str, str]],
    target_items: Sequence[Tuple[str, str]],
    tmp_root: Path,
    tag: str,
    min_seq_id: float = 0.25,
    evalue: str = "5e-2",
    sensitivity: str = "7.5",
    max_seqs: int = 5000,
    bidirectional: bool = True,
    threads: int = 16,
) -> Dict[str, List[Dict[str, Any]]]:
    """Run MMseqs2 easy-search (uncapped coverage, returns full alignment stats per hit).

    Returns map: query_id -> list of hit dicts `{target, fident, evalue, alnlen, qcov, tcov, direction}`.
    """
    if not query_items or not target_items:
        return {}
    work = tmp_root / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    q_fa = work / "q.fasta"
    t_fa = work / "t.fasta"
    with q_fa.open("w", encoding="utf-8") as fq:
        for k, s in query_items:
            fq.write(f">{k}\n{s}\n")
    with t_fa.open("w", encoding="utf-8") as ft:
        for k, s in target_items:
            ft.write(f">{k}\n{s}\n")

    def _run_one(src_fa: Path, dst_fa: Path, out_tsv: Path, scr: Path) -> None:
        cmd = [
            mmseqs_bin,
            "easy-search",
            str(src_fa),
            str(dst_fa),
            str(out_tsv),
            str(scr),
            "-s", str(sensitivity),
            "-e", str(evalue),
            "--min-seq-id", str(min_seq_id),
            "--max-seqs", str(max_seqs),
            "--threads", str(threads),
            "--format-output", "query,target,fident,evalue,alnlen,qcov,tcov",
            "-v", "0",
        ]
        subprocess.run(cmd, check=True)

    hits_by_q: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    fwd_tsv = work / "fwd.tsv"
    _run_one(q_fa, t_fa, fwd_tsv, work / "scr_fwd")
    if fwd_tsv.is_file():
        with fwd_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7:
                    continue
                q, t = parts[0], parts[1]
                fid = float(parts[2])
                ev = float(parts[3])
                aln = int(parts[4])
                qc = float(parts[5])
                tc = float(parts[6])
                prev = hits_by_q[q].get(t)
                if prev is None or (fid, aln, -ev) > (prev["fident"], prev["alnlen"], -prev["evalue"]):
                    hits_by_q[q][t] = {
                        "target": t, "fident": fid, "evalue": ev,
                        "alnlen": aln, "qcov": qc, "tcov": tc, "direction": "fwd",
                    }

    if bidirectional:
        rev_tsv = work / "rev.tsv"
        _run_one(t_fa, q_fa, rev_tsv, work / "scr_rev")
        if rev_tsv.is_file():
            with rev_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 7:
                        continue
                    t, q = parts[0], parts[1]  # swapped
                    fid = float(parts[2])
                    ev = float(parts[3])
                    aln = int(parts[4])
                    tc = float(parts[5])  # target in rev was query in orig
                    qc = float(parts[6])
                    prev = hits_by_q[q].get(t)
                    if prev is None or (fid, aln, -ev) > (prev["fident"], prev["alnlen"], -prev["evalue"]):
                        hits_by_q[q][t] = {
                            "target": t, "fident": fid, "evalue": ev,
                            "alnlen": aln, "qcov": qc, "tcov": tc, "direction": "rev",
                        }

    shutil.rmtree(work, ignore_errors=True)
    return {q: sorted(d.values(), key=lambda x: (-x["fident"], -x["alnlen"], x["evalue"])) for q, d in hits_by_q.items()}


def run_mmseqs_cluster30(
    mmseqs_bin: str,
    items: Sequence[Tuple[str, str]],
    tmp_root: Path,
    tag: str,
    threads: int = 16,
) -> Dict[str, List[str]]:
    work = tmp_root / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    in_fa = work / "in.fasta"
    with in_fa.open("w", encoding="utf-8") as fh:
        for k, s in items:
            fh.write(f">{k}\n{s}\n")
    pref = work / "clu30"
    subprocess.run(
        [
            mmseqs_bin, "easy-cluster",
            str(in_fa), str(pref), str(work / "scr"),
            "--min-seq-id", "0.30",
            "-c", "0.80",
            "--cov-mode", "0",
            "--threads", str(threads),
            "-v", "0",
        ],
        check=True,
    )
    clusters: Dict[str, List[str]] = defaultdict(list)
    with (work / "clu30_cluster.tsv").open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                clusters[parts[0]].append(parts[1])
    shutil.rmtree(work, ignore_errors=True)
    return dict(clusters)


def filter_hit_stats(
    hits_map: Dict[str, List[Dict[str, Any]]],
    target_is_true_viral: Set[str],
    evalue_max: float = 1e-2,
    min_fident: float = 0.25,
    min_alnlen: int = 40,
    min_max_cov: float = 0.0,
    min_both_cov: float = 0.0,
    true_viral_only: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Return best qualifying hit per query."""
    out: Dict[str, Dict[str, Any]] = {}
    for q, hlist in hits_map.items():
        for h in hlist:
            if true_viral_only and h["target"] not in target_is_true_viral:
                continue
            if h["fident"] < min_fident or h["evalue"] > evalue_max:
                continue
            if h["alnlen"] < min_alnlen:
                continue
            if max(h["qcov"], h["tcov"]) < min_max_cov:
                continue
            if min(h["qcov"], h["tcov"]) < min_both_cov:
                continue
            out[q] = h
            break
    return out


def compute_comp_stats(seqs: Sequence[str]) -> Dict[str, float]:
    if not seqs:
        return {}
    lens = np.array([len(s) for s in seqs], dtype=float)
    m_start = np.mean([s.startswith("M") for s in seqs])
    cys0 = np.mean(["C" not in s for s in seqs])
    ents = []
    gc_axes = []
    k_kr = []
    for s in seqs:
        n = len(s)
        c = Counter(s)
        p = np.array([v / n for v in c.values()], dtype=float)
        ents.append(float(-np.sum(p * np.log2(p))))
        gar_p = (c["G"] + c["A"] + c["R"] + c["P"]) / n
        fy_mink = (c["F"] + c["Y"] + c["M"] + c["I"] + c["N"] + c["K"]) / n
        gc_axes.append(gar_p - fy_mink)
        kr = c["K"] + c["R"]
        if kr > 0:
            k_kr.append(c["K"] / kr)
    return {
        "n": len(seqs),
        "med_len": float(np.median(lens)),
        "mean_len": float(np.mean(lens)),
        "q25_len": float(np.percentile(lens, 25)),
        "q75_len": float(np.percentile(lens, 75)),
        "m_start_pct": float(100.0 * m_start),
        "cys0_pct": float(100.0 * cys0),
        "mean_entropy": float(np.mean(ents)),
        "mean_gc_axis": float(np.mean(gc_axes)),
        "mean_k_kr": float(np.mean(k_kr)) if k_kr else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()
    threads = args.threads
    mmseqs_bin = find_mmseqs_binary()

    lines: List[str] = []
    summary: Dict[str, Any] = {}

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("=" * 118)
    log("PANGRAM-BIO FORENSIC AUDIT: VIRAL NATURAL HOLDOUT VALIDITY & DISK-WIDE CONTAMINATION CHECK")
    log("=" * 118)
    log("Mode: STRICTLY READ-ONLY / ZERO MODEL EVALUATION ON LOCKBOX (sequence, taxonomy, manifest, MMseqs2 audit only)")

    # =========================================================================
    # MODULE 1: AUDIT sprot_viral_holdout_ref.fasta & SWISS-PROT TAXONOMY
    # =========================================================================
    log("\n" + "=" * 118)
    log("MODULE 1: sprot_viral_holdout_ref.fasta PURITY, SWISS-PROT FALSE NEGATIVES & CLEAN VIRAL POOL SIZING")
    log("=" * 118)

    viral_ref_seqs: Dict[str, str] = {}
    for h, s in parse_fasta(VIRAL_REF_FASTA):
        k = h.split()[0]
        viral_ref_seqs[k] = s.strip().upper()
    viral_ref_accs = {k.replace("viral_", "") for k in viral_ref_seqs}

    sprot_meta: Dict[str, Dict[str, Any]] = {}
    viral_class_by_key: Dict[str, str] = {}
    viral_group_by_key: Dict[str, str] = {}
    missed_viral_sprot: Dict[str, Dict[str, Any]] = {}

    with gzip.open(SPROT_GZ, "rt", encoding="utf-8", errors="replace") as fh:
        hdr: Optional[str] = None
        chunks: List[str] = []

        def flush() -> None:
            nonlocal hdr, chunks
            if hdr is None:
                return
            seq = "".join(chunks).upper()
            parts = hdr.split("|")
            acc = parts[1] if len(parts) >= 3 else hdr.split()[0]
            entry = parts[2].split()[0] if len(parts) >= 3 else ""
            org_code = entry.split("_")[-1] if "_" in entry else ""
            m = OS_RE.search(hdr)
            os_str = m.group(1) if m else ""
            ox = m.group(2) if m else ""
            desc = hdr.split(" OS=")[0]
            h_low = hdr.lower()
            os_low = os_str.lower()
            desc_low = desc.lower()
            is_frag = ("(fragment)" in h_low) or ("(fragments)" in h_low)
            canon_ok = bool(seq) and all(c in CANONICAL_AA for c in seq)
            sprot_meta[acc] = {
                "acc": acc, "entry": entry, "os": os_str, "ox": ox,
                "desc": desc, "len": len(seq), "is_frag": is_frag, "canon_ok": canon_ok,
            }
            vkey = f"viral_{acc}"
            os_is_vir = any(tok in os_low for tok in VIRAL_OS_TOKENS)
            if vkey in viral_ref_seqs:
                if os_is_vir:
                    viral_class_by_key[vkey] = "true_viral"
                    viral_group_by_key[vkey] = classify_viral_group(os_str, desc)
                elif any(ph in desc_low for ph in PROPHAGE_HINTS):
                    viral_class_by_key[vkey] = "cellular_prophage"
                elif any(eh in desc_low for eh in ERV_HINTS):
                    viral_class_by_key[vkey] = "cellular_erv_retrotransposon"
                else:
                    viral_class_by_key[vkey] = "cellular_host_false_positive"
            else:
                # Check if this entry is a TRUE VIRUS missed by VIRAL_KEYWORDS
                if (os_is_vir or org_code.startswith(VIRAL_ENTRY_PREFIXES)) and not any(vk in h_low for vk in VIRAL_KEYWORDS):
                    missed_viral_sprot[acc] = {
                        **sprot_meta[acc],
                        "seq": seq,
                        "reason": "os_viral" if os_is_vir else f"entry_code:{org_code}",
                    }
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

    vclass_counts = Counter(viral_class_by_key.values())
    true_viral_keys = {k for k, c in viral_class_by_key.items() if c == "true_viral"}
    prophage_keys = {k for k, c in viral_class_by_key.items() if c == "cellular_prophage"}
    erv_keys = {k for k, c in viral_class_by_key.items() if c == "cellular_erv_retrotransposon"}
    host_fp_keys = {k for k, c in viral_class_by_key.items() if c == "cellular_host_false_positive"}

    log(f"  sprot_viral_holdout_ref.fasta total sequences: {len(viral_ref_seqs):,}")
    for cls_nm, cnt in vclass_counts.most_common():
        log(f"    - {cls_nm:<30}: {cnt:6,d} ({100.0 * cnt / len(viral_ref_seqs):5.2f}%)")

    # Show concrete cellular host false positives inside viral ref
    fp_examples = [sprot_meta[k.replace("viral_", "")] for k in sorted(host_fp_keys) if k.replace("viral_", "") in sprot_meta]
    log(f"  Examples of cellular_host_false_positive INSIDE sprot_viral_holdout_ref.fasta (N={len(fp_examples)}):")
    for m in fp_examples[:10]:
        log(f"    * {m['acc']} | OS={m['os'][:35]:<35} | {m['desc'][:70]}")

    # Missed viral in Swiss-Prot
    missed_50_500_nonfrag = {
        a: d for a, d in missed_viral_sprot.items()
        if (not d["is_frag"]) and d["canon_ok"] and (MIN_LEN <= d["len"] <= MAX_LEN)
    }
    log(f"\n  True viral Swiss-Prot entries MISSED by VIRAL_KEYWORDS:")
    log(f"    - Total missed (all lengths/fragments): {len(missed_viral_sprot):,}")
    log(f"    - Missed canonical non-fragment [50, 500] aa: {len(missed_50_500_nonfrag):,}")
    for a, d in list(missed_50_500_nonfrag.items())[:12]:
        log(f"    * {a} (L={d['len']}) | OS={d['os'][:40]:<40} | {d['desc'][:60]}")

    # Clean true-viral [50, 500] non-fragment valid subset
    clean_true_viral_items: List[Tuple[str, str]] = []
    clean_tv_groups = Counter()
    tv_len_all = []
    tv_frags = 0
    tv_invalid_filter = 0
    for k in sorted(true_viral_keys):
        acc = k.replace("viral_", "")
        seq = viral_ref_seqs[k]
        tv_len_all.append(len(seq))
        meta = sprot_meta.get(acc, {})
        if meta.get("is_frag", False):
            tv_frags += 1
            continue
        if not (MIN_LEN <= len(seq) <= MAX_LEN):
            continue
        if not is_valid_synthetic_seq(seq):
            tv_invalid_filter += 1
            continue
        clean_true_viral_items.append((k, seq))
        clean_tv_groups[viral_group_by_key.get(k, "Other_Virus")] += 1

    with tempfile.TemporaryDirectory(prefix="viral_audit_") as td_s:
        td = Path(td_s)

        # Cluster clean true viral at 30% ID
        tv_clusters = run_mmseqs_cluster30(mmseqs_bin, clean_true_viral_items, td, "tv_clu30", threads=threads)
        tv_rep_to_group = {rep: viral_group_by_key.get(rep, "Other_Virus") for rep in tv_clusters}
        tv_clu_groups = Counter(tv_rep_to_group.values())
        tv_key_to_rep = {m: rep for rep, members in tv_clusters.items() for m in members}
        tv_rep_seqs = [viral_ref_seqs[rep] for rep in tv_clusters]

        # Also check Nat12k composition for direct comparison
        nat12k_recs = parse_fasta(ROUND2_DIR / "natural_strata_12k.fasta")
        nat12k_seqs = [s.strip().upper() for _, s in nat12k_recs]
        nat12k_comp = compute_comp_stats(nat12k_seqs)
        tv_rep_comp = compute_comp_stats(tv_rep_seqs)

        # Check Q(L) length distribution capacity of clean true-viral <30% cluster reps
        bins = [(50, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400), (400, 450), (450, 501)]
        nat_bin = Counter()
        tv_bin = Counter()
        for s in nat12k_seqs:
            for lo, hi in bins:
                if lo <= len(s) < hi:
                    nat_bin[(lo, hi)] += 1
                    break
        for s in tv_rep_seqs:
            for lo, hi in bins:
                if lo <= len(s) < hi:
                    tv_bin[(lo, hi)] += 1
                    break
        # Max Q(L)-matched sample size from <30%-ID true-viral cluster reps
        max_ql_n = int(min(tv_bin[b] / (nat_bin[b] / len(nat12k_seqs)) for b in bins if nat_bin[b] > 0))

        log(f"\n  Clean True-Viral Eval Pool Capacity (from sprot_viral_holdout_ref.fasta):")
        log(f"    - Raw true_viral seqs: {len(true_viral_keys):,} (fragments={tv_frags:,}, invalid_seq_filter_in_50_500={tv_invalid_filter:,})")
        log(f"    - Clean non-fragment [50, 500] aa passing is_valid_synthetic_seq: {len(clean_true_viral_items):,}")
        log(f"    - Independent <30%-ID MMseqs2 clusters (-c 0.80): {len(tv_clusters):,} clusters")
        log(f"    - Max Q(L)-length-matched independent clusters (matching Nat12k 50aa bins): ~{max_ql_n:,} sequences")
        log(f"    - Cluster breakdown by viral group: {dict(tv_clu_groups.most_common())}")
        log(f"    - Length bin counts (Nat12k% vs Clean True-Viral <30%-ID reps):")
        for b in bins:
            log(f"        [{b[0]:3d},{b[1]-1:3d}]: Nat12k={100*nat_bin[b]/len(nat12k_seqs):5.1f}% | ViralReps={tv_bin[b]:4d} ({100*tv_bin[b]/max(1,len(tv_rep_seqs)):5.1f}%)")
        log(f"    - Composition comparison (Clean True-Viral <30% reps vs Nat12k):")
        log(f"        Viral reps (N={len(tv_rep_seqs):,}): medL={tv_rep_comp['med_len']:.0f}, M-start={tv_rep_comp['m_start_pct']:.1f}%, Cys0={tv_rep_comp['cys0_pct']:.1f}%, GC_axis={tv_rep_comp['mean_gc_axis']:+.4f}, K/KR={tv_rep_comp['mean_k_kr']:.3f}, Ent={tv_rep_comp['mean_entropy']:.3f}")
        log(f"        Nat12k     (N={len(nat12k_seqs):,}): medL={nat12k_comp['med_len']:.0f}, M-start={nat12k_comp['m_start_pct']:.1f}%, Cys0={nat12k_comp['cys0_pct']:.1f}%, GC_axis={nat12k_comp['mean_gc_axis']:+.4f}, K/KR={nat12k_comp['mean_k_kr']:.3f}, Ent={nat12k_comp['mean_entropy']:.3f}")

        summary["module1"] = {
            "viral_ref_total": len(viral_ref_seqs),
            "class_counts": dict(vclass_counts),
            "missed_viral_sprot_total": len(missed_viral_sprot),
            "missed_viral_sprot_50_500_nonfrag": len(missed_50_500_nonfrag),
            "clean_true_viral_50_500": len(clean_true_viral_items),
            "clean_true_viral_clusters30": len(tv_clusters),
            "max_ql_matched_clusters": max_ql_n,
            "cluster_groups": dict(tv_clu_groups),
            "viral_rep_comp": tv_rep_comp,
            "nat12k_comp": nat12k_comp,
        }

        # Build augmented viral search target: all sprot_viral_holdout_ref + missed viral [50,500]
        aug_viral_targets: List[Tuple[str, str]] = list(viral_ref_seqs.items())
        aug_true_viral_keys = set(true_viral_keys)
        for a, d in missed_50_500_nonfrag.items():
            mk = f"missedviral_{a}"
            aug_viral_targets.append((mk, d["seq"]))
            aug_true_viral_keys.add(mk)
        all_viral_ref_keys = set(viral_ref_seqs.keys()) | {f"missedviral_{a}" for a in missed_50_500_nonfrag}

        # =====================================================================
        # MODULE 2: ALL NATURAL POOLS ON DISK VS VIRAL HOLDOUT
        # =====================================================================
        log("\n" + "=" * 118)
        log("MODULE 2: EXHAUSTIVE VIRAL AUDIT OF ALL NATURAL POOLS ON DISK (METADATA + EXACT + MMSEQS2 -s 7.5)")
        log("=" * 118)

        # Load aux_v26 strict exclusions
        aux26_excl_ids: Set[str] = set()
        aux26_excl_path = ROUND2_DIR / "aux_v26_strict_exclusions.tsv"
        if aux26_excl_path.is_file():
            with aux26_excl_path.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    aid = row.get("aux26_id", row.get("aux_id", row.get("seq_id", ""))).strip()
                    if aid:
                        aux26_excl_ids.add(aid)

        # Load PDB -> UniProt SIFTS mapping to check Excised_Domains PDBs
        pdb_to_uniprot: Dict[str, Set[str]] = defaultdict(set)
        sifts_gz = NAT_BUILD_DIR / "pdb_chain_uniprot.tsv.gz"
        if sifts_gz.is_file():
            with gzip.open(sifts_gz, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("#") or line.startswith("PDB"):
                        continue
                    parts = line.strip().split("\t")
                    if len(parts) >= 3:
                        pdb_to_uniprot[parts[0].upper()].add(parts[2])

        # Load TrEMBL >500 domain metadata if present
        trembl_meta_viral: Dict[str, str] = {}
        trembl_gz = NAT_BUILD_DIR / "trembl_gt500_ft_domain_v26.tsv.gz"
        if trembl_gz.is_file():
            with gzip.open(trembl_gz, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    l_low = line.lower()
                    if any(tok in l_low for tok in VIRAL_OS_TOKENS) or any(vk in l_low for vk in VIRAL_KEYWORDS):
                        parts_t = line.strip().split("\t")
                        acc0 = parts_t[0].strip() if parts_t else ""
                        if acc0:
                            trembl_meta_viral[acc0] = " | ".join(parts_t[:4])[:120]

        nat_pools_spec = [
            ("natural_strata_12k", ROUND2_DIR / "natural_strata_12k.fasta"),
            ("natural_aux_hardmine_v26", ROUND2_DIR / "natural_aux_hardmine_v26.fasta"),
            ("natural_matched_family_v3_w71", ROUND2_DIR / "natural_matched_family_v3_w71.fasta"),
            ("natural_aux_hardmine_pool_legacy", ROUND2_DIR / "natural_aux_hardmine_pool.fasta"),
            ("Natural_SwissProt_Disjoint_R2", ROUND2_DIR / "inputs_cache" / "Natural_SwissProt_Disjoint.fasta"),
        ]

        viral_exact_seq_set = {viral_ref_seqs[k] for k in true_viral_keys} | {d["seq"] for d in missed_50_500_nonfrag.values()}
        true_viral_acc_set = {k.replace("viral_", "") for k in true_viral_keys} | set(missed_viral_sprot.keys())
        prophage_acc_set = {k.replace("viral_", "") for k in prophage_keys}
        erv_acc_set = {k.replace("viral_", "") for k in erv_keys}

        # Deduplicate all natural sequences across pools for a single fast bidirectional MMseqs2 run!
        nat_pool_records: Dict[str, List[Dict[str, Any]]] = {}
        unique_nat_sha_to_seq: Dict[str, str] = {}
        for pname, fpath in nat_pools_spec:
            if not fpath.is_file():
                continue
            recs = []
            for idx, (hdr, seq) in enumerate(parse_fasta(fpath)):
                s_clean = seq.strip().upper()
                sha = seq_sha256(s_clean)
                unique_nat_sha_to_seq.setdefault(sha, s_clean)
                seq_id = hdr.split()[0]
                acc = extract_acc_from_hdr(hdr)
                st = extract_stratum_from_hdr(hdr)
                pdb = extract_pdb_from_hdr(hdr)
                recs.append({
                    "id": seq_id, "hdr": hdr, "seq": s_clean, "sha": sha,
                    "acc": acc, "stratum": st, "pdb": pdb,
                    "is_aux26_excl": (pname == "natural_aux_hardmine_v26" and seq_id in aux26_excl_ids),
                })
            nat_pool_records[pname] = recs

        log(f"  Running bidirectional MMseqs2 (-s 7.5, -e 5e-2, >=25%-ID, uncapped cov, --max-seqs 2000) on {len(unique_nat_sha_to_seq):,} unique natural seqs vs {len(aug_viral_targets):,} viral targets...")
        nat_hits_raw = run_mmseqs_search(
            mmseqs_bin,
            list(unique_nat_sha_to_seq.items()),
            aug_viral_targets,
            td,
            "nat_vs_viral",
            min_seq_id=0.25,
            evalue="5e-2",
            sensitivity="7.5",
            max_seqs=2000,
            bidirectional=True,
            threads=threads,
        )

        # Evaluate multiple stringency definitions
        nat_tv_e1e2_local = filter_hit_stats(nat_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=True)
        nat_tv_e5e2_local = filter_hit_stats(nat_hits_raw, aug_true_viral_keys, evalue_max=5e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=True)
        nat_tv_e1e2_cov50 = filter_hit_stats(nat_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        nat_tv_e1e2_id50 = filter_hit_stats(nat_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.50, min_alnlen=40, min_max_cov=0.0, true_viral_only=True)
        nat_allref_e5e2_local = filter_hit_stats(nat_hits_raw, all_viral_ref_keys, evalue_max=5e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=False)

        mod2_summary: Dict[str, Any] = {}
        log(f"\n  {'Natural Pool':<34} | {'N':>6} | {'AccVir':>6} | {'Exact':>5} | {'TV e1e-2 c50':>12} | {'TV e1e-2 loc':>12} | {'TV e5e-2 loc':>12} | {'TV >=50%ID':>10} | {'AllRef e5e-2':>12}")
        log("  " + "-" * 130)
        for pname, recs in nat_pool_records.items():
            # For aux_v26 report BOTH raw and post-exclusion
            variants = [(pname, recs)]
            if pname == "natural_aux_hardmine_v26":
                variants.append((pname + " (ACTIVE)", [r for r in recs if not r["is_aux26_excl"]]))
            for vname, vrecs in variants:
                acc_vir = [r for r in vrecs if r["acc"] in true_viral_acc_set]
                exact_vir = [r for r in vrecs if r["seq"] in viral_exact_seq_set]
                h_c50 = [r for r in vrecs if r["sha"] in nat_tv_e1e2_cov50]
                h_loc1 = [r for r in vrecs if r["sha"] in nat_tv_e1e2_local]
                h_loc5 = [r for r in vrecs if r["sha"] in nat_tv_e5e2_local]
                h_id50 = [r for r in vrecs if r["sha"] in nat_tv_e1e2_id50]
                h_all5 = [r for r in vrecs if r["sha"] in nat_allref_e5e2_local]
                log(
                    f"  {vname:<34} | {len(vrecs):6d} | {len(acc_vir):6d} | {len(exact_vir):5d} | "
                    f"{len(h_c50):12d} | {len(h_loc1):12d} | {len(h_loc5):12d} | {len(h_id50):10d} | {len(h_all5):12d}"
                )
                # Breakdown by stratum for active pools
                st_break = Counter(r["stratum"] for r in h_loc5)
                if h_loc5 and vname in ("natural_strata_12k", "natural_aux_hardmine_v26 (ACTIVE)", "natural_matched_family_v3_w71"):
                    log(f"      -> {vname} TV e<=5e-2 local hits by stratum: {dict(st_break)}")
                    # Print top 10 concrete hits
                    ranked = sorted(h_loc5, key=lambda r: (-nat_tv_e5e2_local[r["sha"]]["fident"], nat_tv_e5e2_local[r["sha"]]["evalue"]))
                    for r in ranked[:8]:
                        hh = nat_tv_e5e2_local[r["sha"]]
                        tacc = hh["target"].replace("viral_", "").replace("missedviral_", "")
                        tmeta = sprot_meta.get(tacc, {})
                        qmeta = sprot_meta.get(r["acc"], {})
                        log(
                            f"         * {r['id']} ({r['stratum']}, acc={r['acc']}, L={len(r['seq'])}) "
                            f"-> {hh['target']} (fid={hh['fident']:.2f}, aln={hh['alnlen']}, e={hh['evalue']:.1e}, qcov={hh['qcov']:.2f}, tcov={hh['tcov']:.2f}) "
                            f"| Q_OS={qmeta.get('os', '?')[:22]} | T_OS={tmeta.get('os', '?')[:28]} ({tmeta.get('desc', '')[:35]})"
                        )
                # Check PDB viral co-crystallization / viral chain hits for Excised_Domains
                pdb_vir = []
                for r in vrecs:
                    if r["pdb"]:
                        pdb4 = r["pdb"].split("_")[0].upper()
                        uaccs = pdb_to_uniprot.get(pdb4, set())
                        if uaccs & true_viral_acc_set:
                            pdb_vir.append((r["id"], r["pdb"], sorted(uaccs & true_viral_acc_set)[:3]))
                if pdb_vir:
                    log(f"      -> {vname} Excised_Domains from PDB complex containing a viral chain (host chain in virus-host complex): {len(pdb_vir)} (e.g. {pdb_vir[:3]})")

                # Check if any accession in vrecs has prophage/ERV/viral metadata in Swiss-Prot or TrEMBL
                acc_proph = [r for r in vrecs if r["acc"] in prophage_acc_set]
                acc_erv = [r for r in vrecs if r["acc"] in erv_acc_set]
                acc_tr_vir = [r for r in vrecs if r["acc"] in trembl_meta_viral]
                if acc_vir or acc_proph or acc_erv or acc_tr_vir:
                    log(f"      -> {vname} metadata flags: true_viral_acc={len(acc_vir)}, prophage_acc={len(acc_proph)}, erv_acc={len(acc_erv)}, trembl_viral_kw={len(acc_tr_vir)}")
                    for r in (acc_vir + acc_proph + acc_erv)[:5]:
                        qm = sprot_meta.get(r["acc"], {})
                        log(f"         [meta] {r['id']} acc={r['acc']} | OS={qm.get('os','?')[:30]} | {qm.get('desc','?')[:55]}")
                    for r in acc_tr_vir[:5]:
                        log(f"         [trembl_kw] {r['id']} acc={r['acc']} | {trembl_meta_viral.get(r['acc'], '')}")

                mod2_summary[vname] = {
                    "n": len(vrecs),
                    "acc_true_viral": len(acc_vir),
                    "exact_true_viral": len(exact_vir),
                    "tv_e1e2_cov50": len(h_c50),
                    "tv_e1e2_local": len(h_loc1),
                    "tv_e5e2_local": len(h_loc5),
                    "tv_e1e2_id50": len(h_id50),
                    "allref_e5e2_local": len(h_all5),
                    "stratum_hits_tv_e5e2": dict(st_break),
                }

        # Check raw cached UniProt DarkMatter / Post2021 headers? Note cached FASTAs only saved `>ACC` (headers stripped during fetch).
        # Let's check if ANY natural in natural_strata_12k, aux_v26, or mf_v3_w71 has viral-sounding description in Swiss-Prot (for Swiss-Prot accs)
        sprot_desc_viral_suspects = []
        for pname in ("natural_strata_12k", "natural_aux_hardmine_v26", "natural_matched_family_v3_w71"):
            for r in nat_pool_records.get(pname, []):
                if r["is_aux26_excl"]:
                    continue
                m = sprot_meta.get(r["acc"])
                if not m:
                    continue
                hl = (m["os"] + " " + m["desc"]).lower()
                if any(tok in hl for tok in ("virus", "viral", "phage", "capsid", "virion", "satellite", "viroid", "retrovir", "prophage")):
                    sprot_desc_viral_suspects.append((pname, r["id"], r["stratum"], r["acc"], m["os"][:30], m["desc"][:50]))
        log(f"\n  Swiss-Prot accession header check across active Nat12k + AuxV26 + MF_v3_w71: {len(sprot_desc_viral_suspects)} entries with viral/phage/satellite/prophage words in Swiss-Prot header")
        for x in sprot_desc_viral_suspects[:15]:
            log(f"    * {x[0]} | {x[1]} ({x[2]}) | {x[3]} | OS={x[4]} | {x[5]}")
        summary["module2"] = mod2_summary
        summary["module2_sprot_header_suspects"] = len(sprot_desc_viral_suspects)

        # =====================================================================
        # MODULE 3: EXACT ACTIVE V3 / SHOOTOUT TRAINING MIX + ALL SYNTHETIC POOLS VS VIRAL HOLDOUT
        # =====================================================================
        log("\n" + "=" * 118)
        log("MODULE 3: ACTIVE FOLD-0 TRAINING SYNTHETICS (N=60,955) & ALL SYNTHETIC POOLS VS VIRAL HOLDOUT")
        log("=" * 118)

        pls_args = pls.build_arg_parser().parse_args([])
        pls_args.mmseqs_threads = threads
        with contextlib.redirect_stdout(io.StringIO()):
            ds = pls.load_v3_dataset(pls_args)
            split_f0, nat_tr_f0, nat_te_f0, _, _, _ = pls.prepare_fold_or_loao_split(
                ds, fi=0, exclude_arch=None, mmseqs_threads=threads
            )

        # Pool labels for active Fold-0 training synthetics
        pb_tr_set = {int(g) for c in ds.clean_names for g in ds.cell_global_offsets[c][ds.syn_folds[c][0][0]]}
        w55_mine_set = {int(g) for arr in ds.w55_mine_offsets_clean.values() for g in arr}
        w6_set = {int(g) for arr in ds.wave6_offsets_clean.values() for g in arr}
        w7_set = {int(g) for arr in ds.wave7_offsets_clean.values() for g in arr}
        w71_set = {int(g) for arr in ds.wave71_offsets_clean.values() for g in arr}

        pos_g = split_f0.pos_canon_global
        n_pos = len(pos_g)
        assert np.array_equal(split_f0.canon_global[:n_pos], pos_g), "Expected pos_canon first in canon_global"
        pos_w = split_f0.w_canon[:n_pos]
        neg_w = split_f0.w_canon[n_pos:]
        pos_cnames = list(split_f0.pos_cnames)
        pos_seqs = [ds.all_seqs[int(g)].strip().upper() for g in pos_g]
        pos_shas = [seq_sha256(s) for s in pos_seqs]
        pos_conds = [ds.cells[c].spec.conditioning if c in ds.cells else "unknown" for c in pos_cnames]
        pos_pools = []
        for g in pos_g:
            gi = int(g)
            if gi in pb_tr_set:
                pos_pools.append("partb_f0_tr")
            elif gi in w55_mine_set:
                pos_pools.append("w55_mine")
            elif gi in w6_set:
                pos_pools.append("wave6")
            elif gi in w7_set:
                pos_pools.append("wave7")
            elif gi in w71_set:
                pos_pools.append("wave71")
            else:
                pos_pools.append("other")

        # Also check Part-B Fold-0 eval syn, W5.5 clean eval, OOB val syn, Wave 1 (`sequences/`), and Pilot (`sequences_pilot/`)
        pb_te_g = [int(g) for c in ds.clean_names for g in ds.cell_global_offsets[c][ds.syn_folds[c][0][1]]]
        pb_te_shas = [seq_sha256(ds.all_seqs[g].strip().upper()) for g in pb_te_g]
        w55_clean_mask = ds.w55_clean_mask_cov80.astype(bool)
        w55_ev_g = [int(g) for g, m in zip(ds.w55_all_eval_global, w55_clean_mask) if m]
        w55_ev_shas = [seq_sha256(ds.all_seqs[g].strip().upper()) for g in w55_ev_g]
        oob_syn_shas = [seq_sha256(ds.all_seqs[int(g)].strip().upper()) for g in split_f0.oob_val_syn_global]
        neg_canon_shas = [seq_sha256(ds.all_seqs[int(g)].strip().upper()) for g in split_f0.neg_canon_global]

        # Collect Wave 1 and Pilot sequences
        wave1_shas: Dict[str, str] = {}
        for fa in sorted((REPO_ROOT / "sequences").glob("*.fasta")):
            for _, s in parse_fasta(fa):
                sc = s.strip().upper()
                wave1_shas[seq_sha256(sc)] = sc
        pilot_shas: Dict[str, str] = {}
        for fa in sorted((ROUND2_DIR / "sequences_pilot").glob("*.fasta")):
            for _, s in parse_fasta(fa):
                sc = s.strip().upper()
                pilot_shas[seq_sha256(sc)] = sc

        # Deduplicate all synthetic sequences for one comprehensive bidirectional MMseqs2 search
        unique_syn_sha_to_seq: Dict[str, str] = {}
        for s, sh in zip(pos_seqs, pos_shas):
            unique_syn_sha_to_seq.setdefault(sh, s)
        for g in pb_te_g:
            s = ds.all_seqs[g].strip().upper()
            unique_syn_sha_to_seq.setdefault(seq_sha256(s), s)
        for g in w55_ev_g:
            s = ds.all_seqs[g].strip().upper()
            unique_syn_sha_to_seq.setdefault(seq_sha256(s), s)
        for g in split_f0.oob_val_syn_global:
            s = ds.all_seqs[int(g)].strip().upper()
            unique_syn_sha_to_seq.setdefault(seq_sha256(s), s)
        for sh, s in wave1_shas.items():
            unique_syn_sha_to_seq.setdefault(sh, s)
        for sh, s in pilot_shas.items():
            unique_syn_sha_to_seq.setdefault(sh, s)

        log(f"  Running bidirectional MMseqs2 (-s 7.5, -e 1e-2, >=25%-ID, uncapped cov, --max-seqs 2000) on {len(unique_syn_sha_to_seq):,} unique synthetic seqs vs {len(aug_viral_targets):,} viral targets...")
        syn_hits_raw = run_mmseqs_search(
            mmseqs_bin,
            list(unique_syn_sha_to_seq.items()),
            aug_viral_targets,
            td,
            "syn_vs_viral",
            min_seq_id=0.25,
            evalue="1e-2",
            sensitivity="7.5",
            max_seqs=2000,
            bidirectional=True,
            threads=threads,
        )

        syn_tv_e1e2_cov50 = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        syn_tv_e1e2_local = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=True)
        syn_tv_e5e2_local = syn_tv_e1e2_local
        syn_tv_id30 = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.30, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        syn_tv_id50 = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.50, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        syn_tv_id70 = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.70, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        syn_tv_id80 = filter_hit_stats(syn_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.80, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        syn_allref_e5e2 = filter_hit_stats(syn_hits_raw, all_viral_ref_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=False)

        # Also check exact active neg_canon_global hits vs true viral
        neg_tv_e1e2_cov50 = sum(1 for sh in neg_canon_shas if sh in nat_tv_e1e2_cov50)
        neg_tv_e1e2_loc = sum(1 for sh in neg_canon_shas if sh in nat_tv_e1e2_local)
        neg_tv_e5e2_loc = sum(1 for sh in neg_canon_shas if sh in nat_tv_e5e2_local)
        neg_w_tv_loc = float(np.sum([w for sh, w in zip(neg_canon_shas, neg_w) if sh in nat_tv_e1e2_local]))
        tot_neg_w = float(np.sum(neg_w))

        pos_tv_c50_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_e1e2_cov50]
        pos_tv_loc1_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_e1e2_local]
        pos_tv_loc5_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_e5e2_local]
        pos_tv_id30_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_id30]
        pos_tv_id50_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_id50]
        pos_tv_id70_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_id70]
        pos_tv_id80_idx = [i for i, sh in enumerate(pos_shas) if sh in syn_tv_id80]
        tot_pos_w = float(np.sum(pos_w))
        pos_w_tv_c50 = float(np.sum([pos_w[i] for i in pos_tv_c50_idx]))
        pos_w_tv_loc1 = float(np.sum([pos_w[i] for i in pos_tv_loc1_idx]))

        log(f"\n  ONE-SIDED TRAINING ASYMMETRY (Active Fold-0 `v3 + add_bg` / Pangram-LoRA Shootout Mix):")
        log(f"    - Active Training NATURALS (N={len(neg_canon_shas):,}, total_w={tot_neg_w:,.1f}):")
        log(f"        * True-Viral hits (e<=1e-2, cov>=50%): {neg_tv_e1e2_cov50:5d} ({100*neg_tv_e1e2_cov50/len(neg_canon_shas):.3f}%)")
        log(f"        * True-Viral hits (e<=1e-2, local>=40aa): {neg_tv_e1e2_loc:5d} ({100*neg_tv_e1e2_loc/len(neg_canon_shas):.3f}%, weight={neg_w_tv_loc:.1f} / {tot_neg_w:.1f} = {100*neg_w_tv_loc/tot_neg_w:.3f}%)")
        log(f"        * True-Viral hits (e<=5e-2, local>=40aa): {neg_tv_e5e2_loc:5d} ({100*neg_tv_e5e2_loc/len(neg_canon_shas):.3f}%)")
        log(f"    - Active Training SYNTHETICS (N={len(pos_shas):,}, total_w={tot_pos_w:,.1f}):")
        log(f"        * True-Viral hits (e<=1e-2, cov>=50%, >=25%ID): {len(pos_tv_c50_idx):5d} ({100*len(pos_tv_c50_idx)/len(pos_shas):.2f}% of seqs | {100*pos_w_tv_c50/tot_pos_w:.2f}% of gradient weight!)")
        log(f"        * True-Viral hits (e<=1e-2, local>=40aa, >=25%ID): {len(pos_tv_loc1_idx):5d} ({100*len(pos_tv_loc1_idx)/len(pos_shas):.2f}% of seqs | {100*pos_w_tv_loc1/tot_pos_w:.2f}% of gradient weight!)")
        log(f"        * True-Viral hits (e<=5e-2, local>=40aa, >=25%ID): {len(pos_tv_loc5_idx):5d} ({100*len(pos_tv_loc5_idx)/len(pos_shas):.2f}%)")
        log(f"        * Identity ladder (e<=1e-2, cov>=50%): >=30%ID={len(pos_tv_id30_idx):,} | >=50%ID={len(pos_tv_id50_idx):,} | >=70%ID={len(pos_tv_id70_idx):,} | >=80%ID={len(pos_tv_id80_idx):,}")

        # Breakdown by conditioning & pool
        log(f"\n  Active Fold-0 Training Synthetic True-Viral Hits by Conditioning:")
        log(f"  {'Conditioning':<14} | {'TrN':>6} | {'TV c50':>7} | {'c50%':>6} | {'TV loc1':>7} | {'loc1%':>6} | {'>=50%ID':>7} | {'>=70%ID':>7} | {'Wt% (c50)':>9}")
        log("  " + "-" * 92)
        cond_summary = {}
        for cond in ("uncond", "structure", "homolog", "ec_tag"):
            idxs = [i for i, c in enumerate(pos_conds) if c == cond]
            if not idxs:
                continue
            n_c50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_cov50)
            n_loc1 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_local)
            n_50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_id50)
            n_70 = sum(1 for i in idxs if pos_shas[i] in syn_tv_id70)
            w_all = sum(pos_w[i] for i in idxs)
            w_c50 = sum(pos_w[i] for i in idxs if pos_shas[i] in syn_tv_e1e2_cov50)
            log(f"  {cond:<14} | {len(idxs):6d} | {n_c50:7d} | {100*n_c50/len(idxs):5.2f}% | {n_loc1:7d} | {100*n_loc1/len(idxs):5.2f}% | {n_50:7d} | {n_70:7d} | {100*w_c50/max(1e-9,w_all):8.2f}%")
            cond_summary[cond] = {"n": len(idxs), "tv_c50": n_c50, "tv_loc1": n_loc1, "tv_id50": n_50, "tv_id70": n_70}

        log(f"\n  Active Fold-0 Training Synthetic True-Viral Hits by Wave/Pool:")
        for pool_nm in ("partb_f0_tr", "w55_mine", "wave6", "wave7", "wave71"):
            idxs = [i for i, p in enumerate(pos_pools) if p == pool_nm]
            if not idxs:
                continue
            n_c50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_cov50)
            n_loc1 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_local)
            n_50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_id50)
            log(f"    - {pool_nm:<14}: N={len(idxs):6d} | TV c50={n_c50:4d} ({100*n_c50/len(idxs):5.2f}%) | TV loc1={n_loc1:4d} ({100*n_loc1/len(idxs):5.2f}%) | >=50%ID={n_50:3d}")

        log(f"\n  Active Fold-0 Training Synthetic True-Viral Hits by Cell (sorted by TV c50%):")
        log(f"  {'Cell':<24} | {'Cond':<9} | {'TrN':>5} | {'TV c50':>6} | {'c50%':>6} | {'TV loc1':>7} | {'>=50%ID':>7} | {'>=70%ID':>7}")
        log("  " + "-" * 86)
        cell_rows = []
        for c in ds.clean_names:
            idxs = [i for i, cn in enumerate(pos_cnames) if cn == c]
            n_c50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_cov50)
            n_loc1 = sum(1 for i in idxs if pos_shas[i] in syn_tv_e1e2_local)
            n_50 = sum(1 for i in idxs if pos_shas[i] in syn_tv_id50)
            n_70 = sum(1 for i in idxs if pos_shas[i] in syn_tv_id70)
            cell_rows.append((c, ds.cells[c].spec.conditioning, len(idxs), n_c50, 100*n_c50/max(1, len(idxs)), n_loc1, n_50, n_70))
        for r in sorted(cell_rows, key=lambda x: (-x[4], -x[3])):
            log(f"  {r[0]:<24} | {r[1]:<9} | {r[2]:5d} | {r[3]:6d} | {r[4]:5.2f}% | {r[5]:7d} | {r[6]:7d} | {r[7]:7d}")

        # Show top high-identity synthetic -> viral examples
        log(f"\n  Top 12 Highest-Identity Active Training Synthetic -> True-Viral Hits (e<=1e-2, cov>=50%):")
        top_syn_hits = sorted(
            [(i, syn_tv_e1e2_cov50[pos_shas[i]]) for i in pos_tv_c50_idx],
            key=lambda x: (-x[1]["fident"], -x[1]["alnlen"]),
        )
        for i, hh in top_syn_hits[:12]:
            tacc = hh["target"].replace("viral_", "").replace("missedviral_", "")
            tm = sprot_meta.get(tacc, {})
            log(
                f"    * {pos_cnames[i]:<22} ({pos_conds[i]:<9}, {pos_pools[i]:<11}) "
                f"-> {hh['target']} (fid={hh['fident']:.2f}, aln={hh['alnlen']}, qcov={hh['qcov']:.2f}, tcov={hh['tcov']:.2f}) "
                f"| {tm.get('os', '?')[:28]} | {tm.get('desc', '')[:38]}"
            )

        # CRITICAL: How much of the CLEAN TRUE-VIRAL HOLDOUT POOL is ALREADY HIT by active Fold-0 training synthetics?
        # Check ALL hits from pos_shas (not just best hit per synthetic!) so we know every viral seq/cluster exposed!
        clean_tv_key_set = {k for k, _ in clean_true_viral_items}
        tv_seq_hit_c50: Set[str] = set()
        tv_seq_hit_loc1: Set[str] = set()
        tv_seq_hit_id50: Set[str] = set()
        tv_seq_hit_uncond_c50: Set[str] = set()
        tv_seq_hit_cond_c50: Set[str] = set()
        tv_clu_hit_c50: Set[str] = set()
        tv_clu_hit_loc1: Set[str] = set()
        tv_clu_hit_id50: Set[str] = set()

        for i, sh in enumerate(pos_shas):
            hlist = syn_hits_raw.get(sh, [])
            is_unc = (pos_conds[i] == "uncond")
            for h in hlist:
                tk = h["target"]
                if tk not in clean_tv_key_set:
                    continue
                if h["evalue"] > 1e-2 or h["alnlen"] < 40 or h["fident"] < 0.25:
                    continue
                tv_seq_hit_loc1.add(tk)
                rep = tv_key_to_rep.get(tk)
                if rep:
                    tv_clu_hit_loc1.add(rep)
                if max(h["qcov"], h["tcov"]) >= 0.50:
                    tv_seq_hit_c50.add(tk)
                    if is_unc:
                        tv_seq_hit_uncond_c50.add(tk)
                    else:
                        tv_seq_hit_cond_c50.add(tk)
                    if rep:
                        tv_clu_hit_c50.add(rep)
                    if h["fident"] >= 0.50:
                        tv_seq_hit_id50.add(tk)
                        if rep:
                            tv_clu_hit_id50.add(rep)

        log(f"\n  EXPOSURE OF CLEAN TRUE-VIRAL HOLDOUT POOL TO ACTIVE FOLD-0 TRAINING SYNTHETICS:")
        log(f"    - Clean True-Viral [50,500] sequences (N={len(clean_tv_key_set):,}):")
        log(f"        * Hit by active train syn (e<=1e-2, cov>=50%, >=25%ID): {len(tv_seq_hit_c50):,} / {len(clean_tv_key_set):,} ({100*len(tv_seq_hit_c50)/len(clean_tv_key_set):.2f}%)")
        log(f"            (by uncond train syn: {len(tv_seq_hit_uncond_c50):,} | by conditioned train syn: {len(tv_seq_hit_cond_c50):,})")
        log(f"        * Hit by active train syn (e<=1e-2, local>=40aa, >=25%ID): {len(tv_seq_hit_loc1):,} / {len(clean_tv_key_set):,} ({100*len(tv_seq_hit_loc1)/len(clean_tv_key_set):.2f}%)")
        log(f"        * Hit at >=50%-ID (cov>=50%): {len(tv_seq_hit_id50):,} / {len(clean_tv_key_set):,} ({100*len(tv_seq_hit_id50)/len(clean_tv_key_set):.2f}%)")
        log(f"    - Clean True-Viral <30%-ID clusters (N={len(tv_clusters):,}):")
        log(f"        * Clusters with >=1 member hit by active train syn (cov>=50%, >=25%ID): {len(tv_clu_hit_c50):,} / {len(tv_clusters):,} ({100*len(tv_clu_hit_c50)/len(tv_clusters):.2f}%)")
        log(f"        * Clusters with >=1 member hit by active train syn (local>=40aa, >=25%ID): {len(tv_clu_hit_loc1):,} / {len(tv_clusters):,} ({100*len(tv_clu_hit_loc1)/len(tv_clusters):.2f}%)")
        log(f"        * Clusters with >=1 member hit at >=50%-ID (cov>=50%): {len(tv_clu_hit_id50):,} / {len(tv_clusters):,} ({100*len(tv_clu_hit_id50)/len(tv_clusters):.2f}%)")
        # Breakdown of exposed clusters by viral group
        log(f"    - Exposed <30%-ID viral clusters by group (cov>=50%, >=25%ID):")
        for grp, tot_g in tv_clu_groups.most_common():
            exp_g = sum(1 for r in tv_clu_hit_c50 if tv_rep_to_group.get(r) == grp)
            log(f"        * {grp:<28}: {exp_g:4d} / {tot_g:4d} ({100*exp_g/max(1,tot_g):5.1f}%)")

        # Also check other synthetic eval/disk pools (Part-B F0 eval, W5.5, OOB, Wave 1, Pilot)
        log(f"\n  Other Synthetic Pools on Disk vs True-Viral (e<=1e-2, cov>=50% / local>=40aa):")
        for lbl, sh_list in (
            ("Part-B Fold-0 eval syn", pb_te_shas),
            ("Clean W5.5 holdout syn", w55_ev_shas),
            ("OOB Val Fold-0 syn", oob_syn_shas),
            ("Wave 1 (`sequences/`)", list(wave1_shas.keys())),
            ("Pilot (`sequences_pilot/`)", list(pilot_shas.keys())),
        ):
            nc50 = sum(1 for sh in sh_list if sh in syn_tv_e1e2_cov50)
            nloc = sum(1 for sh in sh_list if sh in syn_tv_e1e2_local)
            n50 = sum(1 for sh in sh_list if sh in syn_tv_id50)
            log(f"    - {lbl:<28}: N={len(sh_list):5d} | TV c50={nc50:4d} ({100*nc50/max(1,len(sh_list)):5.2f}%) | TV loc1={nloc:4d} ({100*nloc/max(1,len(sh_list)):5.2f}%) | >=50%ID={n50:3d}")

        # Check matched_family_pairs_v3_w71.tsv `hits_viral_ge25` stats vs active pos_canon_global
        mf_tsv = ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"
        mf_vir_all = 0
        mf_vir_cond = 0
        mf_vir_uncond = 0
        mf_vir_in_pos = 0
        mf_vir_cond_in_pos = 0
        mf_vir_uncond_in_pos = 0
        pos_sha_set = set(pos_shas)
        with mf_tsv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if int(row.get("hits_viral_ge25", "0") or "0") == 1:
                    mf_vir_all += 1
                    c_row = row.get("conditioning", "").strip().lower()
                    s_sha = row.get("syn_seq_sha256", "").strip()
                    if c_row == "uncond":
                        mf_vir_uncond += 1
                    else:
                        mf_vir_cond += 1
                    if s_sha in pos_sha_set:
                        mf_vir_in_pos += 1
                        if c_row == "uncond":
                            mf_vir_uncond_in_pos += 1
                        else:
                            mf_vir_cond_in_pos += 1
        log(f"\n  `matched_family_pairs_v3_w71.tsv` rows with `hits_viral_ge25 == 1`:")
        log(f"    - Total manifest rows flagged hits_viral_ge25=1: {mf_vir_all:,} (cond={mf_vir_cond:,}, uncond={mf_vir_uncond:,})")
        log(f"    - Of those, CURRENTLY ACTIVE in Fold-0 `pos_canon_global` (as unpaired y=1 positives!): {mf_vir_in_pos:,} (cond={mf_vir_cond_in_pos:,}, uncond={mf_vir_uncond_in_pos:,})")

        summary["module3"] = {
            "active_neg_n": len(neg_canon_shas),
            "active_neg_tv_e1e2_cov50": neg_tv_e1e2_cov50,
            "active_neg_tv_e1e2_local": neg_tv_e1e2_loc,
            "active_neg_tv_e5e2_local": neg_tv_e5e2_loc,
            "active_pos_n": len(pos_shas),
            "active_pos_tv_e1e2_cov50": len(pos_tv_c50_idx),
            "active_pos_tv_e1e2_local": len(pos_tv_loc1_idx),
            "active_pos_tv_e5e2_local": len(pos_tv_loc5_idx),
            "active_pos_tv_id30": len(pos_tv_id30_idx),
            "active_pos_tv_id50": len(pos_tv_id50_idx),
            "active_pos_tv_id70": len(pos_tv_id70_idx),
            "active_pos_tv_id80": len(pos_tv_id80_idx),
            "active_pos_wt_pct_tv_cov50": 100.0 * pos_w_tv_c50 / tot_pos_w,
            "active_pos_wt_pct_tv_local": 100.0 * pos_w_tv_loc1 / tot_pos_w,
            "by_conditioning": cond_summary,
            "clean_tv_seqs_exposed_c50": len(tv_seq_hit_c50),
            "clean_tv_seqs_exposed_loc1": len(tv_seq_hit_loc1),
            "clean_tv_seqs_exposed_id50": len(tv_seq_hit_id50),
            "clean_tv_clusters_exposed_c50": len(tv_clu_hit_c50),
            "clean_tv_clusters_exposed_loc1": len(tv_clu_hit_loc1),
            "clean_tv_clusters_exposed_id50": len(tv_clu_hit_id50),
            "mf_tsv_hits_viral_in_pos": mf_vir_in_pos,
            "mf_tsv_hits_viral_cond_in_pos": mf_vir_cond_in_pos,
            "mf_tsv_hits_viral_uncond_in_pos": mf_vir_uncond_in_pos,
        }

        # =====================================================================
        # MODULE 4: CONDITIONING TEMPLATES / HOMOLOGS / PDBS / EC CLASSES AUDIT
        # =====================================================================
        log("\n" + "=" * 118)
        log("MODULE 4: CONDITIONING TEMPLATES, HOMOLOG PROMPTS & EC CLASSES (WAVES 2-7.1) VS VIRAL HOLDOUT")
        log("=" * 118)

        tpl_items: Dict[str, Tuple[str, str, str]] = {}  # sha -> (source_tag, acc, seq)
        tpl_acc_viral: List[Tuple[str, str, str]] = []

        def _reg_tpl(src: str, acc: str, seq: str) -> None:
            sc = seq.strip().upper()
            if len(sc) < 30 or any(c not in CANONICAL_AA for c in sc):
                return
            sh = seq_sha256(sc)
            tpl_items.setdefault(sh, (src, acc, sc))
            acc_s = acc.strip()
            a_clean = acc_s.split("|")[1] if "|" in acc_s and len(acc_s.split("|")) >= 3 else (acc_s.split()[0] if acc_s else "")
            if a_clean and (a_clean in true_viral_acc_set or a_clean in prophage_acc_set):
                tpl_acc_viral.append((src, a_clean, sprot_meta.get(a_clean, {}).get("os", "?")))

        # Wave 2 manifest.json + protmamba_clusters.json
        m_json = ROUND2_DIR / "inputs_cache" / "manifest.json"
        if m_json.is_file():
            mj = json.loads(m_json.read_text(encoding="utf-8"))
            for mk, mv in mj.items():
                if isinstance(mv, list):
                    for item in mv:
                        if isinstance(item, dict) and "seq" in item:
                            _reg_tpl(f"w2_manifest:{mk}", str(item.get("acc", item.get("id", ""))), item["seq"])
                elif isinstance(mv, dict):
                    for k2, v2 in mv.items():
                        if isinstance(v2, list):
                            for item in v2:
                                if isinstance(item, dict) and "seq" in item:
                                    _reg_tpl(f"w2_manifest:{mk}:{k2}", str(item.get("acc", item.get("id", ""))), item["seq"])

        pm_json = ROUND2_DIR / "inputs_cache" / "protmamba_clusters.json"
        if pm_json.is_file():
            pj = json.loads(pm_json.read_text(encoding="utf-8"))
            clusters_list = pj if isinstance(pj, list) else pj.get("clusters", list(pj.values()) if isinstance(pj, dict) else [])
            for clu in clusters_list:
                if isinstance(clu, dict):
                    for seq_entry in clu.get("sequences", clu.get("members", clu.get("homologs", []))):
                        if isinstance(seq_entry, dict) and "seq" in seq_entry:
                            _reg_tpl("w2_protmamba_clu", str(seq_entry.get("acc", "")), seq_entry["seq"])
                        elif isinstance(seq_entry, str):
                            _reg_tpl("w2_protmamba_clu", "", seq_entry)

        # Wave 5, 5.5, 6, 7, 7.1 cluster & afdb/struct jsons
        for wdir_nm in ("wave5", "wave55", "wave6", "wave7", "wave71"):
            wdir = ROUND2_DIR / "inputs_cache" / wdir_nm
            if not wdir.is_dir():
                continue
            for jf in sorted(wdir.glob("*.json")):
                if jf.name.startswith("."):
                    continue
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                def _walk(obj: Any, tag: str) -> None:
                    if isinstance(obj, dict):
                        if "seq" in obj and isinstance(obj["seq"], str) and len(obj["seq"]) >= 30:
                            _reg_tpl(tag, str(obj.get("acc", obj.get("uniprot_acc", obj.get("id", "")))), obj["seq"])
                        if "sequence" in obj and isinstance(obj["sequence"], str) and len(obj["sequence"]) >= 30:
                            _reg_tpl(tag, str(obj.get("acc", obj.get("uniprot_acc", obj.get("id", "")))), obj["sequence"])
                        for kk, vv in obj.items():
                            if kk in ("seq", "sequence"):
                                continue
                            if isinstance(vv, (dict, list)):
                                _walk(vv, tag)
                    elif isinstance(obj, list):
                        for item in obj:
                            if isinstance(item, (dict, list)):
                                _walk(item, tag)
                _walk(data, f"{wdir_nm}:{jf.stem}")

        # Also check external_templates_only.fasta
        ext_tpl_fa = NAT_BUILD_DIR / "external_templates_only.fasta"
        if ext_tpl_fa.is_file():
            for h, s in parse_fasta(ext_tpl_fa):
                _reg_tpl("external_templates_only", extract_acc_from_hdr(h), s)

        log(f"  Collected {len(tpl_items):,} unique conditioning template/homolog sequences across Waves 2-7.1.")
        log(f"  Direct accession matches to Swiss-Prot True-Viral / Prophage: {len(tpl_acc_viral)}")
        for x in tpl_acc_viral[:10]:
            log(f"    * {x}")

        tpl_hits_raw = run_mmseqs_search(
            mmseqs_bin,
            [(sh, v[2]) for sh, v in tpl_items.items()],
            aug_viral_targets,
            td,
            "tpl_vs_viral",
            min_seq_id=0.25,
            evalue="1e-2",
            sensitivity="7.5",
            max_seqs=2000,
            bidirectional=True,
            threads=threads,
        )
        tpl_tv_c50 = filter_hit_stats(tpl_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)
        tpl_tv_loc = filter_hit_stats(tpl_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_alnlen=40, min_max_cov=0.0, true_viral_only=True)
        tpl_tv_id50 = filter_hit_stats(tpl_hits_raw, aug_true_viral_keys, evalue_max=1e-2, min_fident=0.50, min_alnlen=40, min_max_cov=0.50, true_viral_only=True)

        src_c50 = Counter(tpl_items[sh][0].split(":")[0] for sh in tpl_tv_c50)
        log(f"  Conditioning template/homolog MMseqs2 hits vs True-Viral (e<=1e-2):")
        log(f"    - cov>=50%, >=25%ID: {len(tpl_tv_c50):,} / {len(tpl_items):,} ({100*len(tpl_tv_c50)/max(1,len(tpl_items)):.2f}%) | by source: {dict(src_c50.most_common())}")
        log(f"    - local>=40aa, >=25%ID: {len(tpl_tv_loc):,} / {len(tpl_items):,} ({100*len(tpl_tv_loc)/max(1,len(tpl_items)):.2f}%)")
        log(f"    - cov>=50%, >=50%ID: {len(tpl_tv_id50):,}")
        for sh, hh in sorted(tpl_tv_c50.items(), key=lambda x: (-x[1]["fident"], -x[1]["alnlen"]))[:10]:
            src, acc, sc = tpl_items[sh]
            tacc = hh["target"].replace("viral_", "").replace("missedviral_", "")
            tm = sprot_meta.get(tacc, {})
            log(f"    * [{src}] acc={acc or '?'} (L={len(sc)}) -> {hh['target']} (fid={hh['fident']:.2f}, aln={hh['alnlen']}) | {tm.get('os','?')[:28]} | {tm.get('desc','')[:35]}")

        summary["module4"] = {
            "unique_templates_checked": len(tpl_items),
            "direct_acc_viral_prophage": len(tpl_acc_viral),
            "tpl_tv_e1e2_cov50": len(tpl_tv_c50),
            "tpl_tv_e1e2_local": len(tpl_tv_loc),
            "tpl_tv_e1e2_id50": len(tpl_tv_id50),
            "by_source_cov50": dict(src_c50),
        }

    # =========================================================================
    # MODULE 5: LOCKBOX HYGIENE CHECK (DID ANY DETECTOR EVER EVALUATE ON VIRAL?)
    # =========================================================================
    log("\n" + "=" * 118)
    log("MODULE 5: LOCKBOX HYGIENE CHECK (VERIFYING NO MODEL EVAL / TUNING ON VIRAL HOLDOUT)")
    log("=" * 118)
    eval_touches = []
    for p in sorted(ROUND2_DIR.glob("*report*.txt")) + sorted(ROUND2_DIR.glob("*/*.txt")):
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "sprot_viral_holdout" in txt or "viral_fpr" in txt.lower() or "viral_stratum" in txt.lower():
            eval_touches.append(str(p.relative_to(REPO_ROOT)))
    log(f"  Reports mentioning viral holdout / viral FPR: {len(eval_touches)}")
    for et in eval_touches:
        log(f"    * {et}")
    summary["module5"] = {"report_mentions": eval_touches}

    log(f"\nCompleted viral holdout forensic audit in {time.time() - t0:.1f}s.")

    rep_path = ROUND2_DIR / "viral_holdout_audit_report.txt"
    json_path = ROUND2_DIR / "viral_holdout_audit_summary.json"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {rep_path} and {json_path}")


if __name__ == "__main__":
    main()
