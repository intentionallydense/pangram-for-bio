#!/usr/bin/env python3
"""Build the unified, jointly <25%-ID-clustered `v4` 5-fold benchmark split (`round2/v4_split/`).

Fixes every split-level failure identified in the v3 audit before the multi-backbone shootout,
iso-compute sweeps, and generalization experiments:
  1. Single unified corpus across ALL 31 cells & ALL waves (Part-B + W5.5 + W6 + W7 + W7.1)
     plus ALL unbiased naturals (`Nat12k` + `AuxV26` clean = ~36.4k) plus training-only
     matched-family naturals (`MF_v3_w71` net-new).
     - Eliminates tiny N=40/fold Part-B cells (all 31 cells now ~85-1,100 seqs/fold).
     - Eliminates W5.5's 18-cell / 5-architecture blind spot.
     - Eliminates within-cell old-eval vs new-train drift (AUC ~0.70-0.74 -> ~0.50).
     - Expands per-fold eval naturals 3x (~2,400 -> ~7,250; ~1,110-2,950/stratum), cutting
       natural-tail threshold variance 3x and slashing 4-backbone MDEs.
  2. Purely deterministic, zero-leakage Q(L) selection for Wave-7.1 ZymCTRL (removes the
     `hits_syn_nat12k` / `hits_viral_ge25` sort-key peeking in `w71_zymctrl_ql_keep_manifest.tsv`).
  3. Symmetric viral lockbox scrubbing: excludes BOTH synthetics AND naturals hitting
     `sprot_viral_holdout_ref.fasta` (`>=25%-ID`, `e<=1e-2`, `max(qcov, tcov)>=0.50`) or
     flagged `hits_viral_ge25==1`, eliminating the 2,727-vs-0 viral-family FP landmine.
  4. Construct-normalized interior-trimmed exact deduplication (`normalize_construct_seq(s)[10:-5]`).
  5. Joint connected-component clustering over ALL active sequences (`syn ∪ bg_nat ∪ mf_train_only`)
     using:
       - All-vs-all MMseqs2 (`-s 7.5 -e 1e-2 --min-seq-id 0.25`, `cov>=0.50`)
       - Exact shared `(template_kind, template_id)` across all FASTA headers + manifests
         (`pdb`, `ctx`, `ec`)
       - Matched-family `(syn, nat)` pairs
     Every component is assigned atomically to one `(fold ∈ 0..4, subfold ∈ {0, 1})` shard
     (10 disjoint `<25%-ID` shards total), guaranteeing 0.00% train/OOB/test leakage across
     all four class pairs (syn-syn, syn-nat, nat-nat, nat-syn) and 0.00% exact-template leak.
  6. Clean LOAO, Strict-LOFO, and Strict-LOCO protocols with ZERO `AuxV26` amputation and
     ZERO cross-architecture homology/template leakage into held-out folds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import train_lora_detector_v2_6 as v26  # noqa: E402
import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from build_clean_w55_holdout_manifest import find_mmseqs_binary  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402

SEED = 42
N_FOLDS = 5
N_SUBFOLDS = 2
N_SHARDS = N_FOLDS * N_SUBFOLDS  # 10 disjoint <25%-ID component shards

ESM_LINEAGE_ARCHS: Set[str] = {"ESM-3", "ESM-IF1", "DPLM", "DPLM-2", "Saprot"}
PROGEN_LINEAGE_ARCHS: Set[str] = {"ProGen2", "ProGen3"}

NAT_STRATA_ORDER: Tuple[str, ...] = (
    "Pre2021_InDist",
    "Post2021_Temporal",
    "DarkMatter_Metagenomic",
    "Excised_Domains",
)

W72_STEM_TO_CELL: Dict[str, str] = {
    "w72_poet2_struct": "poet2_struct",
    "w72_esm_if1": "ESM-IF1",
    "w72_dplm2_invfold": "dplm2_650m_invfold",
    "w72_esm3": "ESM-3_Open",
    "w72_saprot": "Saprot",
    "w72_proteinmpnn": "ProteinMPNN",
    "w72_poet2_homolog": "poet2_homolog",
    "w72_dayhoff_3b_homolog": "dayhoff_3b_homolog",
    "w72_protmamba_qlfix": "protmamba_qlfix",
    "w72_dplm2_650m_uncond": "dplm2_650m_uncond",
    "w72_dplm2_650m_uncond_soft": "dplm2_650m_uncond_soft",
    "w72_zymctrl_base": "zymctrl_base",
    "w72_zymctrl_fulldist": "zymctrl_fulldist",
}

# Strictly-clean generalization protocol definitions (zero same-arch leak where marked strict)
V4_GENERALIZATION_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    # Single-architecture Leave-One-Architecture-Out (unseen arch + <25%-ID unseen families!)
    "loao_PoET-2": {"kind": "loao", "held_out_archs": ["PoET-2"], "eval_cells_filter": None},
    "loao_EvoDiff": {"kind": "loao", "held_out_archs": ["EvoDiff"], "eval_cells_filter": None},
    "loao_Dayhoff": {"kind": "loao", "held_out_archs": ["Dayhoff"], "eval_cells_filter": None},
    "loao_ProtMamba": {"kind": "loao", "held_out_archs": ["ProtMamba"], "eval_cells_filter": None},
    "loao_ProGen3": {"kind": "loao", "held_out_archs": ["ProGen3"], "eval_cells_filter": None},
    "loao_ESM-IF1": {"kind": "loao", "held_out_archs": ["ESM-IF1"], "eval_cells_filter": None},
    "loao_ProteinMPNN": {"kind": "loao", "held_out_archs": ["ProteinMPNN"], "eval_cells_filter": None},
    "loao_DPLM-2": {"kind": "loao", "held_out_archs": ["DPLM-2"], "eval_cells_filter": None},
    # Strict Leave-One-Family-Out (ZERO exact-arch overlap in train!)
    "lofo_structure_strict": {
        "kind": "lofo_strict",
        "held_out_archs": ["ESM-IF1", "ProteinMPNN", "Saprot", "ESM-3", "PoET-2", "DPLM-2"],
        "eval_conditioning_filter": ["structure"],
        "note": "All structure-capable architectures removed from training; evaluated on all 6 structure cells (0% same-arch in train).",
    },
    "lofo_structure_pure_invfold": {
        "kind": "lofo_strict",
        "held_out_archs": ["ESM-IF1", "ProteinMPNN", "Saprot", "ESM-3"],
        "eval_conditioning_filter": ["structure"],
        "note": "All dedicated structure/inverse-folding architectures held out (0% same-arch in train); multimodal PoET-2/DPLM-2 remain.",
    },
    "lofo_ssm_strict": {
        "kind": "lofo_strict",
        "held_out_archs": ["Dayhoff", "ProtMamba"],
        "eval_conditioning_filter": None,
        "note": "All SSM/Hybrid architectures held out (0% same-arch in train).",
    },
    "lofo_diffusion_strict": {
        "kind": "lofo_strict",
        "held_out_archs": ["EvoDiff", "DPLM", "DPLM-2"],
        "eval_conditioning_filter": None,
        "note": "All discrete/multimodal diffusion architectures held out (0% same-arch in train).",
    },
    "lofo_esm_lineage_strict": {
        "kind": "lofo_strict",
        "held_out_archs": ["ESM-3", "ESM-IF1", "DPLM", "DPLM-2", "Saprot"],
        "eval_conditioning_filter": None,
        "note": "All ESM-lineage generator architectures held out (checks ESM detector home-field advantage).",
    },
    "lofo_progen_lineage_strict": {
        "kind": "lofo_strict",
        "held_out_archs": ["ProGen2", "ProGen3"],
        "eval_conditioning_filter": None,
        "note": "All ProGen-lineage generator architectures held out (checks ProGen3 detector home-field advantage).",
    },
    # Strict vs Within-Arch Cross-Conditioning Leave-One-Conditioning-Out
    "loco_homolog_strict": {
        "kind": "loco_strict",
        "held_out_archs": ["ProtMamba", "PoET-2", "Dayhoff"],
        "eval_conditioning_filter": ["homolog"],
        "note": "Strict unseen-arch + unseen-conditioning: all 3 homolog-capable archs removed from train; evaluated on the 3 homolog cells.",
    },
    "loco_homolog_within_arch": {
        "kind": "loco_within_arch",
        "held_out_cells": ["protmamba_qlfix", "poet2_homolog", "dayhoff_3b_homolog"],
        "eval_conditioning_filter": ["homolog"],
        "note": "Cross-conditioning only (PoET-2/Dayhoff uncond+struct stay in train; labeled transparently).",
    },
    "loco_ec_tag_strict": {
        "kind": "loco_strict",
        "held_out_archs": ["ZymCTRL"],
        "eval_conditioning_filter": ["ec_tag"],
        "note": "Strict unseen-arch + unseen-conditioning for EC-tag generation.",
    },
}


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def norm_trim_sha256(seq: str) -> str:
    ns = normalize_construct_seq(seq.strip().upper())
    core = ns[10:-5] if len(ns) > 25 else ns
    return hashlib.sha256(core.encode("utf-8")).hexdigest()


def family_group_for_arch(arch: str) -> str:
    if not arch:
        return ""
    if arch in ESM_LINEAGE_ARCHS:
        return "esm_lineage"
    if arch in PROGEN_LINEAGE_ARCHS:
        return "progen_lineage"
    return "neutral_other"


def parse_fasta_records(path: Path) -> List[Tuple[str, str]]:
    recs: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    buf: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None and buf:
                    recs.append((hdr, "".join(buf).upper()))
                hdr = line[1:]
                buf = []
            else:
                buf.append(line)
    if hdr is not None and buf:
        recs.append((hdr, "".join(buf).upper()))
    return recs


def extract_templates_from_header(hdr: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    m = re.search(r"(?:pdb|tmpl|template|backbone|struct)=(?:AF-)?([A-Za-z0-9_.-]+)", hdr)
    if m:
        tid = re.sub(r"-F\d+-model_v\d+.*$", "", m.group(1))
        out.append(("pdb", tid))
    m = re.search(r"(?:EC|ec)=([0-9]+\.[0-9]+\.[0-9]+\.[0-9n-]+)", hdr)
    if m:
        out.append(("ec", m.group(1)))
    m = re.search(r"ctx=([A-Za-z0-9_.-]+)", hdr)
    if m:
        out.append(("ctx", m.group(1)))
    return out


def extract_natural_accessions_from_header(hdr: str) -> List[Tuple[str, str]]:
    """Extract canonical accession / PDB template IDs from natural FASTA headers so exact-parent
    `(syn, nat)` pairs sharing a UniProt/AFDB/PDB accession are linked even if omitted from the MF TSV."""
    out: List[Tuple[str, str]] = []
    for pat in (
        r"(?:^|\s)acc=([A-Za-z0-9_.-]+)",
        r"(?:^|\s)template=([A-Za-z0-9_.-]+)",
        r"(?:^|\s)pdb=(?:AF-)?([A-Za-z0-9_.-]+)",
    ):
        m = re.search(pat, hdr)
        if not m:
            continue
        tid = re.sub(r"^(?:WT|UNC)_", "", m.group(1))
        tid = re.sub(r"-F\d+-model_v\d+.*$", "", tid)
        if not tid or tid.startswith(("AuxNat", "Natural", "MatchedNat")):
            continue
        out.append(("acc", tid))
    return out


def build_natural_accession_index(nat_fastas: Sequence[Path]) -> Dict[str, Set[Tuple[str, str]]]:
    """Scan natural input FASTAs to map each natural sequence SHA -> exact `("acc", tid)` keys."""
    sha_to_acc: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for fp in nat_fastas:
        if not fp.is_file():
            continue
        for hdr, seq in parse_fasta_records(fp):
            accs = extract_natural_accessions_from_header(hdr)
            if accs:
                sha_to_acc[seq_sha256(seq)].update(accs)
    return sha_to_acc


def build_header_template_index() -> Dict[str, Set[Tuple[str, str]]]:
    """Scan all synthetic FASTAs on disk to recover exact (pdb, ec, ctx) template IDs per sequence SHA."""
    fasta_dirs = [
        REPO_ROOT / "sequences",
        REPO_ROOT / "sequences_round2",
        REPO_ROOT / "sequences_wave3",
        REPO_ROOT / "sequences_wave4_filtered",
        REPO_ROOT / "sequences_wave5_filtered",
        REPO_ROOT / "sequences_wave55_filtered",
        REPO_ROOT / "sequences_wave6_filtered",
        REPO_ROOT / "sequences_wave7_filtered",
        REPO_ROOT / "sequences_wave71_filtered",
        REPO_ROOT / "sequences_wave72_filtered",
        ROUND2_DIR / "sequences_pilot",
    ]
    sha_to_tmpls: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for d in fasta_dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.fasta")):
            for hdr, seq in parse_fasta_records(fp):
                tmpls = extract_templates_from_header(hdr)
                if tmpls:
                    sh = seq_sha256(seq)
                    sha_to_tmpls[sh].update(tmpls)
    return sha_to_tmpls


def select_clean_ql_zymctrl_shas(
    prior_lens_by_cell: Dict[str, np.ndarray],
    w71_dir: Path,
    nat_cdf: np.ndarray,
    viral_excluded_shas: Set[str],
    seen_seqs: Set[str],
    w72_dir: Optional[Path] = None,
    max_ks_base: float = 0.045,
    max_ks_fulldist: float = 0.045,
) -> Dict[str, Set[str]]:
    """Leak-free, purely length-balanced Wave-7.2 + Wave-7.1 ZymCTRL selector.

    Unlike `w71_zymctrl_ql_keep_manifest.tsv` (which prioritized by `hits_syn_nat12k` and
    `pre_ql_clean_pair`), this sorts within each length bin purely by `(wave_prio, seq_sha256, idx)`
    AFTER symmetric viral exclusion, targeting the exact stratum-balanced viral-clean `bg_nat` CDF.
    """
    Ls = np.arange(50, 501)
    assert len(nat_cdf) == len(Ls)
    keep_by_cell: Dict[str, Set[str]] = {}

    for cell, f71, f72, req_eps in (
        ("zymctrl_base", "w71_zymctrl_base.fasta", "w72_zymctrl_base.fasta", max_ks_base),
        ("zymctrl_fulldist", "w71_zymctrl_fulldist.fasta", "w72_zymctrl_fulldist.fasta", max_ks_fulldist),
    ):
        prior_lens = prior_lens_by_cell.get(cell, np.empty(0, dtype=np.int32))
        elig_by_len: Dict[int, List[Tuple[int, str, int, str]]] = defaultdict(list)
        local_seen: Set[str] = set()
        sources: List[Tuple[int, Path, bool]] = []
        if w72_dir is not None and (w72_dir / f72).is_file():
            sources.append((0, w72_dir / f72, True))
        if (w71_dir / f71).is_file():
            sources.append((1, w71_dir / f71, False))
        for w_prio, fp, check_norm45 in sources:
            for idx, (_hdr, seq) in enumerate(parse_fasta_records(fp)):
                if not base.is_valid_synthetic_seq(seq) or not (50 <= len(seq) <= 500):
                    continue
                if check_norm45 and len(normalize_construct_seq(seq)) < 45:
                    continue
                if seq in seen_seqs or seq in local_seen:
                    continue
                sh = seq_sha256(seq)
                if sh in viral_excluded_shas:
                    continue
                local_seen.add(seq)
                elig_by_len[len(seq)].append((w_prio, sh, idx, seq))

        # Pure deterministic (wave72-first, SHA) sort — ZERO test-fold or lockbox peeking!
        for L_val in elig_by_len:
            elig_by_len[L_val].sort(key=lambda t: (t[0], t[1], t[2]))

        p_cum = np.array([int(np.sum(prior_lens <= L)) for L in Ls], dtype=np.int32)
        w_cnt = np.array([len(elig_by_len.get(int(L), [])) for L in Ls], dtype=np.int32)
        total_elig = int(w_cnt.sum())

        def _solve(eps: float, keep_all_short_lt: int = 225) -> Optional[Tuple[List[int], float]]:
            min_short_k = int(sum(w_cnt[i] for i in range(len(Ls)) if Ls[i] < keep_all_short_lt))
            for k in range(total_elig, min_short_k - 1, -1):
                N = len(prior_lens) + k
                if N == 0:
                    continue
                lo = np.ceil(N * (nat_cdf - eps) - 1e-9).astype(int) - p_cum
                hi = np.floor(N * (nat_cdf + eps) + 1e-9).astype(int) - p_cum
                cur_lo, cur_hi = 0, 0
                bounds: List[Tuple[int, int]] = []
                ok = True
                for i in range(len(Ls)):
                    step_lo = cur_lo + int(w_cnt[i]) if Ls[i] < keep_all_short_lt else cur_lo
                    step_hi = cur_hi + int(w_cnt[i])
                    n_lo = max(step_lo, int(lo[i]))
                    n_hi = min(step_hi, int(hi[i]))
                    if n_lo > n_hi:
                        ok = False
                        break
                    bounds.append((n_lo, n_hi))
                    cur_lo, cur_hi = n_lo, n_hi
                if not ok or not (cur_lo <= k <= cur_hi):
                    continue
                # Backtrack DP for exact per-length takes
                takes = [0] * len(Ls)
                rem = k
                for i in range(len(Ls) - 1, -1, -1):
                    prev_lo, prev_hi = (0, 0) if i == 0 else bounds[i - 1]
                    min_t = int(w_cnt[i]) if Ls[i] < keep_all_short_lt else 0
                    t_i = max(min_t, rem - prev_hi)
                    t_i = min(int(w_cnt[i]), t_i)
                    takes[i] = t_i
                    rem -= t_i
                assert rem == 0
                comb_cum = p_cum + np.cumsum(takes)
                ks_val = float(np.max(np.abs(comb_cum / float(N) - nat_cdf)))
                return takes, ks_val
            return None

        sol = None
        eps_try = req_eps
        used_keep_short = 225
        while sol is None and eps_try <= 0.25:
            sol = _solve(eps_try, keep_all_short_lt=225)
            if sol is None:
                eps_try = round(eps_try + 0.002, 4)
        assert sol is not None, f"Failed to Q(L)-balance {cell}"
        takes, ks_val = sol
        kept: Set[str] = set()
        for i, L_val in enumerate(Ls):
            for _wp, sh, _idx, _seq in elig_by_len.get(int(L_val), [])[: takes[i]]:
                kept.add(sh)
        keep_by_cell[cell] = kept
        print(
            f"  [Clean-QL {cell}] kept={len(kept)}/{total_elig} non-viral W7.2+W7.1 seqs "
            f"(prior={len(prior_lens)}, combined_KS={ks_val:.4f}, eps={eps_try:.3f}, keep_short_lt={used_keep_short}, pure SHA sort)",
            flush=True,
        )
    return keep_by_cell


def run_mmseqs_search_cached(
    mmseqs_bin: Path,
    q_seqs: Sequence[str],
    t_seqs: Sequence[str],
    cache_tsv: Path,
    work_dir: Path,
    tag: str,
    min_id: float = 0.25,
    evalue: str = "5e-2",
    cov: float = 0.50,
    cov_mode: int = 0,
    sensitivity: float = 7.5,
    alignment_mode: int = 3,
    max_seqs: int = 2000,
    threads: int = 8,
    self_search: bool = False,
) -> Path:
    """Run MMseqs2 search (saving query,target,fident,alnlen,evalue,qcov,tcov) with disk caching.

    Uses `--alignment-mode 3` by default so exact Smith-Waterman backtrace `fident` matches `easy-search`
    (mode 2 approximates identity from raw scores and silently misses 25-35%-ID homologs!).
    """
    if cache_tsv.is_file() and cache_tsv.stat().st_size > 0:
        print(f"  [MMseqs2 cache hit] {tag} -> {cache_tsv}", flush=True)
        return cache_tsv

    cache_tsv.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"v4mm_{tag}_", dir=str(work_dir)) as td_s:
        td = Path(td_s)
        q_fa = td / "q.fasta"
        with q_fa.open("w", encoding="utf-8") as fh:
            for i, s in enumerate(q_seqs):
                fh.write(f">{i}\n{s}\n")
        q_db = td / "q_db"
        subprocess.run([str(mmseqs_bin), "createdb", str(q_fa), str(q_db)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if self_search:
            t_db = q_db
        else:
            t_fa = td / "t.fasta"
            with t_fa.open("w", encoding="utf-8") as fh:
                for i, s in enumerate(t_seqs):
                    fh.write(f">{i}\n{s}\n")
            t_db = td / "t_db"
            subprocess.run([str(mmseqs_bin), "createdb", str(t_fa), str(t_db)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        res_db = td / "res_db"
        tmp_mm = td / "tmp"
        tmp_mm.mkdir()
        cmd = [
            str(mmseqs_bin),
            "search",
            str(q_db),
            str(t_db),
            str(res_db),
            str(tmp_mm),
            "-s",
            str(sensitivity),
            "-e",
            str(evalue),
            "--min-seq-id",
            str(min_id),
            "--alignment-mode",
            str(alignment_mode),
            "--max-seqs",
            str(max_seqs),
            "--threads",
            str(threads),
        ]
        if cov > 0.0:
            cmd.extend(["-c", str(cov), "--cov-mode", str(cov_mode)])
        print(
            f"  [MMseqs2 run] {tag}: Q={len(q_seqs):,} x T={len(t_seqs):,} "
            f"(-s {sensitivity} -e {evalue} --min-seq-id {min_id} --alignment-mode {alignment_mode} -c {cov} --cov-mode {cov_mode})...",
            flush=True,
        )
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        tmp_out = cache_tsv.with_suffix(".tmp.tsv")
        subprocess.run(
            [
                str(mmseqs_bin),
                "convertalis",
                str(q_db),
                str(t_db),
                str(res_db),
                str(tmp_out),
                "--format-output",
                "query,target,fident,alnlen,evalue,qcov,tcov",
                "--threads",
                str(threads),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(tmp_out, cache_tsv)
    print(f"  [MMseqs2 done] {tag} in {time.time() - t0:.1f}s -> {cache_tsv}", flush=True)
    return cache_tsv


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def summarize_components(uf: UnionFind, n: int, label: str) -> Dict[str, Any]:
    comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    sizes = sorted((len(v) for v in comps.values()), reverse=True)
    n_single = sum(1 for s in sizes if s == 1)
    n_ge10 = sum(1 for s in sizes if s >= 10)
    n_ge100 = sum(1 for s in sizes if s >= 100)
    n_ge1000 = sum(1 for s in sizes if s >= 1000)
    print(
        f"  [Components: {label}] N_nodes={n:,} | N_comps={len(sizes):,} | "
        f"singletons={n_single:,} ({100*n_single/max(1,n):.1f}%) | "
        f"top10={sizes[:10]} | >=10:{n_ge10}, >=100:{n_ge100}, >=1000:{n_ge1000}",
        flush=True,
    )
    return {
        "n_nodes": n,
        "n_components": len(sizes),
        "n_singletons": n_single,
        "max_component_size": sizes[0] if sizes else 0,
        "top20_sizes": sizes[:20],
        "n_ge10": n_ge10,
        "n_ge100": n_ge100,
        "n_ge1000": n_ge1000,
    }


def _pack_subset_into_bins(
    records: List[Dict[str, Any]],
    comp_members: Dict[int, List[int]],
    comp_ids: List[int],
    cell_names: List[str],
    n_bins: int,
    seed: int,
) -> Dict[int, int]:
    """Pack a set of components into `n_bins` balanced bins optimizing:
      - 31 synthetic cell counts (w=2.0)
      - 4 unbiased `bg_nat` strata (w=6.0)
      - `mf_train_only` total (w=1.5)
      - Per-`(cell, wave)` counts (w=0.4) to equalize wave mixes within every cell
      - Global quadratic component-size mass `sum(S_k^2)` (w=8.0) so Kish `N_eff` is equalized
        and mega-components never pile into the same fold!
      - Per-cell quadratic component-size mass `sum(s_{k,c}^2)` (w=2.0) so mode-collapsed
        cell clusters (`progen2_xlarge_base`, `dplm2_650m_uncond*`) spread evenly across bins.
    """
    def _wave_grp(w: str) -> str:
        return "w55" if w in ("w55_mine", "w55_eval") else w

    cell_to_dim = {c: i for i, c in enumerate(cell_names)}
    st_to_dim = {st: len(cell_names) + i for i, st in enumerate(NAT_STRATA_ORDER)}
    mf_dim = len(cell_names) + len(NAT_STRATA_ORDER)
    cw_counts: Counter = Counter()
    nw_counts: Counter = Counter()
    for cid in comp_ids:
        for idx in comp_members[cid]:
            r = records[idx]
            if r["role"] == "syn":
                cw_counts[(r["cell"], _wave_grp(r["wave"]))] += 1
            elif r["role"] == "bg_nat":
                nw_counts[(r["nat_stratum"], r["wave"])] += 1
    active_cws = sorted(k for k, v in cw_counts.items() if v >= 15)
    cw_to_dim = {k: mf_dim + 1 + i for i, k in enumerate(active_cws)}
    active_nws = sorted(k for k, v in nw_counts.items() if v >= 15)
    nw_base = mf_dim + 1 + len(active_cws)
    nw_to_dim = {k: nw_base + i for i, k in enumerate(active_nws)}
    # Append global squared-size dim and per-cell squared-size dims
    sq_glob_dim = nw_base + len(active_nws)
    sq_cell_base = sq_glob_dim + 1
    n_dims = sq_cell_base + len(cell_names)

    comp_vecs: Dict[int, Dict[int, float]] = {}
    totals = np.zeros(n_dims, dtype=np.float64)
    for cid in comp_ids:
        vec: Dict[int, float] = defaultdict(float)
        cell_cnt_local: Counter = Counter()
        mems = comp_members[cid]
        for idx in mems:
            rec = records[idx]
            role = rec["role"]
            if role == "syn":
                c = rec["cell"]
                d_c = cell_to_dim[c]
                vec[d_c] += 1.0
                totals[d_c] += 1.0
                cell_cnt_local[c] += 1
                cw_k = (c, _wave_grp(rec["wave"]))
                if cw_k in cw_to_dim:
                    d_cw = cw_to_dim[cw_k]
                    vec[d_cw] += 1.0
                    totals[d_cw] += 1.0
            elif role == "bg_nat":
                d_s = st_to_dim[rec["nat_stratum"]]
                vec[d_s] += 1.0
                totals[d_s] += 1.0
                nw_k = (rec["nat_stratum"], rec["wave"])
                if nw_k in nw_to_dim:
                    d_nw = nw_to_dim[nw_k]
                    vec[d_nw] += 1.0
                    totals[d_nw] += 1.0
            elif role == "mf_train_only":
                vec[mf_dim] += 1.0
                totals[mf_dim] += 1.0
        # Global squared component size (only meaningful for size >= 2, but exact for all)
        s2 = float(len(mems) ** 2)
        vec[sq_glob_dim] = s2
        totals[sq_glob_dim] += s2
        for c, cnt in cell_cnt_local.items():
            if cnt >= 2:
                d_sqc = sq_cell_base + cell_to_dim[c]
                c2 = float(cnt ** 2)
                vec[d_sqc] = c2
                totals[d_sqc] += c2
        comp_vecs[cid] = dict(vec)

    dim_weights = np.full(n_dims, 2.0, dtype=np.float64)
    for i in range(len(NAT_STRATA_ORDER)):
        dim_weights[len(cell_names) + i] = 6.0
    dim_weights[mf_dim] = 1.5
    for i in range(len(active_cws)):
        dim_weights[mf_dim + 1 + i] = 0.4
    for i in range(len(active_nws)):
        dim_weights[nw_base + i] = 3.0
    dim_weights[sq_glob_dim] = 8.0
    for i in range(len(cell_names)):
        dim_weights[sq_cell_base + i] = 2.0

    targets = totals / float(n_bins)
    inv_scale = np.where(targets > 0, dim_weights / np.maximum(targets, 1.0), 0.0)

    rng = np.random.RandomState(seed)
    tie_keys = {cid: float(rng.random()) for cid in comp_ids}
    comp_ids_sorted = sorted(comp_ids, key=lambda cid: (-len(comp_members[cid]), tie_keys[cid]))

    bin_loads = np.zeros((n_bins, n_dims), dtype=np.float64)
    comp_to_bin: Dict[int, int] = {}

    for cid in comp_ids_sorted:
        vec = comp_vecs[cid]
        if not vec:
            best_b = int(np.argmin(bin_loads.sum(axis=1)))
            comp_to_bin[cid] = best_b
            continue
        dims = np.array(list(vec.keys()), dtype=np.int64)
        vals = np.array(list(vec.values()), dtype=np.float64)
        cur = bin_loads[:, dims]
        tgt = targets[dims]
        w_sc = inv_scale[dims]
        diff = cur - tgt[None, :]
        denom = np.maximum(tgt[None, :], 1.0)
        delta = np.sum((w_sc[None, :] / denom) * vals[None, :] * (2.0 * diff + vals[None, :]), axis=1)
        # Seeded tiny jitter breaks exact ties randomly across bins instead of favoring bin 0!
        best_b = int(np.argmin(delta + rng.uniform(0.0, 1e-12, size=n_bins)))
        bin_loads[best_b, dims] += vals
        comp_to_bin[cid] = best_b

    return comp_to_bin


def assign_components_to_shards(
    records: List[Dict[str, Any]],
    comp_members: Dict[int, List[int]],
    cell_names: List[str],
    n_folds: int = N_FOLDS,
    n_subfolds: int = N_SUBFOLDS,
    seed: int = SEED,
) -> Dict[int, int]:
    """Two-stage hierarchical `N_eff`-balanced packing into `n_folds x n_subfolds` disjoint shards.

    Stage 1 packs all components into `n_folds` (5) balanced folds, explicitly balancing global &
    per-cell Kish `N_eff` (`sum(c^2)`) plus all 31 cells, 4 natural strata, and per-`(cell, wave)` mixes.
    Stage 2 splits each fold's components into `n_subfolds` (2) balanced subfolds (`shard = 2*fold + sub`).
    """
    all_cids = sorted(comp_members.keys())
    comp_to_fold = _pack_subset_into_bins(records, comp_members, all_cids, cell_names, n_bins=n_folds, seed=seed)
    cids_by_fold: Dict[int, List[int]] = defaultdict(list)
    for cid, f in comp_to_fold.items():
        cids_by_fold[f].append(cid)

    comp_to_shard: Dict[int, int] = {}
    for f in range(n_folds):
        sub_map = _pack_subset_into_bins(
            records, comp_members, cids_by_fold[f], cell_names, n_bins=n_subfolds, seed=seed + 100 + f
        )
        for cid, sub in sub_map.items():
            comp_to_shard[cid] = f * n_subfolds + sub
    return comp_to_shard


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified jointly <25%-ID-clustered v4.1 5-fold split.")
    ap.add_argument("--out-dir", type=str, default=str(ROUND2_DIR / "v4_split"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-seq-id", type=float, default=0.25)
    ap.add_argument("--evalue", type=str, default="5e-2")
    ap.add_argument("--cov", type=float, default=0.50)
    ap.add_argument("--cov-mode", type=int, default=0, choices=(0, 2),
                    help="MMseqs2 cov-mode for all-vs-all graph: 0=bidir (min(qcov,tcov)>=c, avoids multi-domain chaining hairballs), 2=one-sided (max(qcov,tcov)>=c).")
    ap.add_argument("--high-id-onesided-thresh", type=float, default=0.50,
                    help="Tiered 1-sided edge threshold when cov_mode=0: also link any pair with fident>=thresh & max(qcov,tcov)>=cov to eliminate truncated-copy / excised-domain-to-parent leaks without hairballs (default 0.50).")
    ap.add_argument("--strong-onesided-id", type=float, default=0.30,
                    help="Strong partial-domain 1-sided identity floor paired with --strong-onesided-evalue (default 0.30; set >=1.0 to disable).")
    ap.add_argument("--strong-onesided-evalue", type=float, default=1e-15,
                    help="Strong partial-domain 1-sided E-value cutoff paired with --strong-onesided-id (default 1e-15).")
    ap.add_argument("--cap-cell-comp-k", type=int, default=5,
                    help="Max sequences kept per (cell, component) for mode-collapsed cells listed in --cap-cells (default 5; <=0 disables).")
    ap.add_argument("--cap-cells", type=str, default="dplm2_650m_uncond,dplm2_650m_uncond_soft",
                    help="Comma-separated cell names subject to --cap-cell-comp-k.")
    ap.add_argument("--version-tag", type=str, default="v4.4",
                    help="Split version string recorded in metadata & provenance (default v4.4).")
    ap.add_argument("--viral-cov", type=float, default=0.30,
                    help="Symmetric viral scrub coverage threshold max(qcov,tcov)>=viral_cov (default 0.30 = c30).")
    ap.add_argument("--viral-evalue", type=str, default="5e-2",
                    help="Symmetric viral scrub E-value threshold (default 5e-2).")
    ap.add_argument("--dry-run-graph", action="store_true",
                    help="Only run viral screen + all-vs-all MMseqs2 graph and report component stats without writing final split.")
    ap.add_argument("--natural-fasta", type=str, default=str(ROUND2_DIR / "natural_strata_12k.fasta"))
    ap.add_argument("--aux-natural-fasta", type=str, default=str(ROUND2_DIR / "natural_aux_hardmine_v26.fasta"))
    ap.add_argument("--aux-v26-strict-excl-tsv", type=str, default=str(ROUND2_DIR / "aux_v26_strict_exclusions.tsv"))
    ap.add_argument("--matched-family-pairs-tsv", type=str, default=str(ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"))
    ap.add_argument("--matched-family-nat-fasta", type=str, default=str(ROUND2_DIR / "natural_matched_family_v3_w71.fasta"))
    ap.add_argument("--viral-ref-fasta", type=str, default=str(ROUND2_DIR / ".natural_build" / "viral_ref_sprot_clean.fasta"))
    ap.add_argument("--viral-large-ref-fasta", type=str, default=str(ROUND2_DIR / ".natural_build" / "viral_ref_large_nr90.fasta"))
    ap.add_argument("--wave5-dir", type=str, default=str(REPO_ROOT / "sequences_wave5_filtered"))
    ap.add_argument("--wave55-dir", type=str, default=str(REPO_ROOT / "sequences_wave55_filtered"))
    ap.add_argument("--wave6-dir", type=str, default=str(REPO_ROOT / "sequences_wave6_filtered"))
    ap.add_argument("--wave7-dir", type=str, default=str(REPO_ROOT / "sequences_wave7_filtered"))
    ap.add_argument("--wave71-dir", type=str, default=str(REPO_ROOT / "sequences_wave71_filtered"))
    ap.add_argument("--wave72-dir", type=str, default=str(REPO_ROOT / "sequences_wave72_filtered"))
    ap.add_argument("--wave72-inputs-dir", type=str, default=str(ROUND2_DIR / "inputs_cache" / "wave72"))
    ap.add_argument("--w7-protmamba-keep-manifest", type=str, default=str(ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "_mmseqs_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_binary()

    print("=" * 100, flush=True)
    print("STEP 1: LOAD FULL CANDIDATE CORPUS (ALL 31 CELLS x ALL WAVES + NAT12K + AUXV26 + MF_V3_W71)", flush=True)
    print("=" * 100, flush=True)

    # 1a. Load Nat12k + Part-B cells
    cells, nat = base.load_pertoken_benchmark_sequences(Path(args.natural_fasta), wave5_dir=Path(args.wave5_dir))
    clean_names = list(cells.keys())
    base.filter_wave3_near_nat_90(cells)
    nat_ref_lens = np.array([len(s) for s in nat.seqs], dtype=np.int32)

    seen_seqs: Set[str] = set(nat.seqs)
    for cd in cells.values():
        seen_seqs.update(cd.seqs)

    # 1b. Load Wave-5.5 (both mine and eval — unified into one wave pool!)
    w55_pools = base.load_wave55_auxiliary_pool(Path(args.wave55_dir), cells, holdout_frac=0.15, extra_seen=seen_seqs)
    w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]
    for wp in w55_pools.values():
        seen_seqs.update(wp.mine_seqs)
        seen_seqs.update(wp.eval_seqs)

    # 1c. Load AuxV26 clean
    caps_by_st, fb_cap = v26.parse_aux_nat_caps(v27.DEFAULT_V27_AUX_NAT_CAPS_STR, 1500)
    aux_nat_pools = v26.load_aux_natural_mining_pool_v26(
        Path(args.aux_natural_fasta), caps_by_stratum=caps_by_st, fallback_cap=fb_cap, extra_seen=seen_seqs
    )
    aux26_excl = v27.load_aux_v26_strict_exclusion_shas(Path(args.aux_v26_strict_excl_tsv), Path(args.aux_natural_fasta))
    aux_clean_by_st: Dict[str, List[str]] = {}
    for st_n, ap_pool in aux_nat_pools.items():
        kept_st = [s for s in ap_pool.seqs if seq_sha256(s) not in aux26_excl]
        aux_clean_by_st[st_n] = kept_st
        seen_seqs.update(kept_st)

    # 1d. Load Wave-6 & Wave-7 (with clean Q(L) ProtMamba manifest)
    wave6_pools = v26.load_wave6_training_pool(Path(args.wave6_dir), cells=cells, cap_per_cell=0, extra_seen=seen_seqs)
    for p in wave6_pools.values():
        seen_seqs.update(p.mine_seqs)

    w7_keep = v27.load_ql_keep_manifest(Path(args.w7_protmamba_keep_manifest), default_cells=("protmamba_qlfix",))
    wave7_pools = v27.load_extra_wave_training_pool(
        Path(args.wave7_dir), cells=cells, wave_tag="Wave7", cap_per_cell=0, extra_seen=seen_seqs, keep_shas_by_cell=w7_keep
    )
    for p in wave7_pools.values():
        seen_seqs.update(p.mine_seqs)

    # 1e. Load Wave-7.1 & Wave-7.2 pools (ZymCTRL Q(L)-balanced AFTER viral screen!)
    w71_all_pools = v27.load_extra_wave_training_pool(
        Path(args.wave71_dir), cells=cells, wave_tag="Wave71", cap_per_cell=0, extra_seen=seen_seqs, keep_shas_by_cell=None
    )

    w72_dir = Path(args.wave72_dir) if args.wave72_dir else None
    w72_seqs_by_cell: Dict[str, List[str]] = defaultdict(list)
    w72_syn_to_aux_id: Dict[str, str] = {}
    w72_seen_local: Set[str] = set()
    if w72_dir is not None and w72_dir.is_dir():
        for stem, cname in W72_STEM_TO_CELL.items():
            fp = w72_dir / f"{stem}.fasta"
            if not fp.is_file():
                continue
            for hdr, raw_s in parse_fasta_records(fp):
                su = raw_s.strip().upper()
                if not base.is_valid_synthetic_seq(su) or not (50 <= len(su) <= 500):
                    continue
                if len(normalize_construct_seq(su)) < 45:
                    continue
                if su in seen_seqs or su in w72_seen_local:
                    continue
                w72_seen_local.add(su)
                w72_seqs_by_cell[cname].append(su)
                m_aid = re.search(r"(?:^|\s)aux_id=(\S+)", hdr)
                if m_aid:
                    w72_syn_to_aux_id[seq_sha256(su)] = m_aid.group(1)
        print(
            f"  Loaded Wave-7.2 candidates: {sum(len(v) for v in w72_seqs_by_cell.values()):,} seqs across {len(w72_seqs_by_cell)} cells",
            flush=True,
        )

    # 1f. Load matched-family catalog (for pairing metadata + net-new MF naturals + viral manifest flags)
    mf_cat = v27.load_matched_family_catalog(Path(args.matched_family_pairs_tsv), Path(args.matched_family_nat_fasta))
    assert mf_cat is not None

    # Also read raw `hits_viral_ge25` flags & all (syn -> nat, tmpl) from `matched_family_pairs_v3_w71.tsv` + `w72_matched_pairs.tsv`
    manifest_viral_syn_shas: Set[str] = set()
    manifest_syn_to_nat: Dict[str, str] = {}
    manifest_syn_to_tmpl: Dict[str, Tuple[str, str]] = {}
    with Path(args.matched_family_pairs_tsv).open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            s_sha = (row.get("syn_seq_sha256") or "").strip()
            if not s_sha:
                continue
            if int(row.get("hits_viral_ge25", "0") or "0") == 1:
                manifest_viral_syn_shas.add(s_sha)
            n_sha = (row.get("nat_seq_sha256") or "").strip()
            if n_sha:
                manifest_syn_to_nat.setdefault(s_sha, n_sha)
            tk = (row.get("template_kind") or "").strip()
            tid = (row.get("template_id") or "").strip()
            if tk in ("pdb", "ctx", "ec") and tid:
                manifest_syn_to_tmpl.setdefault(s_sha, (tk, tid))

    if w72_dir is not None and (w72_dir / "w72_matched_pairs.tsv").is_file():
        with (w72_dir / "w72_matched_pairs.tsv").open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                s_sha = (row.get("syn_seq_sha256") or "").strip()
                if not s_sha:
                    continue
                n_sha = (row.get("nat_seq_sha256") or "").strip()
                if n_sha:
                    manifest_syn_to_nat.setdefault(s_sha, n_sha)
                tk = (row.get("template_kind") or "").strip()
                tid = (row.get("template_id") or "").strip()
                if tk in ("pdb", "ctx", "ec") and tid:
                    manifest_syn_to_tmpl.setdefault(s_sha, (tk, tid))
                aid = (row.get("nat_id") or "").strip()
                if aid:
                    w72_syn_to_aux_id.setdefault(s_sha, aid)

    # Build raw candidate list BEFORE viral scrub & ZymCTRL Q(L) selection
    # Collect ALL unique sequences (including all raw W7.1 + W7.2 so viral screen covers them first!)
    cand_seqs_by_sha: Dict[str, str] = {}
    def _reg_seq(s: str) -> str:
        sh = seq_sha256(s)
        cand_seqs_by_sha.setdefault(sh, s)
        return sh

    for s in nat.seqs:
        _reg_seq(s)
    for st_seqs in aux_clean_by_st.values():
        for s in st_seqs:
            _reg_seq(s)
    for n_seq in mf_cat.nat_sha_to_seq.values():
        _reg_seq(n_seq)
    for c in clean_names:
        for s in cells[c].seqs:
            _reg_seq(s)
        if c in w55_pools:
            for s in w55_pools[c].mine_seqs:
                _reg_seq(s)
            for s in w55_pools[c].eval_seqs:
                _reg_seq(s)
        if c in wave6_pools:
            for s in wave6_pools[c].mine_seqs:
                _reg_seq(s)
        if c in wave7_pools:
            for s in wave7_pools[c].mine_seqs:
                _reg_seq(s)
        if c in w71_all_pools:
            for s in w71_all_pools[c].mine_seqs:
                _reg_seq(s)
        if c in w72_seqs_by_cell:
            for s in w72_seqs_by_cell[c]:
                _reg_seq(s)

    print(f"  Total unique raw candidate sequences (before viral scrub): {len(cand_seqs_by_sha):,}", flush=True)

    # =========================================================================
    # STEP 2: STRICTLY SYMMETRIC VIRAL LOCKBOX SCRUBBING (BOTH SYN AND NAT)
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print(
        f"STEP 2: STRICTLY SYMMETRIC VIRAL SCRUBBING (ALL SYN & NAT vs clean SProt + large NR90, "
        f"--alignment-mode 3, >=25%-ID, cov>={args.viral_cov:.2f}, e<={args.viral_evalue})",
        flush=True,
    )
    print("=" * 100, flush=True)
    cand_shas_sorted = sorted(cand_seqs_by_sha.keys())
    cand_seqs_list = [cand_seqs_by_sha[sh] for sh in cand_shas_sorted]
    cand_hash_tag = seq_sha256("\n".join(cand_shas_sorted))[:10]
    v_cov = float(args.viral_cov)
    v_cov_tag = f"c{int(round(v_cov * 100))}"
    v_ev_tag = str(args.viral_evalue).replace("-", "m").replace(".", "p")

    viral_sources: List[Tuple[str, Path, float, int]] = [
        ("sprot_clean", Path(args.viral_ref_fasta), 7.5, 500),
    ]
    if args.viral_large_ref_fasta and Path(args.viral_large_ref_fasta).is_file():
        viral_sources.append(("large_nr90", Path(args.viral_large_ref_fasta), 5.7, 200))

    viral_hit_info: Dict[str, Tuple[float, float, float, str]] = {}
    viral_hits_by_src: Dict[str, int] = {}
    for src_tag, ref_path, sens, t2q_max in viral_sources:
        v_recs = parse_fasta_records(ref_path)
        v_ids = [h.split()[0] for h, _ in v_recs]
        v_seqs = [s for _, s in v_recs]
        q2t_tsv = run_mmseqs_search_cached(
            mmseqs_bin=mmseqs_bin,
            q_seqs=cand_seqs_list,
            t_seqs=v_seqs,
            cache_tsv=cache_dir / f"v44_cand_n{len(cand_seqs_list)}_{cand_hash_tag}_vs_{src_tag}_n{len(v_seqs)}_a3_s{str(sens).replace('.','')}_e{v_ev_tag}_{v_cov_tag}_q2t.tsv",
            work_dir=cache_dir,
            tag=f"cand_vs_{src_tag}_q2t",
            min_id=0.25,
            evalue=str(args.viral_evalue),
            cov=v_cov,
            cov_mode=2,
            sensitivity=sens,
            alignment_mode=3,
            max_seqs=50,
            threads=int(args.threads),
            self_search=False,
        )
        t2q_tsv = run_mmseqs_search_cached(
            mmseqs_bin=mmseqs_bin,
            q_seqs=v_seqs,
            t_seqs=cand_seqs_list,
            cache_tsv=cache_dir / f"v44_{src_tag}_n{len(v_seqs)}_vs_cand_n{len(cand_seqs_list)}_{cand_hash_tag}_a3_s{str(sens).replace('.','')}_e{v_ev_tag}_{v_cov_tag}_t2q.tsv",
            work_dir=cache_dir,
            tag=f"{src_tag}_vs_cand_t2q",
            min_id=0.25,
            evalue=str(args.viral_evalue),
            cov=v_cov,
            cov_mode=2,
            sensitivity=sens,
            alignment_mode=3,
            max_seqs=t2q_max,
            threads=int(args.threads),
            self_search=False,
        )
        src_shas: Set[str] = set()
        with q2t_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7:
                    continue
                qi, ti = int(parts[0]), int(parts[1])
                fid = float(parts[2])
                qcov, tcov = float(parts[5]), float(parts[6])
                if fid >= 0.25 and max(qcov, tcov) >= v_cov:
                    sh = cand_shas_sorted[qi]
                    src_shas.add(sh)
                    prev = viral_hit_info.get(sh)
                    if prev is None or fid > prev[0]:
                        viral_hit_info[sh] = (fid, qcov, tcov, f"{src_tag}:{v_ids[ti]}")
        with t2q_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 7:
                    continue
                vi, ci = int(parts[0]), int(parts[1])
                fid = float(parts[2])
                vcov, ccov = float(parts[5]), float(parts[6])
                if fid >= 0.25 and max(vcov, ccov) >= v_cov:
                    sh = cand_shas_sorted[ci]
                    src_shas.add(sh)
                    prev = viral_hit_info.get(sh)
                    if prev is None or fid > prev[0]:
                        viral_hit_info[sh] = (fid, ccov, vcov, f"{src_tag}:{v_ids[vi]}")
        viral_hits_by_src[src_tag] = len(src_shas)

    # Strictly symmetric: ZERO manifest_flag_only asymmetry!
    viral_excluded_shas: Set[str] = set(viral_hit_info.keys())
    print(
        f"  Strictly symmetric viral-excluded unique SHAs: {len(viral_excluded_shas):,} "
        f"(by_source={viral_hits_by_src}, manifest_flag_only=0)",
        flush=True,
    )

    # =========================================================================
    # STEP 3: ASSEMBLE ACTIVE VIRAL-CLEAN & CONSTRUCT-DEDUPED CORPUS
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print("STEP 3: ASSEMBLE ACTIVE VIRAL-CLEAN CORPUS + LEAK-FREE Q(L) W7.1 ZYMCTRL", flush=True)
    print("=" * 100, flush=True)

    # Compute exact stratum-balanced (25%/stratum) viral-clean `bg_nat` length CDF for ZymCTRL Q(L) balance
    Ls = np.arange(50, 501)
    bg_lens_by_st: Dict[str, List[int]] = defaultdict(list)
    for s, st in zip(nat.seqs, nat.strata):
        if seq_sha256(s) not in viral_excluded_shas:
            bg_lens_by_st[str(st)].append(len(s))
    for st_n in NAT_STRATA_ORDER:
        for s in aux_clean_by_st.get(st_n, []):
            if seq_sha256(s) not in viral_excluded_shas:
                bg_lens_by_st[st_n].append(len(s))
    nat_cdf_bal = np.zeros(len(Ls), dtype=np.float64)
    for st_n in NAT_STRATA_ORDER:
        arr_st = np.array(bg_lens_by_st[st_n], dtype=np.int32)
        nat_cdf_bal += 0.25 * np.array([float(np.mean(arr_st <= L)) for L in Ls], dtype=np.float64)

    # Compute non-viral prior lengths for ZymCTRL (Part-B + W5.5) so we can run pure-SHA Q(L) balance
    prior_zym_lens: Dict[str, np.ndarray] = {}
    for zc in ("zymctrl_base", "zymctrl_fulldist"):
        z_seqs = [s for s in cells[zc].seqs if seq_sha256(s) not in viral_excluded_shas]
        if zc in w55_pools:
            z_seqs.extend(s for s in w55_pools[zc].mine_seqs if seq_sha256(s) not in viral_excluded_shas)
            z_seqs.extend(s for s in w55_pools[zc].eval_seqs if seq_sha256(s) not in viral_excluded_shas)
        prior_zym_lens[zc] = np.array([len(s) for s in z_seqs], dtype=np.int32)

    w71_zym_keep = select_clean_ql_zymctrl_shas(
        prior_lens_by_cell=prior_zym_lens,
        w71_dir=Path(args.wave71_dir),
        nat_cdf=nat_cdf_bal,
        viral_excluded_shas=viral_excluded_shas,
        seen_seqs=seen_seqs,
        w72_dir=w72_dir,
    )

    # Load FASTA header templates once (synthetic pdb/ec/ctx + natural acc/pdb/template)
    hdr_tmpls = build_header_template_index()
    nat_acc_tmpls = build_natural_accession_index(
        [
            Path(args.natural_fasta),
            Path(args.aux_natural_fasta),
            Path(args.matched_family_nat_fasta),
        ]
    )

    # Track construct-normalized interior-trimmed duplicates globally across active corpus!
    records: List[Dict[str, Any]] = []
    viral_excl_rows: List[Dict[str, Any]] = []
    seen_exact_sha: Set[str] = set()
    seen_norm_sha: Set[str] = set()
    n_dropped_norm_dup = Counter()

    def _try_add(
        seq: str,
        label: int,
        role: str,
        cell: str,
        arch: str,
        conditioning: str,
        wave: str,
        nat_stratum: str,
    ) -> None:
        sh = seq_sha256(seq)
        if sh in seen_exact_sha:
            return
        if sh in viral_excluded_shas:
            info = viral_hit_info.get(sh)
            viral_excl_rows.append(
                {
                    "seq_sha256": sh,
                    "role": role,
                    "cell": cell,
                    "wave": wave,
                    "nat_stratum": nat_stratum,
                    "seq_len": len(seq),
                    "max_viral_fid": f"{info[0]:.4f}" if info else "manifest_flag",
                    "qcov": f"{info[1]:.3f}" if info else "",
                    "tcov": f"{info[2]:.3f}" if info else "",
                    "viral_target": info[3] if info else "hits_viral_ge25",
                }
            )
            return
        nsh = norm_trim_sha256(seq)
        if nsh in seen_norm_sha:
            n_dropped_norm_dup[role] += 1
            return
        seen_exact_sha.add(sh)
        seen_norm_sha.add(nsh)

        # Gather exact templates for synthetics AND natural accession/PDB links
        tks: Set[Tuple[str, str]] = set()
        graph_tks: Set[Tuple[str, str]] = set()
        if label == 1:
            tks.update(hdr_tmpls.get(sh, set()))
            mtk = manifest_syn_to_tmpl.get(sh)
            if mtk is not None:
                tks.add(mtk)
            graph_tks.update(tks)
            # Also bridge synthetic pdb/ctx accessions to natural acc=/pdb= headers
            for tk, tid in tks:
                if tk in ("pdb", "ctx") and tid:
                    graph_tks.add(("acc", tid))
        else:
            graph_tks.update(nat_acc_tmpls.get(sh, set()))
        # Canonical primary template string for TSV (all graph_tks still used as graph edges!)
        tks_sorted = sorted(tks)
        prim_tk, prim_tid = tks_sorted[0] if tks_sorted else ("", "")

        records.append(
            {
                "v4_idx": len(records),
                "seq_sha256": sh,
                "norm_trim_sha256": nsh,
                "seq_len": len(seq),
                "seq": seq,
                "label": label,
                "role": role,
                "cell": cell,
                "arch": arch,
                "conditioning": conditioning,
                "family_group": family_group_for_arch(arch),
                "wave": wave,
                "nat_stratum": nat_stratum,
                "template_kind": prim_tk,
                "template_id": prim_tid,
                "_all_templates": sorted(graph_tks),
                "_aux_id": w72_syn_to_aux_id.get(sh, "") if wave == "wave72" else "",
                "matched_nat_sha": manifest_syn_to_nat.get(sh, "") if label == 1 else "",
            }
        )

    # Add background naturals first (Nat12k + AuxV26 clean)
    for s, st in zip(nat.seqs, nat.strata):
        _try_add(s, 0, "bg_nat", "", "", "", "nat12k", str(st))
    for st_n in NAT_STRATA_ORDER:
        for s in aux_clean_by_st.get(st_n, []):
            _try_add(s, 0, "bg_nat", "", "", "", "aux26", st_n)

    # Add all synthetics across all 31 cells x all waves (Part-B through Wave-7.2)
    for c in clean_names:
        sp = cells[c].spec
        for s in cells[c].seqs:
            _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "partb", "")
        if c in w55_pools:
            for s in w55_pools[c].mine_seqs:
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "w55_mine", "")
            for s in w55_pools[c].eval_seqs:
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "w55_eval", "")
        if c in wave6_pools:
            for s in wave6_pools[c].mine_seqs:
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "wave6", "")
        if c in wave7_pools:
            for s in wave7_pools[c].mine_seqs:
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "wave7", "")
        if c in w71_all_pools:
            for s in w71_all_pools[c].mine_seqs:
                if c in w71_zym_keep and seq_sha256(s) not in w71_zym_keep[c]:
                    continue
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "wave71", "")
        if c in w72_seqs_by_cell:
            for s in w72_seqs_by_cell[c]:
                sh_s = seq_sha256(s)
                if c in w71_zym_keep and sh_s not in w71_zym_keep[c]:
                    continue
                _try_add(s, 1, "syn", c, sp.arch, sp.conditioning, "wave72", "")

    # Add net-new MF_v3_w71 naturals (only those paired to at least one surviving active synthetic!)
    needed_mf_nat_shas = {r["matched_nat_sha"] for r in records if r["role"] == "syn" and r["matched_nat_sha"]}
    for n_sha in sorted(needed_mf_nat_shas):
        if n_sha in seen_exact_sha:
            continue
        n_seq = mf_cat.nat_sha_to_seq.get(n_sha)
        if not n_seq:
            continue
        st_nm = mf_cat.nat_sha_to_stratum.get(n_sha, "Pre2021_InDist")
        _try_add(n_seq, 0, "mf_train_only", "", "", "", "mf_v3_w71", st_nm)

    # Re-verify matched_nat_sha points to an active natural record
    sha_to_idx: Dict[str, int] = {r["seq_sha256"]: r["v4_idx"] for r in records}
    n_active_mf_pairs = 0
    for r in records:
        if r["role"] == "syn" and r["matched_nat_sha"]:
            if r["matched_nat_sha"] in sha_to_idx and records[sha_to_idx[r["matched_nat_sha"]]]["label"] == 0:
                n_active_mf_pairs += 1
            else:
                r["matched_nat_sha"] = ""

    role_counts = Counter(r["role"] for r in records)
    st_counts = Counter(r["nat_stratum"] for r in records if r["role"] == "bg_nat")
    viral_by_role = Counter(r["role"] for r in viral_excl_rows)
    print(f"  Active corpus N={len(records):,} | roles={dict(role_counts)} | active_mf_pairs={n_active_mf_pairs:,}", flush=True)
    print(f"  Active bg_nat by stratum: {dict(st_counts)}", flush=True)
    print(f"  Viral excluded by role: {dict(viral_by_role)} | Construct-norm dups dropped: {dict(n_dropped_norm_dup)}", flush=True)

    # =========================================================================
    # STEP 4: JOINT ALL-VS-ALL MMSEQS2 + TEMPLATE + MATCHED-PAIR GRAPH
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print("STEP 4: JOINT <25%-ID ALL-VS-ALL MMSEQS2 + EXACT-TEMPLATE + MATCHED-PAIR CLUSTERING", flush=True)
    print("=" * 100, flush=True)
    active_seqs = [r["seq"] for r in records]
    active_hash_tag = seq_sha256("\n".join(r["seq_sha256"] for r in records))[:10]
    ev_tag = str(args.evalue).replace("-", "m").replace(".", "p")
    all_vs_all_tsv = run_mmseqs_search_cached(
        mmseqs_bin=mmseqs_bin,
        q_seqs=active_seqs,
        t_seqs=active_seqs,
        cache_tsv=cache_dir / f"v44_all_vs_all_n{len(active_seqs)}_{active_hash_tag}_id25_a3_e{ev_tag}_c50_m2.tsv",
        work_dir=cache_dir,
        tag="v44_all_vs_all",
        min_id=float(args.min_seq_id),
        evalue=str(args.evalue),
        cov=float(args.cov),
        cov_mode=2,  # query coverage >= 0.50; in undirected self-graph, exact superset of max(qcov,tcov)>=0.50 & cov_mode=0!
        sensitivity=7.5,
        alignment_mode=3,
        max_seqs=2000,
        threads=int(args.threads),
        self_search=True,
    )

    # Build BOTH max(qcov,tcov)>=0.50 (m2) and tiered bidir + high-ID / strong-E 1-sided (m0) UnionFinds!
    n_nodes = len(records)
    uf_m2 = UnionFind(n_nodes)
    uf_m0 = UnionFind(n_nodes)
    n_edges_m2 = 0
    n_edges_m0 = 0
    n_edges_m0_hi1s = 0
    n_edges_m0_str1s = 0
    hi_id_thr = float(args.high_id_onesided_thresh)
    strong_id_thr = float(args.strong_onesided_id)
    strong_ev_thr = float(args.strong_onesided_evalue)
    with all_vs_all_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            qi, ti = int(parts[0]), int(parts[1])
            if qi == ti:
                continue
            fid = float(parts[2])
            ev = float(parts[4])
            qcov, tcov = float(parts[5]), float(parts[6])
            if fid >= float(args.min_seq_id):
                if max(qcov, tcov) >= float(args.cov):
                    uf_m2.union(qi, ti)
                    n_edges_m2 += 1
                if min(qcov, tcov) >= float(args.cov):
                    uf_m0.union(qi, ti)
                    n_edges_m0 += 1
                elif max(qcov, tcov) >= float(args.cov):
                    if hi_id_thr < 1.0 and fid >= hi_id_thr:
                        uf_m0.union(qi, ti)
                        n_edges_m0_hi1s += 1
                    elif strong_id_thr < 1.0 and fid >= strong_id_thr and ev <= strong_ev_thr:
                        uf_m0.union(qi, ti)
                        n_edges_m0_str1s += 1

    print(
        f"  MMseqs2 homology edges: max_cov>=0.50={n_edges_m2:,} | min_cov>=0.50={n_edges_m0:,} | "
        f"hi_1sided(fid>={hi_id_thr:.2f})={n_edges_m0_hi1s:,} | "
        f"strong_1sided(fid>={strong_id_thr:.2f},e<={strong_ev_thr:.0e})={n_edges_m0_str1s:,}",
        flush=True,
    )
    summarize_components(uf_m2, n_nodes, "MMseqs2 ONLY (max_cov>=0.50)")
    summarize_components(uf_m0, n_nodes, "MMseqs2 ONLY (min_cov>=0.50)")

    # Add exact template edges (pdb, ctx, ec) and matched-family (syn, nat) edges to both
    tmpl_groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for r in records:
        for tk in r["_all_templates"]:
            tmpl_groups[tk].append(r["v4_idx"])

    n_tmpl_unions = 0
    for tk, idxs in tmpl_groups.items():
        if len(idxs) > 1:
            base_i = idxs[0]
            for j in idxs[1:]:
                uf_m2.union(base_i, j)
                uf_m0.union(base_i, j)
                n_tmpl_unions += 1

    n_mf_unions = 0
    for r in records:
        if r["role"] == "syn" and r["matched_nat_sha"]:
            ni = sha_to_idx[r["matched_nat_sha"]]
            uf_m2.union(r["v4_idx"], ni)
            uf_m0.union(r["v4_idx"], ni)
            n_mf_unions += 1

    print(f"  Added exact-template links={n_tmpl_unions:,} | matched-family pair links={n_mf_unions:,}", flush=True)
    stats_m2 = summarize_components(uf_m2, n_nodes, "FULL GRAPH (max_cov>=0.50 + tmpl + MF)")
    stats_m0 = summarize_components(uf_m0, n_nodes, "FULL GRAPH (min_cov>=0.50 + tmpl + MF)")

    if args.dry_run_graph:
        print(f"\n[--dry-run-graph complete in {time.time() - t0:.1f}s]", flush=True)
        return

    # Choose active UF based on --cov-mode (default 2 = strictest 0.00% leak under max(qcov,tcov)>=0.50,
    # unless a giant hairball > 5% of corpus exists, in which case fail loudly so we inspect it!)
    uf_use = uf_m2 if int(args.cov_mode) == 2 else uf_m0
    comp_stats_use = stats_m2 if int(args.cov_mode) == 2 else stats_m0
    max_frac = comp_stats_use["max_component_size"] / float(n_nodes)
    if max_frac > 0.05:
        raise RuntimeError(
            f"Largest connected component is {comp_stats_use['max_component_size']:,} ({100*max_frac:.1f}% of corpus)! "
            f"Inspect hairball component before packing folds (or test --cov-mode 0)."
        )

    # Canonicalize pre-filter component IDs from `uf_use` (exact homology equivalence classes)
    pre_roots = [uf_use.find(i) for i in range(n_nodes)]

    # 4b. Screen Wave-7.2 homolog prompt siblings (`clusters_*_w72_*.json`): drop any W7.2 homolog syn
    #     whose conditioning prompt siblings span >=2 distinct `uf_use` components (zero sibling bridges!)
    drop_indices: Set[int] = set()
    homolog_prompt_bridges_dropped = 0
    w72_inputs_dir = Path(args.wave72_inputs_dir) if args.wave72_inputs_dir else None
    if w72_inputs_dir is not None and w72_inputs_dir.is_dir():
        aux_id_to_sibs: Dict[str, List[str]] = defaultdict(list)
        for jf in sorted(w72_inputs_dir.glob("clusters_*_w72_*.json")):
            for ent in json.loads(jf.read_text(encoding="utf-8")):
                aid = str(ent.get("aux_id", "")).strip()
                for hs in ent.get("homologs", []) or []:
                    su = str(hs).strip().upper()
                    if su:
                        aux_id_to_sibs[aid].append(su)
        uniq_sibs = sorted({s for sibs in aux_id_to_sibs.values() for s in sibs})
        if uniq_sibs:
            sib_idx_map = {s: i for i, s in enumerate(uniq_sibs)}
            sib_tag = seq_sha256("\n".join(uniq_sibs))[:10]
            sib_to_roots: Dict[int, Set[int]] = defaultdict(set)
            for dtag, qs, ts, is_rev in (
                ("s2a", uniq_sibs, active_seqs, False),
                ("a2s", active_seqs, uniq_sibs, True),
            ):
                stsv = run_mmseqs_search_cached(
                    mmseqs_bin=mmseqs_bin,
                    q_seqs=qs,
                    t_seqs=ts,
                    cache_tsv=cache_dir / f"v44_sibs_{sib_tag}_{dtag}_n{len(active_seqs)}_{active_hash_tag}_a3_e{ev_tag}_c50_m2.tsv",
                    work_dir=cache_dir,
                    tag=f"v44_sibs_{dtag}",
                    min_id=float(args.min_seq_id),
                    evalue=str(args.evalue),
                    cov=float(args.cov),
                    cov_mode=2,
                    sensitivity=7.5,
                    alignment_mode=3,
                    max_seqs=500,
                    threads=int(args.threads),
                    self_search=False,
                )
                with stsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) < 7:
                            continue
                        si = int(p[1]) if is_rev else int(p[0])
                        ai = int(p[0]) if is_rev else int(p[1])
                        fid, ev, qc, tc = float(p[2]), float(p[4]), float(p[5]), float(p[6])
                        if fid >= float(args.min_seq_id) and (
                            min(qc, tc) >= float(args.cov)
                            or (
                                max(qc, tc) >= float(args.cov)
                                and (
                                    (hi_id_thr < 1.0 and fid >= hi_id_thr)
                                    or (strong_id_thr < 1.0 and fid >= strong_id_thr and ev <= strong_ev_thr)
                                )
                            )
                        ):
                            sib_to_roots[si].add(pre_roots[ai])
            bad_aux_ids: Set[str] = set()
            for aid, sibs in aux_id_to_sibs.items():
                touched: Set[int] = set()
                for s in sibs:
                    touched.update(sib_to_roots.get(sib_idx_map[s], set()))
                if len(touched) >= 2:
                    bad_aux_ids.add(aid)
            for i, r in enumerate(records):
                if r["wave"] == "wave72" and r["_aux_id"] and r["_aux_id"] in bad_aux_ids:
                    drop_indices.add(i)
                    homolog_prompt_bridges_dropped += 1
            print(
                f"  Wave-7.2 homolog sibling screen: {len(uniq_sibs):,} siblings -> "
                f"{len(bad_aux_ids)} multi-component prompt clusters -> dropped {homolog_prompt_bridges_dropped} W7.2 homolog syn rows.",
                flush=True,
            )

    # 4c. Per-(cell, component) cap for mode-collapsed cells (deterministic SHA sort, zero peeking!)
    cap_k = int(args.cap_cell_comp_k)
    cap_cells_set = {c.strip() for c in str(args.cap_cells).split(",") if c.strip()}
    cap_dropped_by_cell: Counter = Counter()
    if cap_k > 0 and cap_cells_set:
        by_cell_root: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, r in enumerate(records):
            if i in drop_indices:
                continue
            if r["role"] == "syn" and r["cell"] in cap_cells_set:
                by_cell_root[(r["cell"], pre_roots[i])].append(i)
        for (c_nm, _rt), idxs in by_cell_root.items():
            if len(idxs) > cap_k:
                idxs_sorted = sorted(idxs, key=lambda idx: records[idx]["seq_sha256"])
                for idx_drop in idxs_sorted[cap_k:]:
                    drop_indices.add(idx_drop)
                    cap_dropped_by_cell[c_nm] += 1
        print(
            f"  Per-(cell, component) cap (K={cap_k}, cells={sorted(cap_cells_set)}): dropped={dict(cap_dropped_by_cell)}",
            flush=True,
        )

    # 4d. Prune any `mf_train_only` natural stranded by dropped synthetics & re-index contiguously
    #     (preserving original `uf_use` equivalence classes so surviving nodes never split!)
    stranded_mf_pruned = 0
    if drop_indices:
        active_paired_nat_shas = {
            r["matched_nat_sha"]
            for i, r in enumerate(records)
            if i not in drop_indices and r["role"] == "syn" and r["matched_nat_sha"]
        }
        for i, r in enumerate(records):
            if i not in drop_indices and r["role"] == "mf_train_only" and r["seq_sha256"] not in active_paired_nat_shas:
                drop_indices.add(i)
                stranded_mf_pruned += 1
        kept_pairs = [(records[i], pre_roots[i]) for i in range(n_nodes) if i not in drop_indices]
        records = []
        kept_roots: List[int] = []
        for new_i, (r, rt) in enumerate(kept_pairs):
            r["v4_idx"] = new_i
            records.append(r)
            kept_roots.append(rt)
        n_nodes = len(records)
        sha_to_idx = {r["seq_sha256"]: r["v4_idx"] for r in records}
        role_counts = Counter(r["role"] for r in records)
        st_counts = Counter(r["nat_stratum"] for r in records if r["role"] == "bg_nat")
        print(
            f"  Post-filter active corpus: N={n_nodes:,} (dropped={len(drop_indices):,}, "
            f"stranded_mf_pruned={stranded_mf_pruned}) | roles={dict(role_counts)}",
            flush=True,
        )
    else:
        kept_roots = pre_roots

    # Canonicalize component IDs (0..K-1 sorted largest-first) using surviving members of each `uf_use` root
    raw_comps: Dict[int, List[int]] = defaultdict(list)
    for i in range(n_nodes):
        raw_comps[kept_roots[i]].append(i)
    sorted_roots = sorted(raw_comps.keys(), key=lambda r: (-len(raw_comps[r]), min(raw_comps[r])))
    comp_members: Dict[int, List[int]] = {}
    for new_cid, root in enumerate(sorted_roots):
        members = sorted(raw_comps[root])
        comp_members[new_cid] = members
        csz = len(members)
        for idx in members:
            records[idx]["component_id"] = new_cid
            records[idx]["component_size"] = csz
    final_sizes = sorted((len(v) for v in comp_members.values()), reverse=True)
    stats_final = {
        "n_nodes": n_nodes,
        "n_components": len(final_sizes),
        "n_singletons": sum(1 for s in final_sizes if s == 1),
        "max_component_size": final_sizes[0] if final_sizes else 0,
        "top20_sizes": final_sizes[:20],
        "n_ge10": sum(1 for s in final_sizes if s >= 10),
        "n_ge100": sum(1 for s in final_sizes if s >= 100),
        "n_ge1000": sum(1 for s in final_sizes if s >= 1000),
    }
    print(
        f"  [FINAL POST-CAP COMPONENTS]: N={n_nodes:,} | comps={len(final_sizes):,} | "
        f"max={stats_final['max_component_size']} | top10={final_sizes[:10]}",
        flush=True,
    )

    # =========================================================================
    # STEP 5: HIERARCHICAL N_EFF-BALANCED BIN-PACKING INTO 5 FOLDS x 2 SUBFOLDS
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print("STEP 5: HIERARCHICAL N_EFF-BALANCED BIN-PACKING INTO 5 FOLDS x 2 SUBFOLDS (10 DISJOINT <25%-ID SHARDS)", flush=True)
    print("=" * 100, flush=True)
    comp_to_shard = assign_components_to_shards(
        records, comp_members, clean_names, n_folds=N_FOLDS, n_subfolds=N_SUBFOLDS, seed=SEED
    )
    for r in records:
        sh_id = comp_to_shard[r["component_id"]]
        r["shard"] = sh_id
        r["fold"] = sh_id // N_SUBFOLDS
        r["subfold"] = sh_id % N_SUBFOLDS

    # Print per-fold Kish N_eff & top-5 component sizes!
    print("\n  Fold component-size concentration (Kish N_eff across independent components):", flush=True)
    fold_neff: Dict[str, Any] = {}
    for f in range(N_FOLDS):
        cs = Counter(r["component_id"] for r in records if r["fold"] == f)
        vals = np.array(list(cs.values()), dtype=np.float64)
        n_tot = float(vals.sum())
        neff = float((n_tot ** 2) / np.sum(vals ** 2))
        top5 = sorted((int(v) for v in vals), reverse=True)[:5]
        fold_neff[f"fold_{f}"] = {"n_total": int(n_tot), "n_comps": len(vals), "n_eff": round(neff, 1), "top5": top5}
        print(f"    Fold {f}: N={int(n_tot):5d} | comps={len(vals):5d} | N_eff={neff:7.1f} | top5={top5}", flush=True)

    # Print balance summary
    print("\n  Fold balance across unbiased background naturals (`bg_nat`):", flush=True)
    fold_st_matrix: Dict[str, List[int]] = {}
    for st in NAT_STRATA_ORDER:
        cnts = [sum(1 for r in records if r["role"] == "bg_nat" and r["nat_stratum"] == st and r["fold"] == f) for f in range(N_FOLDS)]
        fold_st_matrix[st] = cnts
        print(f"    {st:<26}: {cnts} (tot={sum(cnts):,})", flush=True)
    bg_tot_by_fold = [sum(1 for r in records if r["role"] == "bg_nat" and r["fold"] == f) for f in range(N_FOLDS)]
    syn_tot_by_fold = [sum(1 for r in records if r["role"] == "syn" and r["fold"] == f) for f in range(N_FOLDS)]
    mf_tot_by_fold = [sum(1 for r in records if r["role"] == "mf_train_only" and r["fold"] == f) for f in range(N_FOLDS)]
    print(f"    {'TOTAL bg_nat':<26}: {bg_tot_by_fold} (tot={sum(bg_tot_by_fold):,})", flush=True)
    print(f"    {'TOTAL syn':<26}: {syn_tot_by_fold} (tot={sum(syn_tot_by_fold):,})", flush=True)
    print(f"    {'TOTAL mf_train_only':<26}: {mf_tot_by_fold} (tot={sum(mf_tot_by_fold):,})", flush=True)

    print("\n  Fold balance across all 31 synthetic cells:", flush=True)
    fold_cell_matrix: Dict[str, List[int]] = {}
    min_cell_fold_n = 10**9
    for c in clean_names:
        cnts = [sum(1 for r in records if r["role"] == "syn" and r["cell"] == c and r["fold"] == f) for f in range(N_FOLDS)]
        fold_cell_matrix[c] = cnts
        min_cell_fold_n = min(min_cell_fold_n, min(cnts))
        print(f"    {c:<26}: {cnts} (tot={sum(cnts):4d}, min={min(cnts):3d}, max={max(cnts):4d})", flush=True)

    # =========================================================================
    # STEP 6: WRITE MASTER ARTIFACTS (`v4_sequences.tsv`, `v4_matched_pairs.tsv`,
    #         `v4_viral_exclusions.tsv`, `v4_split_metadata.json`)
    # =========================================================================
    print("\n" + "=" * 100, flush=True)
    print("STEP 6: WRITE v4 UNIFIED SPLIT MANIFESTS", flush=True)
    print("=" * 100, flush=True)

    seq_tsv = out_dir / "v4_sequences.tsv"
    seq_cols = [
        "v4_idx", "seq_sha256", "norm_trim_sha256", "seq_len", "label", "role",
        "cell", "arch", "conditioning", "family_group", "wave", "nat_stratum",
        "template_kind", "template_id", "matched_nat_sha",
        "component_id", "component_size", "shard", "fold", "subfold", "seq",
    ]
    with seq_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=seq_cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    pairs_tsv = out_dir / "v4_matched_pairs.tsv"
    pair_rows: List[Dict[str, Any]] = []
    for r in records:
        if r["role"] == "syn" and r["matched_nat_sha"]:
            nr = records[sha_to_idx[r["matched_nat_sha"]]]
            assert r["component_id"] == nr["component_id"], "Matched pair split across components!"
            assert r["fold"] == nr["fold"] and r["subfold"] == nr["subfold"], "Matched pair split across shards!"
            pair_rows.append(
                {
                    "syn_v4_idx": r["v4_idx"],
                    "nat_v4_idx": nr["v4_idx"],
                    "syn_sha256": r["seq_sha256"],
                    "nat_sha256": nr["seq_sha256"],
                    "cell": r["cell"],
                    "arch": r["arch"],
                    "conditioning": r["conditioning"],
                    "nat_role": nr["role"],
                    "nat_stratum": nr["nat_stratum"],
                    "component_id": r["component_id"],
                    "shard": r["shard"],
                    "fold": r["fold"],
                    "subfold": r["subfold"],
                }
            )
    with pairs_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "syn_v4_idx", "nat_v4_idx", "syn_sha256", "nat_sha256", "cell", "arch",
                "conditioning", "nat_role", "nat_stratum", "component_id", "shard", "fold", "subfold",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(pair_rows)

    viral_excl_tsv = out_dir / "v4_viral_exclusions.tsv"
    with viral_excl_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "seq_sha256", "role", "cell", "wave", "nat_stratum", "seq_len",
                "max_viral_fid", "qcov", "tcov", "viral_target",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(viral_excl_rows)

    meta = {
        "version": str(args.version_tag),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "n_folds": N_FOLDS,
        "n_subfolds": N_SUBFOLDS,
        "n_shards": N_SHARDS,
        "mmseqs_params": {
            "min_seq_id": float(args.min_seq_id),
            "evalue": str(args.evalue),
            "cov": float(args.cov),
            "cov_mode": int(args.cov_mode),
            "high_id_onesided_thresh": float(args.high_id_onesided_thresh),
            "strong_onesided_id": float(args.strong_onesided_id),
            "strong_onesided_evalue": float(args.strong_onesided_evalue),
            "sensitivity": 7.5,
            "alignment_mode": 3,
        },
        "v44_build_params": {
            "wave72_included": bool(w72_dir is not None and w72_dir.is_dir()),
            "homolog_prompt_bridges_dropped": int(homolog_prompt_bridges_dropped),
            "cap_per_cell_comp_k": int(cap_k),
            "cap_cells": sorted(cap_cells_set),
            "cap_dropped_by_cell": dict(cap_dropped_by_cell),
            "stranded_mf_pruned": int(stranded_mf_pruned),
        },
        "viral_scrub_params": {
            "symmetric": True,
            "manifest_flag_used": False,
            "min_seq_id": 0.25,
            "evalue": str(args.viral_evalue),
            "cov": float(args.viral_cov),
            "cov_mode": 2,
            "alignment_mode": 3,
            "sources": [
                {"tag": tag, "path": str(p), "sensitivity": sens, "hits": viral_hits_by_src.get(tag, 0)}
                for tag, p, sens, _ in viral_sources
            ],
        },
        "fold_neff": fold_neff,
        "corpus_totals": {
            "total_active": len(records),
            "by_role": dict(role_counts),
            "bg_nat_by_stratum": dict(st_counts),
            "active_matched_pairs": len(pair_rows),
            "viral_excluded_by_role": dict(viral_by_role),
            "construct_norm_dups_dropped": dict(n_dropped_norm_dup),
            "min_cell_fold_n": int(min_cell_fold_n),
        },
        "component_stats_m2": stats_m2,
        "component_stats_m0": stats_final,
        "fold_bg_nat_by_stratum": fold_st_matrix,
        "fold_bg_nat_totals": bg_tot_by_fold,
        "fold_syn_totals": syn_tot_by_fold,
        "fold_mf_train_only_totals": mf_tot_by_fold,
        "fold_syn_by_cell": fold_cell_matrix,
        "cell_names": clean_names,
        "family_slices": {
            "all_31": clean_names,
            "non_esm_23": [c for c in clean_names if cells[c].spec.arch not in ESM_LINEAGE_ARCHS],
            "non_progen_27": [c for c in clean_names if cells[c].spec.arch not in PROGEN_LINEAGE_ARCHS],
            "neutral_19": [
                c for c in clean_names
                if cells[c].spec.arch not in ESM_LINEAGE_ARCHS and cells[c].spec.arch not in PROGEN_LINEAGE_ARCHS
            ],
        },
        "generalization_protocols": V4_GENERALIZATION_PROTOCOLS,
    }
    if str(out_dir) not in sys.path:
        sys.path.insert(0, str(out_dir))
    from v4_split_loader import compute_v4_split_provenance  # noqa: E402

    meta["provenance"] = compute_v4_split_provenance(out_dir, version=str(meta["version"]))
    meta_json = out_dir / "v4_split_metadata.json"
    meta_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote v4 split artifacts to {out_dir} in {time.time() - t0:.1f}s:", flush=True)
    print(f"  - {seq_tsv} ({len(records):,} rows)", flush=True)
    print(f"  - {pairs_tsv} ({len(pair_rows):,} matched pairs, 100% same-shard)", flush=True)
    print(f"  - {viral_excl_tsv} ({len(viral_excl_rows):,} symmetric viral exclusions)", flush=True)
    print(f"  - {meta_json}", flush=True)


if __name__ == "__main__":
    main()
