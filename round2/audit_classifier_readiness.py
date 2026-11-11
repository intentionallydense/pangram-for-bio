#!/usr/bin/env python3
"""Audit synthetic protein FASTA sets for classifier shortcuts, homology leakage, and quality.

Stdlib-only script comparing Round 1 vs Round 2 (or auditing any directory + optional natural pool):
  1. 5-fold cross-validated 11-way classifier shortcut accuracy from:
       (a) exact integer length `len(seq)` alone (tabular empirical Bayes)
       (b) smooth length histogram bins (`len // 10`)
       (c) 4-feature surface tuple `(len // 10, seq[0], seq[-1], max_run >= 6)`
     plus binary Synthetic-vs-Natural length/boundary shortcut accuracy when `--natural` is given.
  2. Intra-file and cross-file complex 10-mer sharing (detecting shared templates/clusters/ECs).
  3. Construct-boundary & composition sanity (`M`-start %, `C` %, entropy, max homopolymer run).
  4. Optional `>=90%`-identity Swiss-Prot + viral memorization check via `MemorizationFilter`.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA_STR,
    MemorizationFilter,
    longest_homopolymer_run,
    parse_fasta,
    shannon_entropy,
)


def cv_tabular_accuracy(
    items: Sequence[Tuple[str, str]],
    featurizer: Callable[[str], Hashable],
    k_folds: int = 5,
    seed: int = 42,
) -> float:
    """Stratified-shuffled k-fold CV accuracy of a maximum-likelihood lookup classifier."""
    rng = random.Random(seed)
    by_label: Dict[str, List[str]] = defaultdict(list)
    for label, seq in items:
        by_label[label].append(seq)

    folds: List[List[Tuple[str, str]]] = [[] for _ in range(k_folds)]
    for label, seqs in sorted(by_label.items()):
        shuffled = list(seqs)
        rng.shuffle(shuffled)
        for idx, s in enumerate(shuffled):
            folds[idx % k_folds].append((label, s))

    labels_sorted = sorted(by_label.keys())
    correct = 0
    total = 0
    for f_idx in range(k_folds):
        train_counts: Dict[Hashable, Counter[str]] = defaultdict(Counter)
        prior: Counter[str] = Counter()
        for j in range(k_folds):
            if j == f_idx:
                continue
            for lbl, s in folds[j]:
                train_counts[featurizer(s)][lbl] += 1
                prior[lbl] += 1
        default_lbl = prior.most_common(1)[0][0]
        for lbl, s in folds[f_idx]:
            feat = featurizer(s)
            if feat in train_counts:
                # Deterministic tie-break using label sort
                best_cnt = max(train_counts[feat].values())
                cands = [k for k, v in train_counts[feat].items() if v == best_cnt]
                pred = sorted(cands)[0]
            else:
                pred = default_lbl
            if pred == lbl:
                correct += 1
            total += 1
    return correct / max(1, total)


def complex_kmers(seq: str, k: int = 10) -> set[str]:
    """Extract k-mers with >= 5 distinct amino acids (excludes trivial low-complexity repeats)."""
    out = set()
    for i in range(len(seq) - k + 1):
        sub = seq[i : i + k]
        if len(set(sub)) >= 5:
            out.add(sub)
    return out


def audit_directory(
    seq_dir: Path,
    natural_fasta: Optional[Path] = None,
    ref_memorization_fasta: Optional[Path] = None,
) -> str:
    files = sorted(seq_dir.glob("*.fasta"))
    if not files:
        raise FileNotFoundError(f"No .fasta files found in {seq_dir}")

    lines: List[str] = []
    p = lines.append

    p(f"=== CLASSIFIER-READINESS AUDIT: {seq_dir} ===")
    model_seqs: Dict[str, List[str]] = {}
    all_items: List[Tuple[str, str]] = []

    for f in files:
        recs = parse_fasta(f)
        seqs = [s for _, s in recs]
        model_seqs[f.stem] = seqs
        for s in seqs:
            all_items.append((f.stem, s))

    n_models = len(model_seqs)
    chance = 1.0 / max(1, n_models)

    acc_exact_len = cv_tabular_accuracy(all_items, lambda s: len(s))
    acc_bin10_len = cv_tabular_accuracy(all_items, lambda s: len(s) // 10)
    acc_surface_4 = cv_tabular_accuracy(
        all_items,
        lambda s: (len(s), s[0], s[-1], longest_homopolymer_run(s) >= 6),
    )
    acc_bin_surface = cv_tabular_accuracy(
        all_items,
        lambda s: (len(s) // 10, s[0] == "M", longest_homopolymer_run(s) >= 6),
    )

    p(f"\n1. MULTI-CLASS ({n_models}-WAY) SHORTCUT CLASSIFIER ACCURACY (chance = {chance*100:.1f}%)")
    p(f"   - Exact integer length `len(seq)`             : {acc_exact_len*100:5.1f}%")
    p(f"   - Coarse length bin `len(seq) // 10`          : {acc_bin10_len*100:5.1f}%")
    p(f"   - 4-feature `(len, s[0], s[-1], run>=6)`      : {acc_surface_4*100:5.1f}%")
    p(f"   - Smooth `(len//10, M-start, run>=6)`         : {acc_bin_surface*100:5.1f}%")

    if natural_fasta and natural_fasta.exists():
        nat_seqs = [s for _, s in parse_fasta(natural_fasta)]
        rng = random.Random(123)
        syn_sample = list(all_items)
        rng.shuffle(syn_sample)
        syn_sub = [("SYNTHETIC", s) for _, s in syn_sample[: len(nat_seqs)]]
        bin_items = syn_sub + [("NATURAL", s) for s in nat_seqs]
        bin_len_acc = cv_tabular_accuracy(bin_items, lambda s: len(s) // 10)
        bin_m_acc = cv_tabular_accuracy(bin_items, lambda s: (len(s) // 10, s[0] == "M"))
        p(f"\n2. BALANCED BINARY SYNTHETIC-VS-NATURAL SHORTCUT ACCURACY (n={len(nat_seqs)} each, chance = 50.0%)")
        p(f"   - Coarse length bin `len(seq) // 10`          : {bin_len_acc*100:5.1f}%")
        p(f"   - Length bin + `M`-start `(len//10, s[0]=='M')`: {bin_m_acc*100:5.1f}%")

    mem_filter = MemorizationFilter(ref_memorization_fasta) if ref_memorization_fasta else None

    p("\n3. PER-MODEL QUALITY, HOMOLOGY LEAKAGE & CONSTRUCT BOUNDARIES")
    hdr = (
        f"   {'Model':<13} {'N':>5} {'MedL':>5} {'UniqL':>5} {'M-start':>8} "
        f"{'Cys%':>6} {'MinEnt':>6} {'Run>=8':>6} {'10merShare':>10}"
    )
    if mem_filter and mem_filter.seqs:
        hdr += f" {'Mem>=90%':>9}"
    p(hdr)
    p("   " + "-" * (len(hdr) - 3))

    # Cross-file 10-mer index
    kmer_to_models: Dict[str, set[str]] = defaultdict(set)

    for m_name, seqs in sorted(model_seqs.items()):
        n = len(seqs)
        lens = sorted(len(s) for s in seqs)
        med_l = lens[n // 2]
        uniq_l = len(set(lens))
        m_start = 100.0 * sum(1 for s in seqs if s.startswith("M")) / n
        total_aa = sum(len(s) for s in seqs)
        cys_pct = 100.0 * sum(s.count("C") for s in seqs) / max(1, total_aa)
        min_ent = min(shannon_entropy(s) for s in seqs)
        run8 = sum(1 for s in seqs if longest_homopolymer_run(s) >= 8)

        # Intra-file complex 10-mer sharing (% of sequences sharing >=1 complex 10-mer with another seq in same file)
        seq_kmers = [complex_kmers(s, 10) for s in seqs]
        kmer_freq: Counter[str] = Counter()
        for ks in seq_kmers:
            for k in ks:
                kmer_freq[k] += 1
                kmer_to_models[k].add(m_name)
        shared_seqs = sum(1 for ks in seq_kmers if any(kmer_freq[k] > 1 for k in ks))
        share_pct = 100.0 * shared_seqs / n

        row = (
            f"   {m_name:<13} {n:>5} {med_l:>5} {uniq_l:>5} {m_start:>7.1f}% "
            f"{cys_pct:>5.2f}% {min_ent:>6.2f} {run8:>6} {share_pct:>9.1f}%"
        )
        if mem_filter and mem_filter.seqs:
            mem_cnt = sum(1 for s in seqs if mem_filter.is_memorized(s))
            row += f" {mem_cnt:>9}"
        p(row)

    # Cross-model complex 10-mer collisions
    pair_shared: Counter[Tuple[str, str]] = Counter()
    for k, mset in kmer_to_models.items():
        if len(mset) > 1:
            mlist = sorted(mset)
            for i in range(len(mlist)):
                for j in range(i + 1, len(mlist)):
                    pair_shared[(mlist[i], mlist[j])] += 1

    p("\n4. CROSS-MODEL COMPLEX 10-MER OVERLAP (top pairs)")
    if not pair_shared:
        p("   Zero complex 10-mers shared across any pair of models!")
    else:
        for (m1, m2), cnt in pair_shared.most_common(8):
            p(f"   - {m1} <-> {m2}: {cnt} shared complex 10-mers")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="sequences")
    ap.add_argument("--natural", default=None, help="Optional disjoint natural Swiss-Prot FASTA")
    ap.add_argument("--ref-sprot", default=None, help="Optional full Swiss-Prot+viral FASTA for memorization check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    report = audit_directory(
        Path(args.dir),
        Path(args.natural) if args.natural else None,
        Path(args.ref_sprot) if args.ref_sprot else None,
    )
    print(report, end="")
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
