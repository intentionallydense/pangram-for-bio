#!/usr/bin/env python3
"""Binary distinguishability of round-2 synthetic sequences from natural Swiss-Prot proteins.

Stdlib-only. For each model with round-2 output, asks: can a simple statistical
baseline tell these apart from natural proteins?

Methods (all 5-fold stratified CV, balanced classes):
  1. Naive Bayes on 20-dim AA composition (Gaussian per feature per class)
  2. Naive Bayes on 20-dim AA comp + 8 scalar features (28 features)
  3. Nearest-centroid on dipeptide composition (400-dim, cosine distance)
  4. Length-only lookup classifier (empirical Bayes on len // 10 bins)

Also computes:
  - Jensen-Shannon divergence on AA composition
  - Kolmogorov-Smirnov statistic on length distributions
  - Per-AA composition delta heatmap (text)

Natural sequences: downloads ~2000 reviewed Swiss-Prot monomers [50,500] aa
from UniProt REST API and caches them.

Usage:
    python3 -I natural_vs_synthetic.py --synthetic-dir ../sequences_round2
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ── Constants ────────────────────────────────────────────────────────

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(CANONICAL_AA)}
MIN_LEN, MAX_LEN = 50, 500
NATURAL_CACHE = Path(__file__).resolve().parent / ".natural_sprot_cache.fasta"


# ── FASTA I/O ────────────────────────────────────────────────────────

def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


# ── Natural sequence download ────────────────────────────────────────

def fetch_natural_sequences(n: int = 2000, seed: int = 42) -> List[str]:
    """Download reviewed Swiss-Prot sequences in [50,500] aa, non-fragment, non-viral."""
    if NATURAL_CACHE.exists():
        recs = parse_fasta(NATURAL_CACHE)
        seqs = [s for _, s in recs if MIN_LEN <= len(s) <= MAX_LEN]
        if len(seqs) >= n:
            rng = random.Random(seed)
            rng.shuffle(seqs)
            return seqs[:n]
        print(f"  Cache has {len(seqs)} seqs, need {n}; re-downloading...")

    print(f"Downloading ~{n} reviewed Swiss-Prot sequences (one-time)...")
    base = "https://rest.uniprot.org/uniprotkb/stream"
    query = (
        "(reviewed:true) AND (length:[50 TO 500]) "
        "AND (fragment:false) "
        "NOT (taxonomy_id:10239)"
    )
    params = (
        f"?query={urllib.request.quote(query)}"
        f"&format=fasta"
        f"&size={n * 2}"
    )
    url = base + params

    req = urllib.request.Request(url)
    req.add_header("User-Agent", "pangram-bio-survey/1.0")
    print(f"  Fetching from UniProt REST API...")
    with urllib.request.urlopen(req, timeout=180) as resp:
        text = resp.read().decode("utf-8")

    seqs: List[str] = []
    header = None
    chunks: List[str] = []
    aa_set = set(CANONICAL_AA)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                seq = "".join(chunks)
                if MIN_LEN <= len(seq) <= MAX_LEN and all(c in aa_set for c in seq):
                    seqs.append(seq)
            header = line
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        seq = "".join(chunks)
        if MIN_LEN <= len(seq) <= MAX_LEN and all(c in aa_set for c in seq):
            seqs.append(seq)

    seen: set = set()
    unique: List[str] = []
    for s in seqs:
        h = hashlib.md5(s.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(s)

    rng = random.Random(seed)
    rng.shuffle(unique)
    selected = unique[:n]

    with open(NATURAL_CACHE, "w") as fh:
        for i, s in enumerate(selected):
            fh.write(f">Natural_{i+1:04d} len={len(s)}\n{s}\n")
    print(f"  Cached {len(selected)} natural sequences to {NATURAL_CACHE.name}")
    return selected


# ── Feature extraction ───────────────────────────────────────────────

def aa_composition(seq: str) -> List[float]:
    counts = Counter(seq)
    n = len(seq)
    return [counts.get(aa, 0) / n for aa in CANONICAL_AA]


def dipeptide_composition(seq: str) -> List[float]:
    counts: Counter = Counter()
    for i in range(len(seq) - 1):
        dp = seq[i:i+2]
        counts[dp] += 1
    total = max(1, len(seq) - 1)
    vec = [0.0] * 400
    for dp, c in counts.items():
        if dp[0] in AA_INDEX and dp[1] in AA_INDEX:
            vec[AA_INDEX[dp[0]] * 20 + AA_INDEX[dp[1]]] = c / total
    return vec


def longest_homopolymer_run(seq: str) -> int:
    if not seq:
        return 0
    best = cur = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def shannon_entropy(seq: str) -> float:
    if not seq:
        return 0.0
    counts = Counter(seq)
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def scalar_features(seq: str) -> List[float]:
    n = len(seq)
    counts = Counter(seq)
    ent = shannon_entropy(seq)
    max_run = longest_homopolymer_run(seq)
    pos = counts.get("K", 0) + counts.get("R", 0)
    neg = counts.get("D", 0) + counts.get("E", 0)
    charge_bal = (pos - neg) / n
    feats = [
        n,
        math.log(n),
        ent,
        float(max_run),
    ]
    if not _DROP_M_START:
        feats.append(1.0 if seq[0] == "M" else 0.0)
    feats.extend([
        counts.get("C", 0) / n,
        charge_bal,
        len(set(seq)) / 20.0,
    ])
    return feats


SCALAR_NAMES_FULL = [
    "length", "log_length", "entropy", "max_homopolymer",
    "M_start", "cysteine_frac", "charge_balance", "alphabet_coverage",
]

# Set at runtime by --drop-m-start-feature
_DROP_M_START = False

def get_scalar_names() -> List[str]:
    if _DROP_M_START:
        return [n for n in SCALAR_NAMES_FULL if n != "M_start"]
    return SCALAR_NAMES_FULL


# ── Math helpers ─────────────────────────────────────────────────────

def vec_dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def vec_norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def cosine_dist(a: List[float], b: List[float]) -> float:
    d = vec_dot(a, b)
    na, nb = vec_norm(a), vec_norm(b)
    if na < 1e-15 or nb < 1e-15:
        return 1.0
    return 1.0 - d / (na * nb)


def jensen_shannon_div(p: List[float], q: List[float]) -> float:
    eps = 1e-12
    sp = sum(p) + eps * len(p)
    sq = sum(q) + eps * len(q)
    pn = [(x + eps) / sp for x in p]
    qn = [(x + eps) / sq for x in q]
    m = [0.5 * (a + b) for a, b in zip(pn, qn)]
    kl_pm = sum(a * math.log2(a / c) for a, c in zip(pn, m))
    kl_qm = sum(b * math.log2(b / c) for b, c in zip(qn, m))
    return 0.5 * kl_pm + 0.5 * kl_qm


def ks_2samp(xs: List[float], ys: List[float]) -> Tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and approximate p-value."""
    xs_s = sorted(xs)
    ys_s = sorted(ys)
    n1, n2 = len(xs_s), len(ys_s)
    all_vals = sorted(set(xs_s + ys_s))
    d_max = 0.0
    i1 = i2 = 0
    for v in all_vals:
        while i1 < n1 and xs_s[i1] <= v:
            i1 += 1
        while i2 < n2 and ys_s[i2] <= v:
            i2 += 1
        d = abs(i1 / n1 - i2 / n2)
        if d > d_max:
            d_max = d
    ne = (n1 * n2) / (n1 + n2)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d_max
    # Kolmogorov distribution approximation
    if lam < 0.001:
        p_val = 1.0
    else:
        p_val = 2.0 * sum(
            ((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
            for k in range(1, 101)
        )
        p_val = max(0.0, min(1.0, p_val))
    return d_max, p_val


# ── Classifiers ──────────────────────────────────────────────────────

class GaussianNB:
    """Gaussian Naive Bayes with per-feature per-class mean/variance."""

    def __init__(self):
        self.classes: List[int] = []
        self.means: Dict[int, List[float]] = {}
        self.vars: Dict[int, List[float]] = {}
        self.priors: Dict[int, float] = {}

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        by_class: Dict[int, List[List[float]]] = defaultdict(list)
        for xi, yi in zip(X, y):
            by_class[yi].append(xi)
        self.classes = sorted(by_class.keys())
        total = len(y)
        n_feat = len(X[0])
        for c in self.classes:
            rows = by_class[c]
            nc = len(rows)
            self.priors[c] = nc / total
            means = [0.0] * n_feat
            for row in rows:
                for j in range(n_feat):
                    means[j] += row[j]
            means = [m / nc for m in means]
            self.means[c] = means
            varis = [0.0] * n_feat
            for row in rows:
                for j in range(n_feat):
                    varis[j] += (row[j] - means[j]) ** 2
            # Add small regularization
            self.vars[c] = [v / nc + 1e-9 for v in varis]

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        """Return P(class=1) for each row."""
        probs = []
        for xi in X:
            log_posts = {}
            for c in self.classes:
                lp = math.log(self.priors[c] + 1e-15)
                for j in range(len(xi)):
                    mu = self.means[c][j]
                    var = self.vars[c][j]
                    lp += -0.5 * math.log(2 * math.pi * var) - 0.5 * (xi[j] - mu) ** 2 / var
                log_posts[c] = lp
            # Softmax for 2 classes
            max_lp = max(log_posts.values())
            exp_sum = sum(math.exp(lp - max_lp) for lp in log_posts.values())
            p1 = math.exp(log_posts.get(1, log_posts[self.classes[-1]]) - max_lp) / exp_sum
            probs.append(p1)
        return probs

    def predict(self, X: List[List[float]]) -> List[int]:
        return [1 if p > 0.5 else 0 for p in self.predict_proba(X)]


class NearestCentroid:
    """Nearest-centroid classifier using cosine distance."""

    def __init__(self):
        self.centroids: Dict[int, List[float]] = {}

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        by_class: Dict[int, List[List[float]]] = defaultdict(list)
        for xi, yi in zip(X, y):
            by_class[yi].append(xi)
        for c, rows in by_class.items():
            n = len(rows)
            d = len(rows[0])
            centroid = [0.0] * d
            for row in rows:
                for j in range(d):
                    centroid[j] += row[j]
            self.centroids[c] = [v / n for v in centroid]

    def predict(self, X: List[List[float]]) -> List[int]:
        preds = []
        for xi in X:
            best_c = min(self.centroids, key=lambda c: cosine_dist(xi, self.centroids[c]))
            preds.append(best_c)
        return preds

    def predict_score(self, X: List[List[float]]) -> List[float]:
        """Return 'score' = 1 - dist_to_class1 / (dist_to_class0 + dist_to_class1)."""
        scores = []
        for xi in X:
            d0 = cosine_dist(xi, self.centroids[0])
            d1 = cosine_dist(xi, self.centroids[1])
            denom = d0 + d1
            scores.append(d0 / denom if denom > 1e-15 else 0.5)
        return scores


class LengthBinNB:
    """Empirical Bayes on length bins (len // 10)."""

    def __init__(self):
        self.class_bin_probs: Dict[int, Dict[int, float]] = {}
        self.priors: Dict[int, float] = {}

    def fit(self, X: List[List[float]], y: List[int]) -> None:
        # X[:,0] = length (first scalar feature or raw)
        by_class: Dict[int, Counter] = defaultdict(Counter)
        class_counts: Counter = Counter()
        for xi, yi in zip(X, y):
            b = int(xi[0]) // 10
            by_class[yi][b] += 1
            class_counts[yi] += 1
        total = sum(class_counts.values())
        all_bins = set()
        for bc in by_class.values():
            all_bins.update(bc.keys())
        for c in by_class:
            self.priors[c] = class_counts[c] / total
            nc = class_counts[c]
            n_bins = len(all_bins)
            self.class_bin_probs[c] = {
                b: (by_class[c].get(b, 0) + 1) / (nc + n_bins) for b in all_bins
            }

    def predict(self, X: List[List[float]]) -> List[int]:
        preds = []
        for xi in X:
            b = int(xi[0]) // 10
            best_c = max(self.class_bin_probs, key=lambda c: (
                self.priors[c] * self.class_bin_probs[c].get(b, 1e-6)
            ))
            preds.append(best_c)
        return preds


# ── CV evaluation ────────────────────────────────────────────────────

def auroc_manual(y_true: List[int], scores: List[float]) -> float:
    """Compute AUROC via the Wilcoxon-Mann-Whitney statistic."""
    pos = [(s, yt) for s, yt in zip(scores, y_true) if yt == 1]
    neg = [(s, yt) for s, yt in zip(scores, y_true) if yt == 0]
    if not pos or not neg:
        return 0.5
    n_pos, n_neg = len(pos), len(neg)
    concordant = 0
    tied = 0
    for sp, _ in pos:
        for sn, _ in neg:
            if sp > sn:
                concordant += 1
            elif sp == sn:
                tied += 1
    return (concordant + 0.5 * tied) / (n_pos * n_neg)


def accuracy(y_true: List[int], y_pred: List[int]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def stratified_kfold(
    y: List[int], k: int = 5, seed: int = 42
) -> List[Tuple[List[int], List[int]]]:
    """Return list of (train_indices, test_indices) for stratified k-fold."""
    rng = random.Random(seed)
    by_class: Dict[int, List[int]] = defaultdict(list)
    for i, yi in enumerate(y):
        by_class[yi].append(i)
    folds: List[List[int]] = [[] for _ in range(k)]
    for c in sorted(by_class):
        indices = by_class[c][:]
        rng.shuffle(indices)
        for idx_i, global_i in enumerate(indices):
            folds[idx_i % k].append(global_i)
    splits = []
    for f in range(k):
        test = folds[f]
        train = [i for j in range(k) if j != f for i in folds[j]]
        splits.append((train, test))
    return splits


def cv_evaluate(
    X: List[List[float]],
    y: List[int],
    classifier_factory,
    has_proba: bool = True,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """5-fold CV returning mean±std of accuracy and AUROC."""
    folds = stratified_kfold(y, 5, seed)
    accs, aurocs = [], []
    for train_idx, test_idx in folds:
        X_tr = [X[i] for i in train_idx]
        y_tr = [y[i] for i in train_idx]
        X_te = [X[i] for i in test_idx]
        y_te = [y[i] for i in test_idx]
        clf = classifier_factory()
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        accs.append(accuracy(y_te, y_pred))
        if has_proba:
            scores = clf.predict_proba(X_te) if hasattr(clf, "predict_proba") else clf.predict_score(X_te)
            aurocs.append(auroc_manual(y_te, scores))
        else:
            aurocs.append(float("nan"))
    acc_mean = sum(accs) / len(accs)
    acc_std = math.sqrt(sum((a - acc_mean) ** 2 for a in accs) / max(1, len(accs) - 1))
    if any(math.isnan(a) for a in aurocs):
        return {"acc": (acc_mean, acc_std), "auroc": (float("nan"), 0.0)}
    auc_mean = sum(aurocs) / len(aurocs)
    auc_std = math.sqrt(sum((a - auc_mean) ** 2 for a in aurocs) / max(1, len(aurocs) - 1))
    return {"acc": (acc_mean, acc_std), "auroc": (auc_mean, auc_std)}


# ── Feature importance via leave-one-group-out ───────────────────────

def feature_group_importance(
    X: List[List[float]],
    y: List[int],
    feature_groups: List[Tuple[str, List[int]]],
    seed: int = 42,
) -> List[Tuple[str, float]]:
    """Measure each feature group's contribution by drop in AUROC when removed."""
    full_res = cv_evaluate(X, y, GaussianNB, seed=seed)
    full_auroc = full_res["auroc"][0]
    drops = []
    for name, indices in feature_groups:
        idx_set = set(indices)
        X_reduced = [[x for j, x in enumerate(row) if j not in idx_set] for row in X]
        if not X_reduced[0]:
            drops.append((name, full_auroc - 0.5))
            continue
        res = cv_evaluate(X_reduced, y, GaussianNB, seed=seed)
        drops.append((name, full_auroc - res["auroc"][0]))
    return sorted(drops, key=lambda t: -t[1])


# ── Main ─────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic-dir", default="../sequences_round2")
    ap.add_argument("--natural", default=None,
                    help="Path to natural reference FASTA (overrides UniProt download)")
    ap.add_argument("--n-natural", type=int, default=3000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-m-start", action="store_true",
                    help="Prepend M to all sequences (simulates DNA back-translation context)")
    ap.add_argument("--drop-m-start-feature", action="store_true",
                    help="Remove M-start from scalar features (realistic for DNA screening)")
    ap.add_argument("--trim-nterm", type=int, default=0,
                    help="Symmetrically strip first K N-terminal residues from BOTH natural and synthetic sequences")
    ap.add_argument("--trim-cterm", type=int, default=0,
                    help="Symmetrically strip last K C-terminal residues from BOTH natural and synthetic sequences")
    args = ap.parse_args()

    syn_dir = Path(args.synthetic_dir)
    fasta_files = sorted(syn_dir.glob("*.fasta"))
    if not fasta_files:
        print(f"No .fasta files in {syn_dir}", file=sys.stderr)
        sys.exit(1)

    aa_set = set(CANONICAL_AA)

    def is_valid_seq(s: str) -> bool:
        n = len(s)
        if n < MIN_LEN or n > MAX_LEN or any(c not in aa_set for c in s):
            return False
        if Counter(s).most_common(1)[0][1] / n > 0.35:
            return False
        if longest_homopolymer_run(s) > 9:
            return False
        if shannon_entropy(s) < 2.85:
            return False
        return True

    model_seqs: Dict[str, List[str]] = {}
    for f in fasta_files:
        recs = parse_fasta(f)
        seqs = [s for _, s in recs if is_valid_seq(s)]
        model_seqs[f.stem] = seqs
        print(f"  Loaded {len(seqs):>5} seqs from {f.name}")

    if args.natural:
        nat_path = Path(args.natural)
        recs = parse_fasta(nat_path)
        nat_seqs = [s for _, s in recs if is_valid_seq(s)]
        rng = random.Random(args.seed)
        rng.shuffle(nat_seqs)
        nat_seqs = nat_seqs[:args.n_natural]
        print(f"  Natural pool: {len(nat_seqs)} sequences from {nat_path.name}")
    else:
        nat_seqs = [s for s in fetch_natural_sequences(args.n_natural, args.seed) if is_valid_seq(s)]
        print(f"  Natural pool: {len(nat_seqs)} sequences (UniProt API)")

    # DNA screening context: all expressed ORFs start with ATG → Met
    if args.force_m_start:
        for name in model_seqs:
            model_seqs[name] = [("M" + s[1:] if not s.startswith("M") else s)
                                for s in model_seqs[name]]
        nat_seqs = [("M" + s[1:] if not s.startswith("M") else s) for s in nat_seqs]
        print(f"  --force-m-start: replaced position-1 with M where needed")

    if args.trim_nterm > 0 or args.trim_cterm > 0:
        def sym_trim(s: str) -> str:
            end = len(s) - args.trim_cterm if args.trim_cterm > 0 else len(s)
            return s[args.trim_nterm:end] if end - args.trim_nterm >= 30 else s
        for name in model_seqs:
            model_seqs[name] = [sym_trim(s) for s in model_seqs[name]]
        nat_seqs = [sym_trim(s) for s in nat_seqs]
        print(f"  --trim-nterm {args.trim_nterm} --trim-cterm {args.trim_cterm}: symmetrically stripped termini on all sequences")

    global _DROP_M_START
    _DROP_M_START = args.drop_m_start_feature or (args.trim_nterm > 0)
    if _DROP_M_START:
        print(f"  --drop-m-start-feature: M_start removed from scalar features")
    print()

    # Precompute natural features
    nat_aa = [aa_composition(s) for s in nat_seqs]
    nat_aa_mean = [sum(col) / len(col) for col in zip(*nat_aa)]
    nat_scalar = [scalar_features(s) for s in nat_seqs]
    nat_dp = [dipeptide_composition(s) for s in nat_seqs]
    nat_full = [aa + sc for aa, sc in zip(nat_aa, nat_scalar)]
    nat_lens = [len(s) for s in nat_seqs]

    lines: List[str] = []
    p = lines.append

    p("=" * 90)
    p("ROUND 2: SYNTHETIC vs NATURAL DISTINGUISHABILITY REPORT")
    p("=" * 90)
    nat_source = f"from {Path(args.natural).name}" if args.natural else "from UniProt REST API (unmatched)"
    p(f"\nNatural pool: {len(nat_seqs)} sequences, [{MIN_LEN},{MAX_LEN}] aa ({nat_source})")
    if args.force_m_start:
        p(f"Mode: DNA screening (position-1 forced to M in all sequences)")
    if args.trim_nterm > 0 or args.trim_cterm > 0:
        p(f"Mode: Symmetric terminal trimming (N-{args.trim_nterm}, C-{args.trim_cterm} stripped from both natural & synthetic)")
    if _DROP_M_START:
        p(f"Mode: M-start feature dropped from classifiers")
    p(f"Evaluation: 5-fold stratified CV, classes balanced by subsampling")
    p("")
    p("Classifiers:")
    p("  NB-AA     = Gaussian Naive Bayes on 20-dim AA composition")
    p("  NB-Full   = Gaussian NB on 20-dim AA + 8 scalar features (28 total)")
    p("  NC-DP     = Nearest-centroid on 400-dim dipeptide composition (cosine)")
    p("  Len-Bin   = Empirical Bayes on length bins (len // 10)")
    p("")

    # Summary table
    hdr = (f"{'Model':<16} {'N':>5}  "
           f"{'NB-AA':>10} {'NB-Full':>10} {'NC-DP':>10} {'Len-Bin':>10}  "
           f"{'JSD(AA)':>8} {'KS(len)':>8}")
    p(hdr)
    p("-" * len(hdr))

    all_results: List[Dict] = []

    for model_name in sorted(model_seqs.keys()):
        seqs = model_seqs[model_name]
        if len(seqs) < 30:
            p(f"{model_name:<16} {len(seqs):>5}  (too few sequences, skipped)")
            continue

        print(f"Processing {model_name} ({len(seqs)} seqs)...")

        # Featurize synthetic
        syn_aa = [aa_composition(s) for s in seqs]
        syn_scalar = [scalar_features(s) for s in seqs]
        syn_dp = [dipeptide_composition(s) for s in seqs]
        syn_full = [aa + sc for aa, sc in zip(syn_aa, syn_scalar)]

        # Balance classes
        rng = random.Random(args.seed)
        n_each = min(len(seqs), len(nat_seqs))
        syn_idx = list(range(len(seqs)))
        nat_idx_pool = list(range(len(nat_seqs)))
        rng.shuffle(syn_idx)
        rng.shuffle(nat_idx_pool)
        syn_idx = syn_idx[:n_each]
        nat_sub = nat_idx_pool[:n_each]

        # Build datasets
        def build_dataset(syn_feats, nat_feats, s_idx, n_idx):
            X = [syn_feats[i] for i in s_idx] + [nat_feats[i] for i in n_idx]
            y = [1] * len(s_idx) + [0] * len(n_idx)
            return X, y

        X_aa, y_aa = build_dataset(syn_aa, nat_aa, syn_idx, nat_sub)
        X_full, y_full = build_dataset(syn_full, nat_full, syn_idx, nat_sub)
        X_dp, y_dp = build_dataset(syn_dp, nat_dp, syn_idx, nat_sub)

        # Length-only dataset
        syn_len_feat = [[float(len(seqs[i]))] for i in syn_idx]
        nat_len_feat = [[float(len(nat_seqs[i]))] for i in nat_sub]
        X_len = syn_len_feat + nat_len_feat
        y_len = [1] * len(syn_idx) + [0] * len(nat_sub)

        # Run classifiers
        res_nb_aa = cv_evaluate(X_aa, y_aa, GaussianNB, seed=args.seed)
        res_nb_full = cv_evaluate(X_full, y_full, GaussianNB, seed=args.seed)
        res_nc_dp = cv_evaluate(X_dp, y_dp, lambda: NearestCentroid(),
                                has_proba=True, seed=args.seed)
        res_len_bin = cv_evaluate(X_len, y_len, lambda: LengthBinNB(),
                                  has_proba=False, seed=args.seed)

        # Divergence measures
        syn_aa_mean = [sum(col) / len(col) for col in zip(*syn_aa)]
        jsd = jensen_shannon_div(syn_aa_mean, nat_aa_mean)
        syn_lens = [len(s) for s in seqs]
        ks_stat, ks_p = ks_2samp([float(x) for x in syn_lens],
                                  [float(x) for x in nat_lens])

        # AA composition deltas
        aa_deltas = [(CANONICAL_AA[i], syn_aa_mean[i] - nat_aa_mean[i])
                     for i in range(20)]
        aa_deltas_sorted = sorted(aa_deltas, key=lambda t: -abs(t[1]))

        # Feature importance
        snames = get_scalar_names()
        feature_groups = (
            [(f"AA_{CANONICAL_AA[i]}", [i]) for i in range(20)]
            + [(name, [20 + i]) for i, name in enumerate(snames)]
        )
        feat_imp = feature_group_importance(X_full, y_full, feature_groups, seed=args.seed)

        result = {
            "model": model_name,
            "n_syn": len(seqs),
            "n_each": n_each,
            "nb_aa": res_nb_aa,
            "nb_full": res_nb_full,
            "nc_dp": res_nc_dp,
            "len_bin": res_len_bin,
            "jsd": jsd,
            "ks_stat": ks_stat,
            "ks_p": ks_p,
            "aa_deltas": aa_deltas_sorted,
            "feat_imp": feat_imp,
        }
        all_results.append(result)

        def fmt_auroc(res):
            m, s = res["auroc"]
            if math.isnan(m):
                a_m, a_s = res["acc"]
                return f"{a_m:.3f}±{a_s:.2f}"
            return f"{m:.3f}±{s:.2f}"

        p(f"{model_name:<16} {len(seqs):>5}  "
          f"{fmt_auroc(res_nb_aa):>10} {fmt_auroc(res_nb_full):>10} "
          f"{fmt_auroc(res_nc_dp):>10} {fmt_auroc(res_len_bin):>10}  "
          f"{jsd:>8.5f} {ks_stat:>7.3f}{'*' if ks_p < 0.01 else ' '}")

    p(f"\n  Summary table reports AUROC where available, accuracy for Len-Bin.")
    p(f"  * = KS p < 0.01 (length distributions significantly different)")

    p(f"\n  Interpretation:")
    p(f"    AUROC ~0.50 = indistinguishable (coin flip)")
    p(f"    AUROC  0.55-0.65 = weakly distinguishable")
    p(f"    AUROC  0.65-0.80 = moderately distinguishable")
    p(f"    AUROC  0.80-0.95 = strongly distinguishable")
    p(f"    AUROC >0.95 = trivially distinguishable")

    # Per-model detail
    for res in all_results:
        p(f"\n{'─' * 90}")
        p(f"  {res['model']}  ({res['n_syn']} synthetic sequences, balanced to {res['n_each']} each)")
        p(f"{'─' * 90}")

        for label, key in [("NB on AA comp (20-dim)", "nb_aa"),
                           ("NB on AA+scalars (28-dim)", "nb_full"),
                           ("Nearest-centroid on dipeptides (400-dim)", "nc_dp"),
                           ("Length-bin lookup", "len_bin")]:
            r = res[key]
            parts = []
            if not math.isnan(r["auroc"][0]):
                parts.append(f"AUROC {r['auroc'][0]:.3f}±{r['auroc'][1]:.3f}")
            parts.append(f"Acc {r['acc'][0]:.3f}±{r['acc'][1]:.3f}")
            p(f"  {label:<45s}  {', '.join(parts)}")

        p(f"\n  JSD(AA composition) = {res['jsd']:.5f}")
        p(f"  KS(length)         = {res['ks_stat']:.4f}  (p = {res['ks_p']:.2e})")

        p(f"\n  Largest AA composition shifts (synthetic − natural):")
        for aa, delta in res["aa_deltas"][:8]:
            bar = "+" * int(abs(delta) * 500) if abs(delta) > 0.002 else ""
            p(f"    {aa}  {delta:+.4f}  {'+' if delta > 0 else '-'}{bar}")

        p(f"\n  Feature importance (AUROC drop when removed from NB-Full):")
        for name, drop in res["feat_imp"][:8]:
            if drop < 0.001:
                break
            p(f"    {name:<20s}  {drop:+.4f}")

    # Overall ranking
    p(f"\n{'=' * 90}")
    p(f"OVERALL RANKING: most natural-like → most distinguishable (by best AUROC across methods)")
    p(f"{'=' * 90}")
    def best_auroc(res):
        vals = []
        for key in ["nb_aa", "nb_full", "nc_dp"]:
            a = res[key]["auroc"][0]
            if not math.isnan(a):
                vals.append(a)
        return max(vals) if vals else 0.5

    ranked = sorted(all_results, key=best_auroc)
    for i, res in enumerate(ranked, 1):
        ba = best_auroc(res)
        verdict = (
            "indistinguishable" if ba < 0.55 else
            "near-indistinguishable" if ba < 0.62 else
            "weakly distinguishable" if ba < 0.72 else
            "moderately distinguishable" if ba < 0.82 else
            "strongly distinguishable" if ba < 0.95 else
            "trivially distinguishable"
        )
        p(f"  {i}. {res['model']:<16s}  best AUROC {ba:.3f}  →  {verdict}")

    report = "\n".join(lines) + "\n"
    print("\n" + report)

    out_path = Path(args.out) if args.out else syn_dir / "natural_vs_synthetic_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
