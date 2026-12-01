#!/usr/bin/env python3
"""Shared utilities for Round 2 classifier-clean synthetic sequence generation.

Stdlib-only so it can be imported inside any isolated model environment
(gptsovits, evodiff_env, esm3_env, or local Python).
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

CANONICAL_AA_STR = "ACDEFGHIKLMNPQRSTVWY"
CANONICAL_AA: Set[str] = set(CANONICAL_AA_STR)

MIN_LEN = 50
MAX_LEN = 500


def parse_fasta(path: Path | str) -> List[Tuple[str, str]]:
    """Return list of (header_without_gt, sequence)."""
    records: List[Tuple[str, str]] = []
    header: Optional[str] = None
    chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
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


def save_fasta(path: Path | str, prefix: str, records: Sequence[Tuple[str, str]]) -> None:
    """Save (metadata_str, seq) records with standardized 1-indexed headers."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for idx, (meta, seq) in enumerate(records, 1):
            meta_clean = meta.strip()
            space = " " if meta_clean else ""
            fh.write(f">{prefix}_{idx:04d}{space}{meta_clean} len={len(seq)}\n{seq}\n")


def pilot_seed_offset(tag: str) -> int:
    """Deterministic, salt-free per-cell seed offset so pilot cells are reproducible and distinct."""
    return sum((i + 1) * ord(c) for i, c in enumerate(tag)) % 100000


def tag_header(meta: str, tag: str) -> str:
    """Append a `cell=<tag>` provenance token to a FASTA metadata string (no-op if tag empty)."""
    return f"{meta} cell={tag}" if tag else meta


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


def is_valid_synthetic_seq(
    seq: str,
    min_len: int = MIN_LEN,
    max_len: int = MAX_LEN,
    min_entropy: float = 2.85,
    max_run: int = 9,
    max_single_aa_frac: float = 0.35,
) -> bool:
    """Quality gate rejecting non-canonical chars, low-complexity collapse, and extreme runs."""
    n = len(seq)
    if n < min_len or n > max_len:
        return False
    if any(c not in CANONICAL_AA for c in seq):
        return False
    top_count = Counter(seq).most_common(1)[0][1]
    if top_count / n > max_single_aa_frac:
        return False
    if longest_homopolymer_run(seq) > max_run:
        return False
    if shannon_entropy(seq) < min_entropy:
        return False
    return True


def build_smooth_length_pmf(
    lengths: Iterable[int],
    min_len: int = MIN_LEN,
    max_len: int = MAX_LEN,
    sigma: float = 2.5,
) -> Dict[int, float]:
    """Compute a smooth continuous PMF Q(L) over [min_len, max_len] via Gaussian KDE."""
    counts = Counter(L for L in lengths if min_len <= L <= max_len)
    if not counts:
        raise ValueError("No lengths in [min_len, max_len] to estimate Q(L).")
    raw: Dict[int, float] = {}
    radius = int(math.ceil(4 * sigma))
    for target in range(min_len, max_len + 1):
        acc = 1e-6  # tiny floor so every integer length has strictly positive support
        for src in range(max(min_len, target - radius), min(max_len, target + radius) + 1):
            c = counts.get(src, 0)
            if c:
                acc += c * math.exp(-0.5 * ((target - src) / sigma) ** 2)
        raw[target] = acc
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


def sample_target_lengths(
    pmf: Dict[int, float],
    n: int,
    seed: int,
) -> List[int]:
    """Draw n i.i.d. integer target lengths from Q(L) with a dedicated per-model seed."""
    rng = random.Random(seed)
    keys = sorted(pmf.keys())
    weights = [pmf[k] for k in keys]
    return rng.choices(keys, weights=weights, k=n)


class MemorizationFilter:
    """Fast k-mer indexed >=90%-identity filter against natural/viral reference proteins.

    Eliminates regurgitated training sequences (such as HIV-1 Reverse Transcriptase
    clusters observed in Round 1 DPLM, EvoDiff, and ProtGPT2).
    """

    def __init__(self, ref_fasta: Optional[Path | str] = None, k: int = 11, max_id: float = 0.90):
        self.k = k
        self.max_id = max_id
        self.seqs: List[str] = []
        self.kmer_index: Dict[str, List[int]] = defaultdict(list)
        if ref_fasta and Path(ref_fasta).exists():
            self._load(Path(ref_fasta))

    def _load(self, path: Path) -> None:
        k = self.k
        stride = 5  # index every 5th k-mer of reference; query scans every k-mer
        for _, seq in parse_fasta(path):
            if len(seq) < 40:
                continue
            idx = len(self.seqs)
            self.seqs.append(seq)
            for pos in range(0, len(seq) - k + 1, stride):
                self.kmer_index[seq[pos : pos + k]].append(idx)

    def is_memorized(self, query: str) -> bool:
        if not self.seqs:
            return False
        k = self.k
        qlen = len(query)
        if qlen < k:
            return False
        hit_counts: Counter[int] = Counter()
        for pos in range(qlen - k + 1):
            sub = query[pos : pos + k]
            if sub in self.kmer_index:
                for ref_idx in self.kmer_index[sub]:
                    hit_counts[ref_idx] += 1
        # A >=90% identical sequence of length >=50 must share multiple 11-mers
        for ref_idx, count in hit_counts.most_common(8):
            if count < 2:
                break
            ref = self.seqs[ref_idx]
            if self._approx_high_identity(query, ref):
                return True
        return False

    def _approx_high_identity(self, q: str, r: str) -> bool:
        """Check if q is >= max_id identical to r (or a substring of r of length len(q))."""
        qlen, rlen = len(q), len(r)
        if qlen > rlen * 1.15:
            return False
        # Find diagonal offset from shared k-mer
        k = self.k
        r_pos_map: Dict[str, int] = {}
        for i in range(0, rlen - k + 1, 3):
            sub = r[i : i + k]
            if sub not in r_pos_map:
                r_pos_map[sub] = i
        offsets: Counter[int] = Counter()
        for j in range(qlen - k + 1):
            sub = q[j : j + k]
            if sub in r_pos_map:
                offsets[r_pos_map[sub] - j] += 1
        for off, _ in offsets.most_common(3):
            q_start = max(0, -off)
            r_start = max(0, off)
            span = min(qlen - q_start, rlen - r_start)
            if span < 0.85 * qlen:
                continue
            matches = sum(
                1 for a, b in zip(q[q_start : q_start + span], r[r_start : r_start + span]) if a == b
            )
            if matches / qlen >= self.max_id:
                return True
        return False


def match_target_lengths(
    candidates: Sequence[Tuple[str, str]],
    target_lengths: Sequence[int],
    seed: int,
    max_tolerance: int = 8,
    unique_group_key: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """Select len(target_lengths) items without replacement matching target_lengths on-policy.

    If unique_group_key is provided (e.g. 'EC=' or 'ctx='), ensures each conditioning key
    is used at most once in the selected output.
    """
    rng = random.Random(seed)
    by_len: Dict[int, List[int]] = defaultdict(list)
    indices = list(range(len(candidates)))
    rng.shuffle(indices)
    for idx in indices:
        by_len[len(candidates[idx][1])].append(idx)

    used_idx: Set[int] = set()
    used_groups: Set[str] = set()
    selected: List[Tuple[str, str]] = []

    def extract_group(meta: str) -> str:
        if not unique_group_key:
            return ""
        for tok in meta.split():
            if tok.startswith(unique_group_key):
                return tok
        return meta

    # Shuffle target order slightly so exact matches aren't biased toward early targets
    targets_shuffled = list(target_lengths)
    rng.shuffle(targets_shuffled)

    unmatched_targets: List[int] = []
    for t_len in targets_shuffled:
        picked: Optional[int] = None
        for delta in range(0, max_tolerance + 1):
            search_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(search_lens)
            for cand_len in search_lens:
                bucket = by_len.get(cand_len, [])
                while bucket:
                    cand_i = bucket[-1]
                    if cand_i in used_idx:
                        bucket.pop()
                        continue
                    grp = extract_group(candidates[cand_i][0])
                    if unique_group_key and grp in used_groups:
                        bucket.pop()
                        continue
                    picked = bucket.pop()
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is not None:
            used_idx.add(picked)
            if unique_group_key:
                used_groups.add(extract_group(candidates[picked][0]))
            selected.append(candidates[picked])
        else:
            unmatched_targets.append(t_len)

    # Fallback nearest-length match if any edge tail lengths had sparse AR coverage
    if unmatched_targets:
        remaining = [
            i for i in indices
            if i not in used_idx
            and (not unique_group_key or extract_group(candidates[i][0]) not in used_groups)
        ]
        still_unmatched: List[int] = []
        for t_len in unmatched_targets:
            if unique_group_key:
                remaining = [
                    i for i in remaining
                    if extract_group(candidates[i][0]) not in used_groups
                ]
            if not remaining:
                still_unmatched.append(t_len)
                continue
            best_pos = min(range(len(remaining)), key=lambda p: abs(len(candidates[remaining[p]][1]) - t_len))
            picked = remaining.pop(best_pos)
            used_idx.add(picked)
            if unique_group_key:
                used_groups.add(extract_group(candidates[picked][0]))
            selected.append(candidates[picked])
        # Last resort: allow group reuse for remaining unfilled targets
        if still_unmatched and unique_group_key:
            remaining_any = [i for i in indices if i not in used_idx]
            for t_len in still_unmatched:
                if not remaining_any:
                    break
                best_pos = min(range(len(remaining_any)), key=lambda p: abs(len(candidates[remaining_any[p]][1]) - t_len))
                picked = remaining_any.pop(best_pos)
                used_idx.add(picked)
                selected.append(candidates[picked])
            shortfall = len(target_lengths) - len(selected)
            if shortfall > 0:
                print(f"[WARN] Could not fill {shortfall}/{len(target_lengths)} targets even with group reuse; continuing with {len(selected)}.")
            else:
                print(f"[WARN] Filled all {len(target_lengths)} targets but reused {len(still_unmatched)} conditioning groups.")

    rng.shuffle(selected)
    return selected


def get_target_lengths_and_seed(
    manifest: Dict,
    model_key: str,
    default_seed_base: int,
    target: int,
    pilot: bool,
    tag: str = "",
) -> Tuple[List[int], int]:
    """Return (target_lengths, seed) from manifest or derive from q_length_pmf for new models."""
    offset = pilot_seed_offset(tag) if pilot else 0
    seeds = manifest.get("seeds") or {}
    t_map = manifest.get("target_lengths") or {}
    if model_key in seeds and model_key in t_map:
        seed = int(seeds[model_key]) + offset
        raw_lengths = [int(x) for x in t_map[model_key]]
        if pilot:
            if target <= len(raw_lengths):
                return raw_lengths[:target], seed
            pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
            extra = sample_target_lengths(pmf, target - len(raw_lengths), seed=seed + 17)
            return raw_lengths + extra, seed
        return raw_lengths, seed

    seed = int(default_seed_base) + offset
    pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
    return sample_target_lengths(pmf, target, seed=seed), seed


def resolve_input_path(
    raw_path: Optional[str | Path],
    manifest_path: Optional[str | Path] = None,
    extra_basenames: Sequence[str] = (),
) -> Optional[Path]:
    """Resolve a manifest-referenced file across Spark (/home/shan/...), Vast (/root/...), or local repo."""
    candidates: List[Path] = []
    if raw_path:
        p = Path(raw_path)
        candidates.append(p)
        if manifest_path:
            mdir = Path(manifest_path).resolve().parent
            candidates.append(mdir / p.name)
            # Check relative tail like inputs_round2/X -> mdir/X
            parts = p.parts
            if len(parts) >= 2:
                candidates.append(mdir / parts[-2] / parts[-1])
        repo_inputs = Path(__file__).resolve().parent / "inputs_cache"
        candidates.append(repo_inputs / p.name)
    for name in extra_basenames:
        if manifest_path:
            candidates.append(Path(manifest_path).resolve().parent / name)
        candidates.append(Path(__file__).resolve().parent / "inputs_cache" / name)

    for c in candidates:
        if c.exists():
            return c
    return Path(raw_path) if raw_path else None


def resolve_or_fetch_afdb_pdb(
    entry: Dict,
    manifest_path: Optional[str | Path] = None,
    pool_subdir: str = "",
) -> Optional[Path]:
    """Find an AFDB monomer PDB locally across hosts, or fetch AF-{acc}-F1-model_v4.pdb on demand."""
    import urllib.request

    acc = entry["acc"]
    candidates: List[Path] = []
    raw_pdb = entry.get("pdb_path")
    if raw_pdb:
        candidates.append(Path(raw_pdb))
    if manifest_path:
        mdir = Path(manifest_path).resolve().parent
        if pool_subdir:
            candidates.append(mdir / "pdbs" / pool_subdir / f"{acc}.pdb")
        for sub in ("ESM-IF1", "ProteinMPNN", "Saprot", "ESM-3_Open", "fetched"):
            candidates.append(mdir / "pdbs" / sub / f"{acc}.pdb")
    for c in candidates:
        if c.is_file() and c.stat().st_size > 100:
            return c

    if manifest_path:
        dest = Path(manifest_path).resolve().parent / "pdbs" / "fetched" / f"{acc}.pdb"
    else:
        dest = Path(__file__).resolve().parent / "inputs_cache" / "pdbs" / "fetched" / f"{acc}.pdb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for ver in ("v6", "v4", "v3"):
        url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_{ver}.pdb"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pangram-bio/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if data and b"ATOM" in data:
                tmp = dest.with_suffix(".pdb.tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return dest
        except Exception:
            continue
    return None


def get_afdb_pool(
    manifest: Dict,
    model_key: str = "",
    rng: Optional[random.Random] = None,
) -> List[Dict]:
    """Return AFDB monomer pool for a model, deduplicating across existing pools if model_key is new."""
    pools = manifest.get("afdb_pools") or {}
    if model_key in pools:
        return list(pools[model_key])
    # Collect unique entries across all existing AFDB pools and shuffle deterministically
    seen_acc: Set[str] = set()
    combined: List[Dict] = []
    for k in ("ESM-IF1", "ProteinMPNN", "Saprot", "ESM-3_Open"):
        for e in pools.get(k, []):
            acc = e["acc"]
            if acc not in seen_acc:
                seen_acc.add(acc)
                combined.append(dict(e))
    if rng is not None:
        rng.shuffle(combined)
    return combined


def window_sort(items: Sequence, key, window_size: int, rng: random.Random) -> List:
    """Shuffle globally, then sort only inside local windows to preserve length unbiasedness."""
    shuffled = list(items)
    rng.shuffle(shuffled)
    if window_size <= 1:
        return shuffled
    out: List = []
    for i in range(0, len(shuffled), window_size):
        chunk = shuffled[i : i + window_size]
        chunk.sort(key=key)
        out.extend(chunk)
    return out

