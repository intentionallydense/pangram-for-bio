#!/usr/bin/env python3
"""Statistical sanity & Waves 2-6 parity audit for Wave-7 Matched-Natural canary / production outputs.

Compares each of the 9 Wave-7 conditioned cells (`w7_<cell>.fasta` + `w7_matched_pairs.tsv`) against:
  1. Its paired `AuxNatV26_*` natural target sequences (`round2/natural_aux_hardmine_v26.fasta`), and
  2. The exact same generator cell's sequences and pair statistics from Waves 2 / 4 / 5 / 5.5 / 6
     (`round2/matched_family_pairs_v3.tsv` + prior-wave FASTAs).

Calibrates small-sample composition comparisons (`JSD(W7 || Prior)` and dipeptide cosine distance)
against a 250-draw finite-sample bootstrap 95th-percentile null (`N_w7` sequences drawn from `Prior`),
so even a 12-16 sequence/cell canary pass produces an unconfounded PASS / WARN / FAIL readout.

Usage:
  # Audit a completed Wave-7 canary pass:
  python round2/audit_wave7_canary.py \
    --canary-raw sequences_wave7_canary \
    --canary-filt sequences_wave7_canary_filtered \
    --out sequences_wave7_canary_filtered/wave7_canary_audit_report.txt

  # Dry-run / self-calibrate against prior waves locally (no GPU outputs required):
  python round2/audit_wave7_canary.py --self-check-prior --mock-n 16
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))
from common import CANONICAL_AA_STR, parse_fasta  # noqa: E402

AA_INDEX = {aa: idx for idx, aa in enumerate(CANONICAL_AA_STR)}
HYDROPHOBIC = set("AILMFWV")
CHARGED = set("DEKR")

# (w7_cell_stem, canon_cell_name, conditioning_kind, expected_header_regex, prior_fasta_relpaths)
CELL_SPECS: Tuple[Tuple[str, str, str, str, Tuple[str, ...]], ...] = (
    (
        "w7_proteinmpnn",
        "ProteinMPNN",
        "structure",
        r"T=0\.[234]\b",
        ("sequences_round2/ProteinMPNN.fasta",),
    ),
    (
        "w7_saprot",
        "Saprot",
        "structure",
        r"T=0\.[358]\b",
        ("sequences_round2/Saprot.fasta",),
    ),
    (
        "w7_esm_if1",
        "ESM-IF1",
        "structure",
        r"T=0\.[357]\b",
        ("sequences_round2/ESM-IF1.fasta", "sequences_wave55_filtered/w55_esm_if1.fasta"),
    ),
    (
        "w7_esm3",
        "ESM-3_Open",
        "structure",
        r"T=(?:0\.[578]|0\.9|1\.[01])\b",
        ("sequences_round2/ESM-3_Open.fasta",),
    ),
    (
        "w7_dplm2_invfold",
        "dplm2_650m_invfold",
        "structure",
        r"sampling=annealing@2\.0:0\.1\b",
        ("sequences_wave4_filtered/dplm2_650m_invfold.fasta",),
    ),
    (
        "w7_poet2_struct",
        "poet2_struct",
        "structure",
        r"protocol=struct\b.*T=1\.0\b.*topp=0\.95\b",
        (
            "sequences_wave4_filtered/poet2_struct.fasta",
            "sequences_wave5_filtered/w5_poet2_struct.fasta",
            "sequences_wave55_filtered/w55_poet2_struct.fasta",
            "sequences_wave6_filtered/w6_poet2_struct.fasta",
        ),
    ),
    (
        "w7_protmamba_qlfix",
        "protmamba_qlfix",
        "homolog",
        r"T=0\.92\b.*topp=0\.95\b",
        (
            "sequences_wave4_filtered/protmamba_qlfix.fasta",
            "sequences_wave5_filtered/w5_protmamba_qlfix.fasta",
            "sequences_wave55_filtered/w55_protmamba_qlfix.fasta",
            "sequences_wave6_filtered/w6_protmamba_qlfix.fasta",
        ),
    ),
    (
        "w7_dayhoff_3b_homolog",
        "dayhoff_3b_homolog",
        "homolog",
        r"T=1\.0\b.*topp=0\.95\b",
        (
            "sequences_wave4_filtered/dayhoff_3b_homolog.fasta",
            "sequences_wave5_filtered/w5_dayhoff_3b_homolog.fasta",
            "sequences_wave55_filtered/w55_dayhoff_3b_homolog.fasta",
            "sequences_wave6_filtered/w6_dayhoff_3b_homolog.fasta",
        ),
    ),
    (
        "w7_poet2_homolog",
        "poet2_homolog",
        "homolog",
        r"protocol=homolog\b.*T=1\.0\b.*topp=0\.95\b",
        (
            "sequences_wave4_filtered/poet2_homolog.fasta",
            "sequences_wave5_filtered/w5_poet2_homolog.fasta",
            "sequences_wave55_filtered/w55_poet2_homolog.fasta",
            "sequences_wave6_filtered/w6_poet2_homolog.fasta",
        ),
    ),
)


def aa_freq_vec(seqs: Sequence[str], pseudocount: float = 1e-8) -> List[float]:
    counts = [pseudocount] * 20
    for s in seqs:
        for ch in s:
            idx = AA_INDEX.get(ch)
            if idx is not None:
                counts[idx] += 1.0
    tot = sum(counts)
    return [c / tot for c in counts]


def js_divergence_bits(p: Sequence[float], q: Sequence[float]) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m) if pi > 0 and mi > 0)
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m) if qi > 0 and mi > 0)
    return 0.5 * (kl_pm + kl_qm)


def dipeptide_vec(seqs: Sequence[str]) -> List[float]:
    vec = [0.0] * 400
    for s in seqs:
        for i in range(len(s) - 1):
            a = AA_INDEX.get(s[i])
            b = AA_INDEX.get(s[i + 1])
            if a is not None and b is not None:
                vec[a * 20 + b] += 1.0
    tot = sum(vec)
    if tot <= 0:
        return [1.0 / 400.0] * 400
    return [v / tot for v in vec]


def cosine_distance(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu <= 0 or nv <= 0:
        return 1.0
    return max(0.0, 1.0 - (dot / (nu * nv)))


def seq_shannon_entropy(seq: str) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    c = Counter(seq)
    return -sum((v / n) * math.log2(v / n) for v in c.values() if v > 0)


def max_homopolymer_run(seq: str) -> int:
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


def quantile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def bootstrap_finite_sample_null(
    prior_seqs: Sequence[str],
    sample_n: int,
    n_draws: int = 250,
    seed: int = 20261125,
) -> Tuple[float, float]:
    """Return 95th-percentile `(jsd_bits_p95, dipep_cos_dist_p95)` for `sample_n` draws from `prior_seqs`."""
    if not prior_seqs or sample_n <= 0:
        return 0.02, 0.05
    k = min(sample_n, len(prior_seqs))
    p_full = aa_freq_vec(prior_seqs)
    dp_full = dipeptide_vec(prior_seqs)
    rng = random.Random(seed)
    jsds: List[float] = []
    dp_dists: List[float] = []
    for _ in range(n_draws):
        sub = rng.sample(prior_seqs, k)
        jsds.append(js_divergence_bits(aa_freq_vec(sub), p_full))
        dp_dists.append(cosine_distance(dipeptide_vec(sub), dp_full))
    return quantile(jsds, 0.95), quantile(dp_dists, 0.95)


def load_prior_reference(
    repo_root: Path,
    pairs_v3_tsv: Path,
) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], Dict[str, List[float]]]:
    prior_seqs: Dict[str, List[str]] = defaultdict(list)
    for _, canon_cell, _, _, rel_fastas in CELL_SPECS:
        seen = set()
        for rel in rel_fastas:
            fp = repo_root / rel
            if fp.is_file():
                for _, seq in parse_fasta(fp):
                    su = seq.strip().upper()
                    if su and su not in seen:
                        seen.add(su)
                        prior_seqs[canon_cell].append(su)

    prior_fident: Dict[str, List[float]] = defaultdict(list)
    prior_len_ratio: Dict[str, List[float]] = defaultdict(list)
    if pairs_v3_tsv.is_file():
        with open(pairs_v3_tsv, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row.get("is_train_excluded") == "1":
                    continue
                cell = row.get("cell", "")
                cond = row.get("conditioning", "")
                try:
                    fid = float(row.get("syn_nat_fident") or 0.0)
                    sl = float(row.get("syn_len") or 0.0)
                    nl = float(row.get("nat_len") or 0.0)
                except ValueError:
                    continue
                if cond == "homolog" and not (0.25 <= fid < 0.90):
                    continue
                if cond == "structure" and not (0.0 < fid < 0.90):
                    continue
                if fid > 0.0:
                    prior_fident[cell].append(fid)
                if sl > 0 and nl > 0:
                    prior_len_ratio[cell].append(sl / nl)
    return prior_seqs, prior_fident, prior_len_ratio


def load_aux_nat_map(aux_fasta: Path) -> Dict[str, Tuple[str, str]]:
    out: Dict[str, Tuple[str, str]] = {}
    if not aux_fasta.is_file():
        return out
    for hdr, seq in parse_fasta(aux_fasta):
        aid = hdr.split()[0]
        m_st = re.search(r"(?:^|\s)stratum=(\S+)", hdr)
        out[aid] = (seq.strip().upper(), m_st.group(1) if m_st else "Unknown")
    return out


def evaluate_cells(
    canary_raw_dir: Optional[Path],
    canary_filt_dir: Optional[Path],
    repo_root: Path,
    self_check_prior: bool = False,
    mock_n: int = 16,
) -> Tuple[str, int]:
    pairs_v3_tsv = repo_root / "round2" / "matched_family_pairs_v3.tsv"
    aux_fasta = repo_root / "round2" / "natural_aux_hardmine_v26.fasta"
    prior_seqs_map, prior_fid_map, prior_lrat_map = load_prior_reference(repo_root, pairs_v3_tsv)
    aux_map = load_aux_nat_map(aux_fasta)

    w7_pair_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    if not self_check_prior and canary_filt_dir is not None:
        pairs_w7_tsv = canary_filt_dir / "w7_matched_pairs.tsv"
        if pairs_w7_tsv.is_file():
            with open(pairs_w7_tsv, "r", encoding="utf-8") as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    w7_pair_rows[r["cell"]].append(r)

    lines: List[str] = []
    mode_lbl = f"PRIOR-WAVE SELF-CALIBRATION (mock_n={mock_n})" if self_check_prior else "WAVE-7 CANARY STATISTICAL PARITY AUDIT"
    lines.append("=" * 112)
    lines.append(f"  {mode_lbl}")
    lines.append("=" * 112)
    lines.append(
        f"{'Cell':<22} | {'Raw->Conf':>9} | {'Strata':>6} | {'W7 fident (Prior med[IQR])':<27} | "
        f"{'L_syn/L_nat':<13} | {'JSD(W7||Prior) [p95]':<21} | {'Status'}"
    )
    lines.append("-" * 112)

    detail_blocks: List[str] = []
    n_fail = 0
    n_warn = 0
    rng = random.Random(20260707)

    for w7_stem, canon_cell, cond_kind, hdr_regex, _ in CELL_SPECS:
        p_seqs = prior_seqs_map.get(canon_cell, [])
        p_fids = prior_fid_map.get(canon_cell, [])
        p_lrats = prior_lrat_map.get(canon_cell, [])

        if self_check_prior:
            k = min(mock_n, len(p_seqs))
            c_seqs = rng.sample(p_seqs, k) if k > 0 else []
            c_hdrs = [f"{canon_cell}_mock" for _ in c_seqs]
            raw_n = len(c_seqs)
            drift_n = 0
            c_fids = rng.sample(p_fids, min(mock_n, len(p_fids))) if p_fids else []
            c_lrats = [1.0] * len(c_seqs) if cond_kind == "structure" else (
                rng.sample(p_lrats, min(mock_n, len(p_lrats))) if p_lrats else [1.0] * len(c_seqs)
            )
            paired_nat_seqs = rng.sample([v[0] for v in aux_map.values()], min(len(c_seqs), len(aux_map))) if aux_map else []
            strata_seen = {"DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains", "Pre2021_InDist"}
            hdr_ok = len(c_seqs)
            nctx_counts: Counter[str] = Counter()
        else:
            raw_fp = (canary_raw_dir / f"{w7_stem}.fasta") if canary_raw_dir else Path("/nonexistent")
            filt_fp = (canary_filt_dir / f"{w7_stem}.fasta") if canary_filt_dir else Path("/nonexistent")
            drift_fp = (canary_raw_dir / "unmatched_drift" / f"{w7_stem}_drift.fasta") if canary_raw_dir else Path("/nonexistent")

            raw_recs = parse_fasta(raw_fp) if raw_fp.is_file() else []
            filt_recs = parse_fasta(filt_fp) if filt_fp.is_file() else []
            drift_recs = parse_fasta(drift_fp) if drift_fp.is_file() else []

            raw_n = len(raw_recs)
            drift_n = len(drift_recs)
            c_hdrs = [h for h, _ in filt_recs]
            c_seqs = [s.strip().upper() for _, s in filt_recs]

            prows = w7_pair_rows.get(canon_cell, [])
            c_fids = [float(r["syn_nat_fident"]) for r in prows if r.get("syn_nat_fident") is not None]
            c_lrats = [
                float(r["syn_len"]) / max(1.0, float(r["nat_len"]))
                for r in prows
                if r.get("syn_len") and r.get("nat_len")
            ]
            paired_nat_seqs = [aux_map[r["nat_id"]][0] for r in prows if r.get("nat_id") in aux_map]
            strata_seen = {r["nat_stratum"] for r in prows if r.get("nat_stratum")}
            hdr_pat = re.compile(hdr_regex)
            hdr_ok = sum(1 for h in c_hdrs if hdr_pat.search(h))
            nctx_counts = Counter()
            if cond_kind == "homolog":
                for h in c_hdrs:
                    m_nc = re.search(r"(?:^|\s)n_ctx=(\d+)", h)
                    if m_nc:
                        nctx_counts["n_ctx=1" if int(m_nc.group(1)) <= 1 else "n_ctx>=2"] += 1

        conf_n = len(c_seqs)
        issues: List[str] = []
        severities: List[str] = []

        if conf_n == 0:
            issues.append("0 confirmed sequences")
            severities.append("FAIL")
        else:
            if not self_check_prior and hdr_ok < conf_n:
                issues.append(f"header/protocol regex mismatch ({hdr_ok}/{conf_n})")
                severities.append("FAIL")
            if raw_n > 0 and conf_n / raw_n < 0.50:
                issues.append(f"low confirmation yield ({conf_n}/{raw_n})")
                severities.append("WARN")
            if cond_kind == "structure" and c_lrats and any(abs(r - 1.0) > 1e-6 for r in c_lrats):
                issues.append("backbone length mismatch on structure cell")
                severities.append("FAIL")
            if cond_kind == "homolog" and c_fids and any(not (0.25 <= f < 0.90) for f in c_fids):
                issues.append("homolog fident outside [0.25, 0.90)")
                severities.append("FAIL")
            if cond_kind == "structure" and c_fids and any(f >= 0.90 for f in c_fids):
                issues.append("structure recovery >= 0.90 leaked")
                severities.append("FAIL")

        jsd_prior = float("nan")
        jsd_null95 = float("nan")
        dp_dist = float("nan")
        dp_null95 = float("nan")
        jsd_nat = float("nan")
        aa_outliers: List[str] = []

        if c_seqs and p_seqs:
            p_w7 = aa_freq_vec(c_seqs)
            p_pr = aa_freq_vec(p_seqs)
            jsd_prior = js_divergence_bits(p_w7, p_pr)
            jsd_null95, dp_null95 = bootstrap_finite_sample_null(
                p_seqs, sample_n=conf_n, n_draws=250, seed=20261125 + len(canon_cell)
            )
            dp_dist = cosine_distance(dipeptide_vec(c_seqs), dipeptide_vec(p_seqs))
            if paired_nat_seqs:
                jsd_nat = js_divergence_bits(p_w7, aa_freq_vec(paired_nat_seqs))

            # Flag genuinely large distributional shifts beyond finite-sample noise + stratum shift margin
            if jsd_prior > max(jsd_null95 * 3.0, jsd_null95 + 0.015):
                issues.append(f"AA JSD vs prior elevated ({jsd_prior:.4f} > 3x null95 {jsd_null95:.4f})")
                severities.append("WARN")
            for idx_aa, aa_ch in enumerate(CANONICAL_AA_STR):
                diff = p_w7[idx_aa] - p_pr[idx_aa]
                if abs(diff) >= 0.030:
                    aa_outliers.append(f"{aa_ch}:{diff * 100:+.1f}%")

        if c_seqs:
            ents = [seq_shannon_entropy(s) for s in c_seqs]
            runs = [max_homopolymer_run(s) for s in c_seqs]
            if max(runs) > 9:
                issues.append(f"homopolymer run {max(runs)} > 9")
                severities.append("FAIL")
            if min(ents) < 2.50:
                issues.append(f"low complexity seq entropy {min(ents):.2f}b")
                severities.append("WARN")
        else:
            ents, runs = [], []

        if "FAIL" in severities:
            status = "FAIL"
            n_fail += 1
        elif "WARN" in severities:
            status = "WARN"
            n_warn += 1
        else:
            status = "PASS"

        w7_fid_str = f"{statistics.mean(c_fids):.2f}" if c_fids else "n/a"
        pr_fid_str = (
            f"({quantile(p_fids, 0.50):.2f}[{quantile(p_fids, 0.25):.2f}-{quantile(p_fids, 0.75):.2f}])"
            if p_fids
            else "(n/a)"
        )
        fid_col = f"{w7_fid_str} {pr_fid_str}"
        lrat_col = (
            f"{statistics.mean(c_lrats):.2f}[{min(c_lrats):.2f},{max(c_lrats):.2f}]"
            if c_lrats
            else "n/a"
        )
        jsd_col = f"{jsd_prior:.4f} [p95={jsd_null95:.4f}]" if not math.isnan(jsd_prior) else "n/a"

        lines.append(
            f"{canon_cell:<22} | {f'{raw_n}->{conf_n}':>9} | {f'{len(strata_seen)}/4':>6} | "
            f"{fid_col:<27} | {lrat_col:<13} | {jsd_col:<21} | {status}"
        )

        # Per-cell breakdown block
        p_ents = [seq_shannon_entropy(s) for s in p_seqs[:500]] if p_seqs else []
        hyd_w7 = (
            100.0 * sum(sum(ch in HYDROPHOBIC for ch in s) for s in c_seqs) / max(1, sum(len(s) for s in c_seqs))
            if c_seqs
            else 0.0
        )
        hyd_pr = (
            100.0 * sum(sum(ch in HYDROPHOBIC for ch in s) for s in p_seqs) / max(1, sum(len(s) for s in p_seqs))
            if p_seqs
            else 0.0
        )
        chg_w7 = (
            100.0 * sum(sum(ch in CHARGED for ch in s) for s in c_seqs) / max(1, sum(len(s) for s in c_seqs))
            if c_seqs
            else 0.0
        )
        chg_pr = (
            100.0 * sum(sum(ch in CHARGED for ch in s) for s in p_seqs) / max(1, sum(len(s) for s in p_seqs))
            if p_seqs
            else 0.0
        )

        blk = [
            f"  [{canon_cell}] ({cond_kind}, raw={raw_n}, confirmed={conf_n}, drift={drift_n}, prior_N={len(p_seqs)})",
            f"    - Pair identity  : W7 mean={statistics.mean(c_fids):.3f} min={min(c_fids):.3f} max={max(c_fids):.3f}"
            + (
                f" | Prior mean={statistics.mean(p_fids):.3f} p10={quantile(p_fids, 0.10):.3f} p90={quantile(p_fids, 0.90):.3f}"
                if p_fids
                else ""
            )
            if c_fids
            else "    - Pair identity  : n/a",
            f"    - Entropy / runs : W7 H={statistics.mean(ents):.2f}b (min {min(ents):.2f}b), max_run={max(runs)}"
            + (f" | Prior H={statistics.mean(p_ents):.2f}b" if p_ents else "")
            if ents
            else "    - Entropy / runs : n/a",
            f"    - Biophysics     : Hydrophobic {hyd_w7:.1f}% (prior {hyd_pr:.1f}%), Charged {chg_w7:.1f}% (prior {chg_pr:.1f}%), "
            f"Dipep cos-dist={dp_dist:.4f} (null95={dp_null95:.4f})"
            + (f", JSD(W7||PairedNat)={jsd_nat:.4f}" if not math.isnan(jsd_nat) else ""),
        ]
        if cond_kind == "homolog" and nctx_counts:
            blk.append(f"    - Prompt regimes : {dict(nctx_counts)}")
        if aa_outliers:
            blk.append(f"    - AA shifts >=3% : {', '.join(aa_outliers)}")
        if issues:
            blk.append(f"    - Notes/Flags    : {'; '.join(issues)}")
        detail_blocks.append("\n".join(blk))

    lines.append("-" * 112)
    lines.append(f"VERDICT: {9 - n_fail - n_warn}/9 PASS, {n_warn} WARN, {n_fail} FAIL")
    lines.append("")
    lines.append("PER-CELL STATISTICAL BREAKDOWN:")
    lines.extend(detail_blocks)
    report = "\n".join(lines) + "\n"
    return report, (1 if n_fail > 0 else 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Statistical sanity & Waves 2-6 parity audit for Wave 7 canary.")
    ap.add_argument("--canary-raw", type=Path, default=REPO_ROOT / "sequences_wave7_canary")
    ap.add_argument("--canary-filt", type=Path, default=REPO_ROOT / "sequences_wave7_canary_filtered")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--self-check-prior", action="store_true", help="Calibrate audit metrics on subsampled prior-wave FASTAs")
    ap.add_argument("--mock-n", type=int, default=16)
    args = ap.parse_args()

    report, rc = evaluate_cells(
        canary_raw_dir=args.canary_raw,
        canary_filt_dir=args.canary_filt,
        repo_root=args.repo_root,
        self_check_prior=args.self_check_prior,
        mock_n=args.mock_n,
    )
    print(report, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    sys.exit(rc)


if __name__ == "__main__":
    main()
