#!/usr/bin/env python3
"""Build unified Wave 2-7.1 training inputs, exclusions, and matched-family catalog for PerTokenDetector v3.

Non-destructive: NEVER modifies prior v2.7/v3 artifacts (`matched_family_pairs_v3.tsv`,
`natural_matched_family_v3.fasta`, `w55_train_leak_exclusions.tsv`, `w7_matched_pairs.tsv`,
`w71_matched_pairs.tsv`, or any synthetic FASTAs).

Outputs:
  1. `round2/w55_train_leak_exclusions_v3.tsv`
     All existing rows from `round2/w55_train_leak_exclusions.tsv` PLUS any flagged Track-3 W7.1
     sequences (`pool=wave71`) hitting `round2/w55_holdout_clean_lt25.fasta` at `>=25%-ID`
     (`-s 7.5 -e 1e-2 -c 0.50`, holdout-coverage mode matching `build_clean_w55_holdout_manifest.py`,
     checked bidirectionally to avoid `--max-seqs` truncation).
  2. `round2/w71_zymctrl_ql_keep_manifest.tsv`
     Deterministic, non-destructive length-balance keep manifest (`cell, syn_idx, syn_seq_sha256,
     syn_len, keep_ql_balanced`) for `w71_zymctrl_base.fasta` and `w71_zymctrl_fulldist.fasta`.
     Uses exact integer-length cumulative-distribution DP to maximize retained W7.1 sequences
     subject to combined `(prior W2-W6 eligible + kept W7.1)` achieving `KS <= --zymctrl-max-ks`
     and `L-AUC ~ 0.48-0.52` vs `natural_strata_12k.fasta`, while preferring eval-clean /
     non-colliding sequences within each length bin.
  3. `round2/matched_family_pairs_v3_w71.tsv`
     Unified 30-column matched-family manifest merging:
       a) `round2/matched_family_pairs_v3.tsv` (Waves 1-6)
       b) `sequences_wave7_filtered/w7_matched_pairs.tsv` (Wave 7; 118 Q(L)-dropped W7 ProtMamba
          rows set `is_train_excluded=1, clean_all_folds_pair=0`)
       c) `sequences_wave71_filtered/w71_matched_pairs.tsv` (Wave 7.1 Tracks 1+2, 1,962 pairs)
       d) Track-3 Wave 7.1 (`9,385` sequences across 10 FASTAs: 8 unconditional + 2 ZymCTRL),
          searched against the exact same deduplicated local natural library and eval-safety rules
          as `build_matched_family_negatives_v3.py`, with W5.5-excluded and ZymCTRL Q(L)-dropped
          rows marked `is_train_excluded=1, clean_all_folds_pair=0`.
     Also enforces `aux_v26_strict_exclusions.tsv` and strict `-s 7.5 -e 5e-2 --min-seq-id 0.25
     --max-seqs 5000` bidirectional hygiene across ALL W7 + W7.1 matched naturals so zero borderline
     `1e-2 < e <= 5e-2` hits survive into `clean_all_folds_pair=1`.
  4. `round2/natural_matched_family_v3_w71.fasta`
     Exact deduplicated clean natural counterparts referenced by `clean_all_folds_pair == 1` rows
     (`0` orphans, `0` missing `nat_seq_sha256`, `stratum=` preserved in every FASTA header,
     includes ONLY paired `W71NetNew` targets — never drifted/unpaired targets).
  5. `round2/README_v3_w71_inputs.md`
     Complete provenance, ZymCTRL before/after Q(L) table, Track-3 W5.5 leak & pairing breakdown,
     and independent post-write MMseqs2 (`-s 7.5 -e 5e-2 --min-seq-id 0.25 --max-seqs 5000`) audit.
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import build_matched_family_negatives_v27 as bmf27  # noqa: E402
import build_matched_family_negatives_v3 as bmf3  # noqa: E402
from common import is_valid_synthetic_seq, parse_fasta  # noqa: E402
from construct_normalizer import sanitize_aa_seq  # noqa: E402
from grand_pooled_benchmark import extract_stratum  # noqa: E402

NAT12K_FASTA = bmf27.NAT12K_FASTA
AUX26_FASTA = bmf27.AUX26_FASTA
AUX26_EXCL_TSV = bmf27.OUT_AUX26_EXCL_TSV
VIRAL_REF_FASTA = bmf27.VIRAL_REF_FASTA
W55_HOLDOUT_CLEAN_FASTA = ROUND2_DIR / "w55_holdout_clean_lt25.fasta"
W55_TRAIN_EXCL_PRIOR_TSV = bmf27.W55_TRAIN_EXCL_TSV

V3_PAIRS_TSV = bmf3.OUT_V3_PAIRS_TSV
V3_MATCHED_FASTA = bmf3.OUT_V3_MATCHED_FASTA
W7_PAIRS_TSV = REPO_ROOT / "sequences_wave7_filtered" / "w7_matched_pairs.tsv"
W7_PM_KEEP_TSV = ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv"
W71_PAIRS_TSV = REPO_ROOT / "sequences_wave71_filtered" / "w71_matched_pairs.tsv"
W71_PM_NAT_TARGETS_FASTA = ROUND2_DIR / "inputs_cache" / "wave71" / "w71_protmamba_nat_targets.fasta"

OUT_W55_EXCL_V3_TSV = ROUND2_DIR / "w55_train_leak_exclusions_v3.tsv"
OUT_W71_ZYMCTRL_KEEP_TSV = ROUND2_DIR / "w71_zymctrl_ql_keep_manifest.tsv"
OUT_PAIRS_V3_W71_TSV = ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"
OUT_NAT_V3_W71_FASTA = ROUND2_DIR / "natural_matched_family_v3_w71.fasta"
OUT_README_MD = ROUND2_DIR / "README_v3_w71_inputs.md"

PAIR_FIELDNAMES = list(bmf3.PAIR_FIELDNAMES)
VALID_STRATA = {"Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"}

# Exact 10 Track-3 Wave 7.1 FASTAs (9,385 sequences total)
TRACK3_W71_SPECS: List[Tuple[str, str, str, str]] = [
    ("wave71", "dplm2_650m_uncond", "uncond", "sequences_wave71_filtered/w71_dplm2_650m_uncond.fasta"),
    ("wave71", "dplm2_650m_uncond_soft", "uncond", "sequences_wave71_filtered/w71_dplm2_650m_uncond_soft.fasta"),
    ("wave71", "progen2_xlarge_base", "uncond", "sequences_wave71_filtered/w71_progen2_xlarge_base.fasta"),
    ("wave71", "rita_xl_base", "uncond", "sequences_wave71_filtered/w71_rita_xl_base.fasta"),
    ("wave71", "rita_m_base", "uncond", "sequences_wave71_filtered/w71_rita_m_base.fasta"),
    ("wave71", "progen3_762m_uncond", "uncond", "sequences_wave71_filtered/w71_progen3_762m_uncond.fasta"),
    ("wave71", "poet2_uncond", "uncond", "sequences_wave71_filtered/w71_poet2_uncond.fasta"),
    ("wave71", "dayhoff_170m_uncond", "uncond", "sequences_wave71_filtered/w71_dayhoff_170m_uncond.fasta"),
    ("wave71", "zymctrl_base", "enzyme", "sequences_wave71_filtered/w71_zymctrl_base.fasta"),
    ("wave71", "zymctrl_fulldist", "enzyme", "sequences_wave71_filtered/w71_zymctrl_fulldist.fasta"),
]

EC_RE = re.compile(r"\bEC=([^\s]+)")


def extract_ec_from_header(hdr: str) -> str:
    m = EC_RE.search(hdr)
    return m.group(1).strip() if m else ""


def extract_w55_holdout_cell(hdr: str) -> str:
    # Header format: >w55_clean|<cell>|gi=<idx>|loc=<loc>|sha=<sha12>
    tok = hdr.split()[0]
    parts = tok.split("|")
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    return tok


def run_w55_holdout_screen_bidirectional(
    mmseqs_bin: Path,
    track3_fasta: Path,
    w55_clean_fasta: Path,
    holdout_id_to_cell: Dict[str, str],
    min_seq_id: float = 0.25,
    evalue: float = 1e-2,
    cov: float = 0.50,
    max_seqs: int = 5000,
    threads: int = 16,
) -> Dict[str, Tuple[float, str]]:
    """Screen Track-3 sequences against `w55_holdout_clean_lt25.fasta` using the exact same
    MMseqs2 thresholds as `build_clean_w55_holdout_manifest.py` (`-s 7.5 -e 1e-2 --min-seq-id 0.25
    -c 0.50`, holdout coverage >= 0.50), run in both directions (`holdout -> track3` with
    `--cov-mode 2` and `track3 -> holdout` with `--cov-mode 1`) so `--max-seqs` never truncates hits.

    Returns: `track3_qid -> (max_fident, hit_holdout_cell)`.
    """
    best: Dict[str, Tuple[float, str]] = {}
    with tempfile.TemporaryDirectory(prefix="w71_w55scr_") as td_s:
        td = Path(td_s)
        for tag, q_fa, t_fa, cov_mode, q_is_holdout in (
            ("h2t", w55_clean_fasta, track3_fasta, 2, True),
            ("t2h", track3_fasta, w55_clean_fasta, 1, False),
        ):
            out_tsv = td / f"hits_{tag}.tsv"
            tmp_d = td / f"tmp_{tag}"
            tmp_d.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(mmseqs_bin),
                "easy-search",
                str(q_fa),
                str(t_fa),
                str(out_tsv),
                str(tmp_d),
                "-s",
                "7.5",
                "-e",
                f"{evalue:g}",
                "--min-seq-id",
                f"{min_seq_id:.4f}",
                "-c",
                f"{cov:.4f}",
                "--cov-mode",
                str(cov_mode),
                "--max-seqs",
                str(int(max_seqs)),
                "--format-output",
                "query,target,fident",
                "--threads",
                str(max(1, int(threads))),
                "-v",
                "0",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"mmseqs w55 screen ({tag}) failed (rc={res.returncode}): {res.stderr.decode(errors='ignore')[:500]}"
                )
            if out_tsv.is_file():
                with out_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) < 3:
                            continue
                        fid = float(parts[2])
                        if fid < min_seq_id:
                            continue
                        h_id, t_id = (parts[0], parts[1]) if q_is_holdout else (parts[1], parts[0])
                        h_cell = holdout_id_to_cell.get(h_id, h_id)
                        prev = best.get(t_id)
                        if prev is None or fid > prev[0] or (fid == prev[0] and h_cell < prev[1]):
                            best[t_id] = (fid, h_cell)
    return best


def build_zymctrl_ql_keep_manifest(
    v3_rows: Sequence[Dict[str, str]],
    track3_rows: Sequence[Dict[str, object]],
    nat12k_lens: np.ndarray,
    max_ks_base: float,
    max_ks_fulldist: float,
    auc_bias: float = 0.025,
) -> Tuple[List[Dict[str, object]], Set[str], Dict[str, Dict[str, object]]]:
    """Deterministically build the non-destructive ZymCTRL W7.1 Q(L) length-balance manifest.

    Uses exact integer-length cumulative-distribution DP over L in [50..500] to maximize the number
    of retained W7.1 sequences subject to `KS(prior_elig + kept_w71, nat12k) <= max_ks` and
    `L-AUC ~ 0.48-0.52`. Within each integer length L, deterministically prefers eval-clean,
    non-colliding, paired sequences over W5.5-excluded or nat12k-colliding sequences.

    If `max_ks` is strictly infeasible for a cell, automatically relaxes to the minimum mathematically
    feasible KS (in 0.001 increments) and records that clearly in stats.
    """
    Ls = np.arange(50, 501)
    nat_cdf = np.array([float(np.mean(nat12k_lens <= L)) for L in Ls], dtype=np.float64)

    manifest_rows: List[Dict[str, object]] = []
    dropped_shas: Set[str] = set()
    summary_stats: Dict[str, Dict[str, object]] = {}

    for cell, req_eps in (("zymctrl_base", max_ks_base), ("zymctrl_fulldist", max_ks_fulldist)):
        prior_elig_lens = np.array(
            [
                int(r["syn_len"])
                for r in v3_rows
                if r["cell"] == cell and r["is_w55_holdout"] == "0" and r["is_train_excluded"] == "0"
            ],
            dtype=np.int32,
        )
        w71_cell_rows = [r for r in track3_rows if str(r["cell"]) == cell]
        w71_cell_rows.sort(key=lambda r: int(r["idx_in_file"]))

        # Only consider non-W5.5-excluded W7.1 sequences as eligible for keep=1; W5.5-excluded are always keep=0
        elig_by_len: Dict[int, List[Dict[str, object]]] = defaultdict(list)
        n_w55_excl_cell = 0
        for r in w71_cell_rows:
            if int(r["is_w55_excl"]) == 1:
                n_w55_excl_cell += 1
                continue
            elig_by_len[int(r["syn_len"])].append(r)

        # Deterministic preference within each length L:
        #   1) non-nat12k-colliding first (`hits_syn_nat12k == 0`)
        #   2) clean matched-family pair first (`nat_eval_clean_pair == 1`)
        #   3) clean de-novo (`has_nat == 0`) before nat-colliding
        #   4) deterministic tie-break by (syn_sha256, idx_in_file)
        for L_val, rlist in elig_by_len.items():
            rlist.sort(
                key=lambda r: (
                    int(r["hits_syn_nat12k"]),
                    0 if int(r["pre_ql_clean_pair"]) == 1 else (1 if not str(r["picked_ref_id"]) else 2),
                    str(r["syn_sha256"]),
                    int(r["idx_in_file"]),
                )
            )

        p_cum = np.array([int(np.sum(prior_elig_lens <= L)) for L in Ls], dtype=np.int32)
        w_cnt = np.array([len(elig_by_len.get(int(L), [])) for L in Ls], dtype=np.int32)
        total_elig_w71 = int(w_cnt.sum())

        def _solve_for_eps(eps: float, keep_all_short_lt: int = 225) -> Optional[Tuple[List[int], float, float, float, int]]:
            min_short_k = int(sum(w_cnt[i] for i in range(len(Ls)) if Ls[i] < keep_all_short_lt))
            for k in range(total_elig_w71, min_short_k - 1, -1):
                N = len(prior_elig_lens) + k
                lo = np.ceil(N * (nat_cdf - eps) - 1e-9).astype(int) - p_cum
                hi = np.floor(N * (nat_cdf + eps) + 1e-9).astype(int) - p_cum
                cur_lo, cur_hi = 0, 0
                bounds: List[Tuple[int, int]] = []
                ok = True
                for i in range(len(Ls)):
                    if Ls[i] < keep_all_short_lt:
                        # Force keeping 100% of clean W7.1 seqs in shorter bins (<225 aa)
                        step_lo = cur_lo + int(w_cnt[i])
                        step_hi = cur_hi + int(w_cnt[i])
                    else:
                        step_lo = cur_lo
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
                # Try a small grid of auc_bias values to center L-AUC as close to 0.50 as possible
                best_rec = None
                for bias in (0.0, 0.015, 0.025, 0.035, 0.045, 0.060, -0.015):
                    c = [0] * len(Ls)
                    c[-1] = k
                    for i in range(len(Ls) - 2, -1, -1):
                        if Ls[i + 1] < keep_all_short_lt:
                            b_lo = max(bounds[i][0], c[i + 1] - int(w_cnt[i + 1]))
                            b_hi = min(bounds[i][1], c[i + 1] - int(w_cnt[i + 1]))
                        else:
                            b_lo = max(bounds[i][0], c[i + 1] - int(w_cnt[i + 1]))
                            b_hi = min(bounds[i][1], c[i + 1])
                        target = int(round(N * min(1.0, max(0.0, nat_cdf[i] + bias)) - p_cum[i]))
                        c[i] = max(b_lo, min(b_hi, target))
                    take = [c[0]] + [c[i] - c[i - 1] for i in range(1, len(Ls))]
                    kept_lens = np.repeat(Ls, take)
                    comb = np.concatenate([prior_elig_lens, kept_lens])
                    ks_val = float(ks_2samp(comb, nat12k_lens).statistic)
                    auc_val = float(
                        roc_auc_score(
                            np.r_[np.zeros(len(nat12k_lens)), np.ones(len(comb))],
                            np.r_[nat12k_lens, comb],
                        )
                    )
                    med_val = float(np.median(comb))
                    if ks_val <= eps + 1e-9:
                        score = abs(auc_val - 0.50)
                        if best_rec is None or score < best_rec[0]:
                            best_rec = (score, take, ks_val, auc_val, med_val, k)
                if best_rec is not None:
                    _, take, ks_val, auc_val, med_val, k_used = best_rec
                    return take, ks_val, auc_val, med_val, k_used
            return None

        used_eps = float(req_eps)
        sol = _solve_for_eps(used_eps, keep_all_short_lt=225)
        while sol is None and used_eps < 0.25:
            used_eps = round(used_eps + 0.002, 4)
            sol = _solve_for_eps(used_eps, keep_all_short_lt=225)
        if sol is None:
            raise RuntimeError(f"Failed to find feasible ZymCTRL Q(L) solution for {cell}")

        take_per_L, ks_after, auc_after, med_after, k_kept = sol
        kept_shas_cell: Set[str] = set()
        for i, L_val in enumerate(Ls):
            cnt_take = int(take_per_L[i])
            if cnt_take > 0:
                for r in elig_by_len[int(L_val)][:cnt_take]:
                    kept_shas_cell.add(str(r["syn_sha256"]))

        # Compute before metrics (prior_elig + all raw W7.1)
        w71_all_lens = np.array([int(r["syn_len"]) for r in w71_cell_rows], dtype=np.int32)
        comb_before = np.concatenate([prior_elig_lens, w71_all_lens])
        ks_before = float(ks_2samp(comb_before, nat12k_lens).statistic)
        auc_before = float(
            roc_auc_score(
                np.r_[np.zeros(len(nat12k_lens)), np.ones(len(comb_before))],
                np.r_[nat12k_lens, comb_before],
            )
        )
        med_before = float(np.median(comb_before))

        kept_w71_lens: List[int] = []
        n_short_tot = 0
        n_short_kept = 0
        for r in w71_cell_rows:
            sha = str(r["syn_sha256"])
            s_len = int(r["syn_len"])
            keep = 1 if sha in kept_shas_cell else 0
            if s_len < 225:
                n_short_tot += 1
                if keep:
                    n_short_kept += 1
            if keep:
                kept_w71_lens.append(s_len)
            else:
                dropped_shas.add(sha)
            manifest_rows.append(
                {
                    "cell": cell,
                    "syn_idx": int(r["idx_in_file"]),
                    "syn_seq_sha256": sha,
                    "syn_len": s_len,
                    "keep_ql_balanced": keep,
                }
            )

        summary_stats[cell] = {
            "prior_elig_n": int(len(prior_elig_lens)),
            "prior_elig_med": float(np.median(prior_elig_lens)),
            "w71_raw_n": int(len(w71_cell_rows)),
            "w71_raw_med": float(np.median(w71_all_lens)),
            "w71_w55_excl": int(n_w55_excl_cell),
            "comb_before_n": int(len(comb_before)),
            "comb_before_med": med_before,
            "comb_before_ks": ks_before,
            "comb_before_lauc": auc_before,
            "w71_kept_n": int(len(kept_w71_lens)),
            "w71_dropped_n": int(len(w71_cell_rows) - len(kept_w71_lens)),
            "w71_kept_med": float(np.median(kept_w71_lens)) if kept_w71_lens else 0.0,
            "w71_short_lt225_kept": int(n_short_kept),
            "w71_short_lt225_tot": int(n_short_tot),
            "comb_after_n": int(len(prior_elig_lens) + len(kept_w71_lens)),
            "comb_after_med": med_after,
            "comb_after_ks": ks_after,
            "comb_after_lauc": auc_after,
            "req_max_ks": float(req_eps),
            "used_max_ks": float(used_eps),
        }
        print(
            f"[zymctrl-ql] {cell:16s}: prior={len(prior_elig_lens)} + w71={len(w71_cell_rows)} "
            f"(before: N={len(comb_before)}, med={med_before:.1f}, KS={ks_before:.4f}, L-AUC={auc_before:.4f}) -> "
            f"kept={len(kept_w71_lens)}/{len(w71_cell_rows)} (w55_excl={n_w55_excl_cell}, <225={n_short_kept}/{n_short_tot}) | "
            f"after: N={len(prior_elig_lens) + len(kept_w71_lens)}, med={med_after:.1f}, KS={ks_after:.4f}, L-AUC={auc_after:.4f} "
            f"(eps_req={req_eps:.3f}, eps_used={used_eps:.3f})",
            flush=True,
        )

    return manifest_rows, dropped_shas, summary_stats


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build unified Wave 2-7.1 v3 training manifests, exclusions, and matched-family natural catalog."
    )
    ap.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 16))
    ap.add_argument("--sensitivity", type=float, default=6.0)
    ap.add_argument("--min-seq-id", type=float, default=0.25)
    ap.add_argument("--min-cov", type=float, default=0.50)
    ap.add_argument("--split-memory-limit", type=str, default="3G")
    ap.add_argument(
        "--zymctrl-max-ks-base",
        type=float,
        default=0.100,
        help="Target maximum KS vs nat12k for combined zymctrl_base while keeping 100% of <225 aa.",
    )
    ap.add_argument(
        "--zymctrl-max-ks-fulldist",
        type=float,
        default=0.100,
        help="Target maximum KS vs nat12k for combined zymctrl_fulldist while keeping 100% of <225 aa.",
    )
    args = ap.parse_args()

    t0 = time.time()
    mmseqs_bin = bmf27.find_mmseqs_binary()
    print(
        f"[v3-w71-prep] Using mmseqs={mmseqs_bin} | threads={args.threads} "
        f"| zymctrl_max_ks=(base={args.zymctrl_max_ks_base:.3f}, fulldist={args.zymctrl_max_ks_fulldist:.3f})",
        flush=True,
    )

    # Verify required inputs exist
    for req_p in (
        NAT12K_FASTA,
        AUX26_FASTA,
        AUX26_EXCL_TSV,
        VIRAL_REF_FASTA,
        W55_HOLDOUT_CLEAN_FASTA,
        W55_TRAIN_EXCL_PRIOR_TSV,
        V3_PAIRS_TSV,
        V3_MATCHED_FASTA,
        W7_PAIRS_TSV,
        W7_PM_KEEP_TSV,
        W71_PAIRS_TSV,
        W71_PM_NAT_TARGETS_FASTA,
    ):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required input: {req_p}")

    # 1. Load reference sets: nat12k lengths, aux26 strict exclusions, W5.5 holdout clean records, prior exclusions
    nat12k_lens = np.array(
        [len(s) for _, s in parse_fasta(NAT12K_FASTA) if is_valid_synthetic_seq(s)],
        dtype=np.int32,
    )

    aux26_excl_ids: Set[str] = set()
    with AUX26_EXCL_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            aid = row.get("aux26_id", "").strip()
            if aid:
                aux26_excl_ids.add(aid)

    aux26_by_sha: Dict[str, Tuple[str, str, str, str]] = {}
    aux26_excl_shas: Set[str] = set()
    for hdr, seq in bmf27.read_fasta(AUX26_FASTA):
        rec_id = hdr.split()[0]
        sha = bmf27.seq_sha256(seq)
        if rec_id in aux26_excl_ids:
            aux26_excl_shas.add(sha)
            continue
        st = extract_stratum(hdr)
        if st not in VALID_STRATA:
            st = "Pre2021_InDist"
        aux26_by_sha.setdefault(sha, (seq, rec_id, "aux_v26", st))

    w71_pm_nat_by_sha: Dict[str, Tuple[str, str, str, str]] = {}
    for hdr, seq in bmf27.read_fasta(W71_PM_NAT_TARGETS_FASTA):
        rec_id = hdr.split()[0]
        sha = bmf27.seq_sha256(seq)
        st = extract_stratum(hdr)
        if st not in VALID_STRATA:
            st = "Pre2021_InDist"
        m_src = re.search(r"\bnat_source=(\S+)", hdr)
        nsrc = m_src.group(1) if m_src else "w71_netnew"
        w71_pm_nat_by_sha.setdefault(sha, (seq, rec_id, nsrc, st))

    v3_nat_by_sha: Dict[str, Tuple[str, str, str, str]] = {}
    for hdr, seq in bmf27.read_fasta(V3_MATCHED_FASTA):
        nsha = bmf27.seq_sha256(seq)
        st = extract_stratum(hdr)
        if st not in VALID_STRATA:
            st = "Pre2021_InDist"
        m_acc = re.search(r"\bacc=(\S+)", hdr)
        m_src = re.search(r"\bsrc=(\S+)", hdr)
        nid = m_acc.group(1) if m_acc else hdr.split()[0]
        nsrc = m_src.group(1) if m_src else "v3_matched"
        v3_nat_by_sha[nsha] = (seq, nid, nsrc, st)

    w55_clean_recs = bmf27.read_fasta(W55_HOLDOUT_CLEAN_FASTA)
    holdout_id_to_cell = {hdr.split()[0]: extract_w55_holdout_cell(hdr) for hdr, _ in w55_clean_recs}
    print(
        f"[v3-w71-prep] Loaded references: nat12k={len(nat12k_lens):,}, aux26_clean={len(aux26_by_sha):,} "
        f"(strict_excl={len(aux26_excl_ids)}), v3_nats={len(v3_nat_by_sha):,}, "
        f"w71_pm_targets={len(w71_pm_nat_by_sha):,}, w55_clean_lt25={len(w55_clean_recs):,}",
        flush=True,
    )

    # 2. Load all 9,385 Track-3 W7.1 synthetic sequences
    track3_rows: List[Dict[str, object]] = []
    uniq_t3_seq_by_sha: Dict[str, str] = {}
    for wave, cell, cond, rel_path in TRACK3_W71_SPECS:
        fp = REPO_ROOT / rel_path
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Track-3 W7.1 FASTA: {fp}")
        for idx_in_file, (hdr, seq) in enumerate(bmf27.read_fasta(fp)):
            sha = bmf27.seq_sha256(seq)
            uniq_t3_seq_by_sha.setdefault(sha, seq)
            track3_rows.append(
                {
                    "row_idx": len(track3_rows),
                    "wave": wave,
                    "cell": cell,
                    "conditioning": cond,
                    "rel_path": rel_path,
                    "idx_in_file": idx_in_file,
                    "syn_header": hdr,
                    "syn_seq": seq,
                    "syn_sha256": sha,
                    "syn_len": len(seq),
                    "ec": extract_ec_from_header(hdr) if cond == "enzyme" else "",
                }
            )
    print(
        f"[v3-w71-prep] Loaded {len(track3_rows):,} Track-3 W7.1 synthetics "
        f"({len(uniq_t3_seq_by_sha):,} unique seqs) across {len(TRACK3_W71_SPECS)} FASTAs",
        flush=True,
    )

    # 3. Build deduplicated natural search DB (exact same library as build_matched_family_negatives_v3.py)
    nat_db_recs, nat_db_meta = bmf3.load_dedup_natural_search_db()
    nat_db_seq_by_id = {rid: seq for rid, seq in nat_db_recs}

    uniq_t3_shas = sorted(uniq_t3_seq_by_sha.keys())
    sha_to_t3id = {sha: f"t3_{i:05d}" for i, sha in enumerate(uniq_t3_shas)}

    # 4. Run MMseqs2 screens:
    #    (a) Track-3 W7.1 vs w55_holdout_clean_lt25.fasta (-s 7.5 -e 1e-2 --min-seq-id 0.25 -c 0.50, bidirectional)
    #    (b) Track-3 W7.1 vs deduplicated local natural DB (-s 6.0 -e 1e-2 --min-seq-id 0.25 -c 0.50 --cov-mode 0)
    #    (c) Candidate naturals vs combined nat12k + viral + w55_holdout_clean_lt25 (-s 7.5 -e 5e-2 --max-seqs 5000)
    #    (d) Track-3 W7.1 synthetics vs nat12k (-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 5000, bidirectional)
    #    (e) Selected Track-3 naturals vs aux_v26 (>=25%-ID) + fixed-point polish at -e 5e-2
    with tempfile.TemporaryDirectory(prefix="v3_w71_prep_") as td_s:
        td = Path(td_s)
        t3_q_fa = td / "track3_unique.fasta"
        nat_db_fa = td / "nat_db.fasta"
        bmf27.write_fasta(t3_q_fa, [(sha_to_t3id[s], uniq_t3_seq_by_sha[s]) for s in uniq_t3_shas])
        bmf27.write_fasta(nat_db_fa, nat_db_recs)

        # (a) W5.5 holdout screen for Track-3 W7.1
        t_w55 = time.time()
        print(
            f"[w55-screen] Screening {len(uniq_t3_shas):,} Track-3 W7.1 seqs vs "
            f"{W55_HOLDOUT_CLEAN_FASTA.name} (-s 7.5 -e 1e-2 --min-seq-id 0.25 -c 0.50, bidirectional)...",
            flush=True,
        )
        t3_w55_hits = run_w55_holdout_screen_bidirectional(
            mmseqs_bin=mmseqs_bin,
            track3_fasta=t3_q_fa,
            w55_clean_fasta=W55_HOLDOUT_CLEAN_FASTA,
            holdout_id_to_cell=holdout_id_to_cell,
            min_seq_id=0.25,
            evalue=1e-2,
            cov=0.50,
            max_seqs=5000,
            threads=args.threads,
        )
        print(
            f"[w55-screen] Finished in {time.time() - t_w55:.1f}s: "
            f"{len(t3_w55_hits):,} / {len(uniq_t3_shas):,} Track-3 W7.1 seqs flagged (>=25%-ID, holdout cov>=0.50)",
            flush=True,
        )

        # Write w55_train_leak_exclusions_v3.tsv (prior rows + flagged wave71 Track-3 rows)
        prior_excl_rows: List[Dict[str, str]] = []
        prior_excl_shas: Set[str] = set()
        with W55_TRAIN_EXCL_PRIOR_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                prior_excl_rows.append(dict(row))
                prior_excl_shas.add(row["seq_sha256"].strip())

        w71_excl_rows: List[Dict[str, str]] = []
        w71_excl_shas: Set[str] = set()
        w71_excl_by_cell: Counter[str] = Counter()
        for r in track3_rows:
            sha = str(r["syn_sha256"])
            qid = sha_to_t3id[sha]
            hit = t3_w55_hits.get(qid)
            if hit is not None:
                r["is_w55_excl"] = 1
                if sha not in prior_excl_shas and sha not in w71_excl_shas:
                    w71_excl_shas.add(sha)
                    w71_excl_by_cell[str(r["cell"])] += 1
                    w71_excl_rows.append(
                        {
                            "pool": "wave71",
                            "cell": str(r["cell"]),
                            "seq_sha256": sha,
                            "max_id_to_w55_holdout": f"{hit[0]:.4f}",
                            "hit_holdout_cell": hit[1],
                        }
                    )
            else:
                r["is_w55_excl"] = 0

        w71_excl_rows.sort(
            key=lambda x: (x["pool"], x["cell"], -float(x["max_id_to_w55_holdout"]), x["seq_sha256"])
        )
        excl_cols = ["pool", "cell", "seq_sha256", "max_id_to_w55_holdout", "hit_holdout_cell"]
        tmp_excl = OUT_W55_EXCL_V3_TSV.with_suffix(".tsv.tmp")
        with tmp_excl.open("w", encoding="utf-8", newline="\n") as fh:
            wr = csv.DictWriter(fh, fieldnames=excl_cols, delimiter="\t", lineterminator="\n")
            wr.writeheader()
            for row in prior_excl_rows:
                wr.writerow(row)
            for row in w71_excl_rows:
                wr.writerow(row)
        tmp_excl.replace(OUT_W55_EXCL_V3_TSV)
        print(
            f"[write] {OUT_W55_EXCL_V3_TSV.name}: {len(prior_excl_rows):,} prior + {len(w71_excl_rows):,} wave71 "
            f"= {len(prior_excl_rows) + len(w71_excl_rows):,} rows | wave71 by cell={dict(sorted(w71_excl_by_cell.items()))}",
            flush=True,
        )

        # (b) Track-3 natural discovery search
        t_s = time.time()
        print(
            f"[track3-matched] Searching {len(uniq_t3_shas):,} unique Track-3 W7.1 seqs against "
            f"{len(nat_db_recs):,} clean local naturals...",
            flush=True,
        )
        raw_hits = bmf3.run_mmseqs_cov_top_hits(
            mmseqs_bin=mmseqs_bin,
            query_fasta=t3_q_fa,
            target_fasta=nat_db_fa,
            min_seq_id=float(args.min_seq_id),
            min_cov=float(args.min_cov),
            sensitivity=float(args.sensitivity),
            evalue=1e-2,
            max_seqs=25,
            threads=args.threads,
            split_memory_limit=args.split_memory_limit,
        )
        print(
            f"[track3-matched] Discovery finished in {time.time() - t_s:.1f}s: "
            f"{len(raw_hits):,} / {len(uniq_t3_shas):,} ({100.0 * len(raw_hits) / max(1, len(uniq_t3_shas)):.1f}%) "
            f"have >=1 natural hit (>=25%-ID, cov>=0.50)",
            flush=True,
        )

        # Combined tagged eval reference (nat12k + viral + w55_holdout_clean_lt25)
        combined_eval_fa = td / "combined_eval_ref.fasta"
        comb_recs: List[Tuple[str, str]] = []
        for h, s in bmf27.read_fasta(NAT12K_FASTA):
            comb_recs.append((f"n12|{h.split()[0]}", s))
        for h, s in bmf27.read_fasta(VIRAL_REF_FASTA):
            comb_recs.append((f"vir|{h.split()[0]}", s))
        for h, s in w55_clean_recs:
            comb_recs.append((f"w55|{h.split()[0]}", s))
        bmf27.write_fasta(combined_eval_fa, comb_recs)

        # (c) Pre-screen ALL candidate natural target IDs at -s 7.5 -e 5e-2 --max-seqs 5000
        cand_ref_ids = sorted({t_id for hlist in raw_hits.values() for (t_id, _fid, _qc, _tc) in hlist})
        cand_hits_n12: Dict[str, Tuple[float, str]] = {}
        cand_hits_vir: Dict[str, Tuple[float, str]] = {}
        cand_hits_w55: Dict[str, Tuple[float, str]] = {}
        cand_hits_aux26: Dict[str, Tuple[float, str]] = {}
        if cand_ref_ids:
            t_ps = time.time()
            print(
                f"[track3-matched] Pre-screening {len(cand_ref_ids):,} unique natural candidates against "
                f"nat12k+viral+w55_clean_lt25 (-s 7.5 -e 5e-2 --max-seqs 5000, bidirectional)...",
                flush=True,
            )
            cand_fa = td / "t3_nat_cands.fasta"
            bmf27.write_fasta(cand_fa, [(rid, nat_db_seq_by_id[rid]) for rid in cand_ref_ids])
            tagged_hits = bmf3.run_mmseqs_bidirectional_tagged_screen(
                mmseqs_bin, cand_fa, combined_eval_fa, min_seq_id=0.25, evalue=5e-2, max_seqs=5000, threads=args.threads
            )
            cand_hits_n12 = tagged_hits.get("n12", {})
            cand_hits_vir = tagged_hits.get("vir", {})
            cand_hits_w55 = tagged_hits.get("w55", {})
            bad_cand_ids = set(cand_hits_n12) | set(cand_hits_vir) | set(cand_hits_w55)
            print(
                f"[track3-matched] Pre-screen complete in {time.time() - t_ps:.1f}s: "
                f"{len(cand_ref_ids) - len(bad_cand_ids):,} / {len(cand_ref_ids):,} eval-clean "
                f"(nat12k={len(cand_hits_n12):,}, viral={len(cand_hits_vir):,}, w55h={len(cand_hits_w55):,})",
                flush=True,
            )
        else:
            bad_cand_ids = set()

        # (d) Screen Track-3 synthetics themselves vs natural_strata_12k.fasta (-s 7.5 -e 1e-2 >=25%-ID)
        t_sn = time.time()
        print(
            "[track3-matched] Screening all Track-3 W7.1 synthetics vs natural_strata_12k.fasta (-s 7.5 -e 1e-2, >=25%-ID)...",
            flush=True,
        )
        hits_t3_syn_nat12k = bmf27.run_mmseqs_bidirectional_max(
            mmseqs_bin, t3_q_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads
        )
        print(
            f"[track3-matched] Track-3 synthetics hitting nat12k >=25%-ID: "
            f"{len(hits_t3_syn_nat12k):,} / {len(uniq_t3_shas):,} ({time.time() - t_sn:.1f}s)",
            flush=True,
        )

        # Deterministic 1:1 counterpart selection per Track-3 synthetic (preferring eval-clean sweet-spot 0.25..0.90)
        used_nat_cnt: Counter[str] = Counter()
        for r in track3_rows:
            qid = sha_to_t3id[str(r["syn_sha256"])]
            hlist = raw_hits.get(qid, [])
            syn_len = int(r["syn_len"])
            best_choice = None
            for pass_clean_only in (True, False):
                cands_scored = []
                for t_id, fid, _qcov, _tcov in hlist:
                    is_clean = t_id not in bad_cand_ids
                    if pass_clean_only and not is_clean:
                        continue
                    nseq = nat_db_seq_by_id[t_id]
                    in_sweet = 1 if (0.25 <= fid < 0.90) else 0
                    reuse = used_nat_cnt[t_id]
                    len_diff = abs(len(nseq) - syn_len)
                    key = (-in_sweet, min(reuse, 5), -round(fid, 2), len_diff, t_id)
                    cands_scored.append((key, t_id, fid))
                if cands_scored:
                    cands_scored.sort(key=lambda x: x[0])
                    best_choice = cands_scored[0]
                    break
            sh12 = hits_t3_syn_nat12k.get(qid)
            r["hits_syn_nat12k"] = 1 if sh12 else 0
            r["max_id_syn_nat12k"] = sh12[0] if sh12 else 0.0
            if best_choice is not None:
                _, t_id, fid = best_choice
                used_nat_cnt[t_id] += 1
                acc, src_tag, st, nsha = nat_db_meta[t_id]
                r["picked_ref_id"] = t_id
                if str(r["conditioning"]) == "enzyme":
                    ec_str = str(r["ec"])
                    r["nat_id"] = f"EC_{ec_str}_{acc}" if ec_str else f"EC_{acc}"
                    r["nat_source"] = "zymctrl_sprot_mmseqs" if src_tag == "uncond_sprot_mmseqs" else src_tag.replace("uncond_", "zymctrl_", 1)
                else:
                    r["nat_id"] = f"UNC_{acc}"
                    r["nat_source"] = src_tag
                r["nat_acc"] = acc
                r["nat_stratum"] = st
                r["nat_seq"] = nat_db_seq_by_id[t_id]
                r["nat_sha256"] = nsha
                r["syn_nat_fident"] = fid
                nat_ok = (t_id not in bad_cand_ids) and (nsha not in aux26_excl_shas)
                r["pre_ql_clean_pair"] = 1 if (nat_ok and int(r["is_w55_excl"]) == 0 and int(r["hits_syn_nat12k"]) == 0) else 0
            else:
                r["picked_ref_id"] = ""
                r["nat_id"] = ""
                r["nat_source"] = ""
                r["nat_acc"] = ""
                r["nat_stratum"] = ""
                r["nat_seq"] = ""
                r["nat_sha256"] = ""
                r["syn_nat_fident"] = 0.0
                r["pre_ql_clean_pair"] = 0

        # Check overlap vs aux_v26 on selected Track-3 matched naturals
        picked_rids_uniq = sorted({str(r["picked_ref_id"]) for r in track3_rows if str(r["picked_ref_id"])})
        if picked_rids_uniq:
            print(
                f"[track3-matched] Checking {len(picked_rids_uniq):,} selected Track-3 naturals vs aux_v26 (>=25%-ID)...",
                flush=True,
            )
            picked_fa = td / "t3_picked_nats.fasta"
            bmf27.write_fasta(picked_fa, [(rid, nat_db_seq_by_id[rid]) for rid in picked_rids_uniq])
            cand_hits_aux26 = bmf27.run_mmseqs_bidirectional_max(
                mmseqs_bin, picked_fa, AUX26_FASTA, min_seq_id=0.25, evalue=1e-2, threads=args.threads
            )

        # Fixed-point polish on surviving Track-3 naturals at -s 7.5 -e 5e-2
        for polish_i in range(1, 5):
            ok_rids = sorted(
                {
                    str(r["picked_ref_id"])
                    for r in track3_rows
                    if int(r["is_w55_excl"]) == 0
                    and int(r["hits_syn_nat12k"]) == 0
                    and str(r["picked_ref_id"])
                    and str(r["picked_ref_id"]) not in cand_hits_n12
                    and str(r["picked_ref_id"]) not in cand_hits_vir
                    and str(r["picked_ref_id"]) not in cand_hits_w55
                }
            )
            if not ok_rids:
                break
            surv_fa = td / f"t3_surv_polish_{polish_i}.fasta"
            bmf27.write_fasta(surv_fa, [(rid, nat_db_seq_by_id[rid]) for rid in ok_rids])
            p_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            p_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, surv_fa, W55_HOLDOUT_CLEAN_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            n_new = len(p_n12) + len(p_vir) + len(p_w55)
            print(
                f"[track3-matched] Fixed-point polish pass {polish_i} (N={len(ok_rids):,}): "
                f"+{len(p_n12)} nat12k, +{len(p_vir)} viral, +{len(p_w55)} w55h",
                flush=True,
            )
            cand_hits_n12.update(p_n12)
            cand_hits_vir.update(p_vir)
            cand_hits_w55.update(p_w55)
            if n_new == 0:
                break

        # Refresh pre_ql_clean_pair after polish
        for r in track3_rows:
            rid = str(r["picked_ref_id"])
            nsha = str(r["nat_sha256"])
            nat_ok = bool(
                rid
                and (rid not in cand_hits_n12)
                and (rid not in cand_hits_vir)
                and (rid not in cand_hits_w55)
                and (nsha not in aux26_excl_shas)
            )
            r["pre_ql_clean_pair"] = 1 if (nat_ok and int(r["is_w55_excl"]) == 0 and int(r["hits_syn_nat12k"]) == 0) else 0

        # 5. Load prior manifests (v3, W7 + W7 PM manifest, W7.1 T1+T2) & audit W7+W7.1(T1+T2) naturals at -e 5e-2
        v3_rows: List[Dict[str, str]] = [dict(r) for r in csv.DictReader(V3_PAIRS_TSV.open("r", encoding="utf-8"), delimiter="\t")]
        w7_rows: List[Dict[str, str]] = [dict(r) for r in csv.DictReader(W7_PAIRS_TSV.open("r", encoding="utf-8"), delimiter="\t")]
        w71_t12_rows: List[Dict[str, str]] = [dict(r) for r in csv.DictReader(W71_PAIRS_TSV.open("r", encoding="utf-8"), delimiter="\t")]

        w7_pm_drop_shas: Set[str] = set()
        with W7_PM_KEEP_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if int(row.get("keep_ql_balanced", "1")) == 0:
                    w7_pm_drop_shas.add(row["syn_seq_sha256"].strip())

        n_w7_pm_marked = 0
        for r in w7_rows:
            if r["cell"] == "protmamba_qlfix" and r["syn_seq_sha256"].strip() in w7_pm_drop_shas:
                r["is_train_excluded"] = "1"
                r["clean_all_folds_pair"] = "0"
                n_w7_pm_marked += 1
        assert n_w7_pm_marked == len(w7_pm_drop_shas), (
            f"Expected {len(w7_pm_drop_shas)} W7 ProtMamba drops, marked {n_w7_pm_marked}"
        )
        print(f"[merge] Marked {n_w7_pm_marked} W7 ProtMamba Q(L)-dropped rows is_train_excluded=1, clean_all_folds_pair=0", flush=True)

        # Audit ALL unique clean naturals from W7 + W7.1(T1+T2) at -s 7.5 -e 5e-2 --max-seqs 5000 bidirectional
        w7_w71_nat_seqs: Dict[str, str] = {}
        for r in w7_rows + w71_t12_rows:
            if r["clean_all_folds_pair"] != "1":
                continue
            nsha = r["nat_seq_sha256"].strip()
            if not nsha or nsha in w7_w71_nat_seqs:
                continue
            if nsha in v3_nat_by_sha:
                w7_w71_nat_seqs[nsha] = v3_nat_by_sha[nsha][0]
            elif nsha in aux26_by_sha:
                w7_w71_nat_seqs[nsha] = aux26_by_sha[nsha][0]
            elif nsha in w71_pm_nat_by_sha:
                w7_w71_nat_seqs[nsha] = w71_pm_nat_by_sha[nsha][0]
            else:
                raise KeyError(f"Missing sequence for clean W7/W7.1 natural sha={nsha} (nat_id={r['nat_id']})")

        t_wa = time.time()
        print(
            f"[w7-w71-e5e2] Auditing {len(w7_w71_nat_seqs):,} unique clean W7+W7.1(T1+T2) naturals against "
            f"nat12k+viral+w55_clean_lt25 (-s 7.5 -e 5e-2 --max-seqs 5000, bidirectional)...",
            flush=True,
        )
        w7_w71_fa = td / "w7_w71_t12_nats.fasta"
        bmf27.write_fasta(w7_w71_fa, [(nsha, seq) for nsha, seq in sorted(w7_w71_nat_seqs.items())])
        w7_e5_hits_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, w7_w71_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        w7_e5_hits_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, w7_w71_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        w7_e5_hits_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, w7_w71_fa, W55_HOLDOUT_CLEAN_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
        w7_e5_bad_shas = set(w7_e5_hits_n12) | set(w7_e5_hits_vir) | set(w7_e5_hits_w55) | aux26_excl_shas
        print(
            f"[w7-w71-e5e2] Finished in {time.time() - t_wa:.1f}s: {len(w7_e5_bad_shas & set(w7_w71_nat_seqs)):,} unique naturals "
            f"flagged at -e 5e-2 (nat12k={len(w7_e5_hits_n12)}, viral={len(w7_e5_hits_vir)}, w55h={len(w7_e5_hits_w55)})",
            flush=True,
        )

        w7_e5_drop_counts: Counter[str] = Counter()
        for src_label, row_list in (("wave7", w7_rows), ("wave71_t12", w71_t12_rows)):
            for r in row_list:
                nsha = r["nat_seq_sha256"].strip()
                nid = r["nat_id"].strip()
                bad = False
                if nid in aux26_excl_ids or nsha in aux26_excl_shas:
                    bad = True
                    w7_e5_drop_counts[f"{src_label}_aux26_excl"] += 1
                if nsha in w7_e5_hits_n12:
                    fid, hid = w7_e5_hits_n12[nsha]
                    r["hits_nat12k_ge25"] = "1"
                    r["max_id_nat12k"] = f"{fid:.4f}"
                    r["hit_nat12k_id"] = hid
                    bad = True
                if nsha in w7_e5_hits_vir:
                    r["hits_viral_ge25"] = "1"
                    bad = True
                if nsha in w7_e5_hits_w55:
                    r["hits_w55_holdout_ge25"] = "1"
                    bad = True
                if bad and r["clean_all_folds_pair"] == "1":
                    r["clean_all_folds_pair"] = "0"
                    w7_e5_drop_counts[f"{src_label}_e5e2_dropped"] += 1
        print(f"[w7-w71-e5e2] Row-level -e 5e-2 clean-pair drops: {dict(w7_e5_drop_counts)}", flush=True)

    # 6. Build ZymCTRL W7.1 Q(L) keep manifest (non-destructive, deterministic, preferring clean seqs)
    zym_manifest_rows, zym_dropped_shas, zym_stats = build_zymctrl_ql_keep_manifest(
        v3_rows=v3_rows,
        track3_rows=track3_rows,
        nat12k_lens=nat12k_lens,
        max_ks_base=float(args.zymctrl_max_ks_base),
        max_ks_fulldist=float(args.zymctrl_max_ks_fulldist),
    )
    zym_cols = ["cell", "syn_idx", "syn_seq_sha256", "syn_len", "keep_ql_balanced"]
    tmp_zym = OUT_W71_ZYMCTRL_KEEP_TSV.with_suffix(".tsv.tmp")
    with tmp_zym.open("w", encoding="utf-8", newline="\n") as fh:
        wr = csv.DictWriter(fh, fieldnames=zym_cols, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for row in zym_manifest_rows:
            wr.writerow(row)
    tmp_zym.replace(OUT_W71_ZYMCTRL_KEEP_TSV)
    print(f"[write] {OUT_W71_ZYMCTRL_KEEP_TSV.name}: {len(zym_manifest_rows):,} rows", flush=True)

    # 7. Format Track-3 W7.1 rows into exact 30-col schema
    formatted_t3_rows: List[Dict[str, str]] = []
    t3_nat_by_sha: Dict[str, Tuple[str, str, str, str]] = {}

    for r in track3_rows:
        sha = str(r["syn_sha256"])
        is_zym_drop = 1 if (str(r["conditioning"]) == "enzyme" and sha in zym_dropped_shas) else 0
        is_tr_excl = 1 if (int(r["is_w55_excl"]) == 1 or is_zym_drop == 1) else 0
        syn_h12 = int(r["hits_syn_nat12k"])
        rid = str(r["picked_ref_id"])
        nsha = str(r["nat_sha256"])
        nseq = str(r["nat_seq"])

        h12 = cand_hits_n12.get(rid) if rid else None
        hvr = cand_hits_vir.get(rid) if rid else None
        hw5 = cand_hits_w55.get(rid) if rid else None
        ha26 = cand_hits_aux26.get(rid) if rid else None

        nat_safe = bool(rid and (not h12) and (not hvr) and (not hw5) and (nsha not in aux26_excl_shas))
        is_clean_pair = nat_safe and (is_tr_excl == 0) and (syn_h12 == 0)
        if is_clean_pair and nsha and nsha not in t3_nat_by_sha:
            t3_nat_by_sha[nsha] = (nseq, str(r["nat_id"]), str(r["nat_source"]), str(r["nat_stratum"]))

        if str(r["conditioning"]) == "enzyme":
            tkind = "ec"
            tid = str(r["ec"])
        else:
            tkind = "uncond_mmseqs" if rid else "uncond"
            tid = str(r["nat_acc"]) if rid else ""

        formatted_t3_rows.append(
            {
                "wave": str(r["wave"]),
                "cell": str(r["cell"]),
                "conditioning": str(r["conditioning"]),
                "syn_fasta": str(r["rel_path"]),
                "syn_idx": str(r["idx_in_file"]),
                "syn_header": str(r["syn_header"]),
                "syn_seq_sha256": sha,
                "syn_len": str(r["syn_len"]),
                "template_kind": tkind,
                "template_id": tid,
                "is_w55_holdout": "0",
                "is_train_excluded": str(is_tr_excl),
                "hits_syn_nat12k_ge25": str(syn_h12),
                "max_id_syn_nat12k": f"{float(r['max_id_syn_nat12k']):.4f}",
                "nat_id": str(r["nat_id"]),
                "nat_source": str(r["nat_source"]),
                "nat_stratum": str(r["nat_stratum"]),
                "nat_seq_sha256": nsha,
                "nat_len": str(len(nseq)) if nseq else "0",
                "syn_nat_fident": f"{float(r['syn_nat_fident']):.4f}",
                "hits_nat12k_ge25": "1" if h12 else "0",
                "max_id_nat12k": f"{h12[0]:.4f}" if h12 else "0.0000",
                "hit_nat12k_id": h12[1] if h12 else "",
                "hits_viral_ge25": "1" if hvr else "0",
                "hits_w55_holdout_ge25": "1" if hw5 else "0",
                "in_aux26_ge25": "1" if ha26 else "0",
                "max_id_aux26": f"{ha26[0]:.4f}" if ha26 else "0.0000",
                "clean_all_folds_pair": "1" if is_clean_pair else "0",
                "n_train_syns_sharing_nat": "0",
                "recommended_syn_weight": "0.0000",
            }
        )

    # 8. Merge all rows (v3 + W7 + W7.1 T1+T2 + W7.1 T3) and recompute sharing weights + deduplicated natural FASTA
    all_rows: List[Dict[str, str]] = v3_rows + w7_rows + w71_t12_rows + formatted_t3_rows

    # Double-check zero aux_v26_strict_exclusions in any clean_all_folds_pair == "1" row
    for row in all_rows:
        if row["clean_all_folds_pair"] == "1":
            nid = row["nat_id"].strip()
            nsha = row["nat_seq_sha256"].strip()
            if nid in aux26_excl_ids or nsha in aux26_excl_shas:
                row["clean_all_folds_pair"] = "0"

    # Pre-write fixed-point polish on the unified natural set so DB-size e-value shifts cannot leak
    with tempfile.TemporaryDirectory(prefix="v3_w71_fppolish_") as td_s:
        td = Path(td_s)
        for fp_pass in range(1, 5):
            cand_nats: Dict[str, str] = {}
            for row in all_rows:
                if row["clean_all_folds_pair"] != "1":
                    continue
                nsha = row["nat_seq_sha256"].strip()
                if not nsha or nsha in cand_nats:
                    continue
                if nsha in v3_nat_by_sha:
                    cand_nats[nsha] = v3_nat_by_sha[nsha][0]
                elif nsha in aux26_by_sha:
                    cand_nats[nsha] = aux26_by_sha[nsha][0]
                elif nsha in w71_pm_nat_by_sha:
                    cand_nats[nsha] = w71_pm_nat_by_sha[nsha][0]
                elif nsha in t3_nat_by_sha:
                    cand_nats[nsha] = t3_nat_by_sha[nsha][0]
            fp_fa = td / f"unified_fp_{fp_pass}.fasta"
            bmf27.write_fasta(fp_fa, [(nsha, seq) for nsha, seq in sorted(cand_nats.items())])
            fp_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, fp_fa, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            fp_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, fp_fa, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            fp_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, fp_fa, W55_HOLDOUT_CLEAN_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
            n_fp_hits = len(fp_n12) + len(fp_vir) + len(fp_w55)
            print(
                f"[unified-polish] Pass {fp_pass} (N={len(cand_nats):,}): nat12k={len(fp_n12)}, viral={len(fp_vir)}, w55h={len(fp_w55)}",
                flush=True,
            )
            if n_fp_hits == 0:
                break
            for row in all_rows:
                nsha = row["nat_seq_sha256"].strip()
                hit_any = False
                if nsha in fp_n12:
                    fid, hid = fp_n12[nsha]
                    row["hits_nat12k_ge25"] = "1"
                    row["max_id_nat12k"] = f"{fid:.4f}"
                    row["hit_nat12k_id"] = hid
                    hit_any = True
                if nsha in fp_vir:
                    row["hits_viral_ge25"] = "1"
                    hit_any = True
                if nsha in fp_w55:
                    row["hits_w55_holdout_ge25"] = "1"
                    hit_any = True
                if hit_any and row["clean_all_folds_pair"] == "1":
                    row["clean_all_folds_pair"] = "0"
                    w7_e5_drop_counts[f"unified_polish_p{fp_pass}"] += 1

    unified_nat_entries: Dict[str, Dict[str, object]] = {}
    train_syns_per_nat: Counter[str] = Counter()
    nat_origin_counts: Counter[str] = Counter()

    for row in all_rows:
        if row["clean_all_folds_pair"] != "1":
            continue
        nsha = row["nat_seq_sha256"].strip()
        if not nsha:
            raise RuntimeError(f"clean_all_folds_pair=1 row missing nat_seq_sha256: {row}")
        if nsha in v3_nat_by_sha:
            nseq, nid, nsrc, nst = v3_nat_by_sha[nsha]
            orig = "v3_matched"
        elif nsha in aux26_by_sha:
            nseq, nid, nsrc, nst = aux26_by_sha[nsha]
            orig = "aux_v26"
        elif nsha in w71_pm_nat_by_sha:
            nseq, nid, nsrc, nst = w71_pm_nat_by_sha[nsha]
            orig = "w71_netnew"
        elif nsha in t3_nat_by_sha:
            nseq, nid, nsrc, nst = t3_nat_by_sha[nsha]
            orig = "w71_track3"
        else:
            raise KeyError(f"Could not resolve natural sequence for sha={nsha}, nat_id={row['nat_id']}, wave={row['wave']}")

        # Verify sanitize_aa_seq invariance for load_matched_family_catalog compatibility
        s_cln = sanitize_aa_seq(nseq)
        assert bmf27.seq_sha256(s_cln) == nsha, f"sanitize_aa_seq altered sha for {nid}"

        train_syns_per_nat[nsha] += 1
        ent = unified_nat_entries.get(nsha)
        if ent is None:
            nat_origin_counts[orig] += 1
            ent = {
                "nat_sha256": nsha,
                "nat_seq": s_cln,
                "nat_id": nid,
                "nat_source": nsrc,
                "nat_stratum": nst if nst in VALID_STRATA else "Pre2021_InDist",
                "template_ids": [],
                "paired_cells": [],
                "paired_waves": [],
                "paired_syn_shas": [],
                "n_clean_paired_syns": 0,
                "in_aux26_ge25": int(row["in_aux26_ge25"] or "0"),
            }
            unified_nat_entries[nsha] = ent
        ent["n_clean_paired_syns"] = int(ent["n_clean_paired_syns"]) + 1
        ent["in_aux26_ge25"] = max(int(ent["in_aux26_ge25"]), int(row["in_aux26_ge25"] or "0"))
        if row["template_id"]:
            ent["template_ids"].append(row["template_id"])  # type: ignore[union-attr]
        ent["paired_cells"].append(row["cell"])  # type: ignore[union-attr]
        ent["paired_waves"].append(row["wave"])  # type: ignore[union-attr]
        ent["paired_syn_shas"].append(row["syn_seq_sha256"])  # type: ignore[union-attr]

    for row in all_rows:
        if row["clean_all_folds_pair"] == "1" and row["nat_seq_sha256"] in train_syns_per_nat:
            k_sh = train_syns_per_nat[row["nat_seq_sha256"]]
            row["n_train_syns_sharing_nat"] = str(k_sh)
            row["recommended_syn_weight"] = f"{1.0 / float(k_sh):.4f}"
        else:
            row["n_train_syns_sharing_nat"] = "0"
            row["recommended_syn_weight"] = "0.0000"

    # Write matched_family_pairs_v3_w71.tsv
    tmp_pairs = OUT_PAIRS_V3_W71_TSV.with_suffix(".tsv.tmp")
    with tmp_pairs.open("w", encoding="utf-8", newline="\n") as fh:
        wr = csv.DictWriter(fh, fieldnames=PAIR_FIELDNAMES, delimiter="\t", lineterminator="\n")
        wr.writeheader()
        for row in all_rows:
            wr.writerow(row)
    tmp_pairs.replace(OUT_PAIRS_V3_W71_TSV)
    print(
        f"[write] Unified v3+W7+W7.1 pairs -> {OUT_PAIRS_V3_W71_TSV.name} ({len(all_rows):,} rows)",
        flush=True,
    )

    # Write natural_matched_family_v3_w71.fasta
    clean_entries = list(unified_nat_entries.values())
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
            f"MatchedNatV3W71_{idx_m:05d} stratum={st} acc={nid} len={len(seq)} "
            f"src={ent['nat_source']} template={','.join(tmpls[:8])} "
            f"paired_cells={','.join(cells)} waves={','.join(waves)} "
            f"n_syn={ent['n_clean_paired_syns']} aux26_hit={ent['in_aux26_ge25']} "
            f"paired_syn_sha256={','.join(syns_full)}"
        )
        matched_records.append((hdr, seq))
    tmp_fa = OUT_NAT_V3_W71_FASTA.with_suffix(".fasta.tmp")
    bmf27.write_fasta(tmp_fa, matched_records)
    tmp_fa.replace(OUT_NAT_V3_W71_FASTA)
    print(
        f"[write] Unified v3+W7+W7.1 naturals -> {OUT_NAT_V3_W71_FASTA.name} "
        f"({len(matched_records):,} seqs, origins={dict(nat_origin_counts)})",
        flush=True,
    )

    # 9. Independent post-write verification (disk re-read + load_matched_family_catalog + bidirectional MMseqs2 -e 5e-2)
    print(
        "[verify] Running independent post-write verification (catalog integrity + bidirectional MMseqs2 -s 7.5 -e 5e-2 --max-seqs 5000)...",
        flush=True,
    )
    disk_fa_recs = list(parse_fasta(OUT_NAT_V3_W71_FASTA))
    disk_fa_shas: Set[str] = set()
    for hdr, seq in disk_fa_recs:
        s_cln = sanitize_aa_seq(seq)
        assert s_cln == seq, "Non-sanitized sequence written to FASTA!"
        st_parsed = extract_stratum(hdr)
        assert st_parsed in VALID_STRATA, f"Invalid stratum parsed from header: {hdr}"
        disk_fa_shas.add(bmf27.seq_sha256(s_cln))
    assert len(disk_fa_shas) == len(disk_fa_recs), "Duplicate sequences in natural_matched_family_v3_w71.fasta!"

    disk_clean_nat_shas: Set[str] = set()
    disk_clean_pairs = 0
    disk_excl_aux_hits = 0
    with OUT_PAIRS_V3_W71_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["clean_all_folds_pair"] == "1":
                disk_clean_pairs += 1
                nsha = row["nat_seq_sha256"].strip()
                disk_clean_nat_shas.add(nsha)
                if row["nat_id"].strip() in aux26_excl_ids or nsha in aux26_excl_shas:
                    disk_excl_aux_hits += 1

    missing_nats = disk_clean_nat_shas - disk_fa_shas
    orphan_nats = disk_fa_shas - disk_clean_nat_shas
    assert len(missing_nats) == 0, f"Missing {len(missing_nats)} clean nat_seq_sha256 in FASTA!"
    assert len(orphan_nats) == 0, f"Found {len(orphan_nats)} orphan naturals in FASTA!"
    assert disk_excl_aux_hits == 0, f"Found {disk_excl_aux_hits} aux_v26_strict_exclusions hits!"

    # Test load_matched_family_catalog directly (lazy import so sibling trainer edits do not break build)
    from train_lora_detector_v2_7 import load_matched_family_catalog  # noqa: E402

    cat = load_matched_family_catalog(OUT_PAIRS_V3_W71_TSV, OUT_NAT_V3_W71_FASTA)
    assert cat is not None
    assert len(cat.nat_sha_to_seq) == len(disk_fa_recs)
    print(
        f"[verify] Catalog load OK: clean_pairs={disk_clean_pairs:,}, unique_syn_mapped={len(cat.syn_sha_to_nat_sha):,}, "
        f"unique_nats={len(cat.nat_sha_to_seq):,}, orphans=0, missing=0, aux26_excl_hits=0",
        flush=True,
    )

    # Independent bidirectional MMseqs2 check on written FASTA
    t_v = time.time()
    v_n12 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_NAT_V3_W71_FASTA, NAT12K_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
    v_vir = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_NAT_V3_W71_FASTA, VIRAL_REF_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
    v_w55 = bmf27.run_mmseqs_bidirectional_max(mmseqs_bin, OUT_NAT_V3_W71_FASTA, W55_HOLDOUT_CLEAN_FASTA, min_seq_id=0.25, evalue=5e-2, threads=args.threads)
    print(
        f"[verify] Post-write bidirectional MMseqs2 (-s 7.5 -e 5e-2 --min-seq-id 0.25 --max-seqs 5000, {time.time() - t_v:.1f}s): "
        f"nat12k={len(v_n12)}, viral={len(v_vir)}, w55_holdout_clean_lt25={len(v_w55)}",
        flush=True,
    )
    assert len(v_n12) == 0, f"LEAK: {len(v_n12)} hits vs natural_strata_12k.fasta!"
    assert len(v_vir) == 0, f"LEAK: {len(v_vir)} hits vs sprot_viral_holdout_ref.fasta!"
    assert len(v_w55) == 0, f"LEAK: {len(v_w55)} hits vs w55_holdout_clean_lt25.fasta!"
    print("[verify] ALL 3 INDEPENDENT POST-WRITE ZERO-LEAKAGE AUDITS PASSED (0 hits >=25%-ID @ -e 5e-2)!", flush=True)

    # 10. Write provenance README
    wave_tot: Counter[str] = Counter()
    wave_clean: Counter[str] = Counter()
    wave_excl: Counter[str] = Counter()
    for row in all_rows:
        w = row["wave"]
        wave_tot[w] += 1
        if row["clean_all_folds_pair"] == "1":
            wave_clean[w] += 1
        if row["is_train_excluded"] == "1":
            wave_excl[w] += 1

    t3_by_cell: Dict[str, Counter[str]] = defaultdict(Counter)
    for row in formatted_t3_rows:
        c = row["cell"]
        d = t3_by_cell[c]
        d["total"] += 1
        if row["is_train_excluded"] == "1":
            d["excluded"] += 1
            continue
        d["elig"] += 1
        if row["clean_all_folds_pair"] == "1":
            d["clean_pair"] += 1
        elif not row["nat_seq_sha256"]:
            if row["hits_syn_nat12k_ge25"] == "1":
                d["drop_syn12k"] += 1
            else:
                d["no_nat"] += 1
        else:
            if row["hits_nat12k_ge25"] == "1":
                d["drop_nat12k"] += 1
            elif row["hits_viral_ge25"] == "1":
                d["drop_viral"] += 1
            elif row["hits_w55_holdout_ge25"] == "1":
                d["drop_w55h"] += 1
            elif row["hits_syn_nat12k_ge25"] == "1":
                d["drop_syn12k"] += 1
            else:
                d["no_nat"] += 1

    st_counts = Counter(str(e["nat_stratum"]) for e in clean_entries)
    nat_lens = [len(s) for _, s in matched_records]
    med_nat = statistics.median(nat_lens) if nat_lens else 0.0
    mean_nat = statistics.mean(nat_lens) if nat_lens else 0.0

    md_lines = [
        "# PerTokenDetector v3 Unified Wave 2–7.1 Training Inputs & Matched-Family Catalog",
        "",
        "Built deterministically and independently leak-verified by `round2/build_v3_w71_training_inputs.py`.",
        "Non-destructive: all prior v2.7/v3 manifests and synthetic FASTAs remain untouched.",
        "",
        "## Generated Artifacts",
        f"1. `round2/w55_train_leak_exclusions_v3.tsv` — **`{len(prior_excl_rows) + len(w71_excl_rows):,}`** rows (`{len(prior_excl_rows):,}` prior W5.5-mine/Wave-6 + **`{len(w71_excl_rows):,}`** newly flagged Wave-7.1 Track-3 seqs hitting `w55_holdout_clean_lt25.fasta` at `>=25%-ID`, holdout `cov >= 0.50`, `-s 7.5 -e 1e-2`).",
        f"2. `round2/w71_zymctrl_ql_keep_manifest.tsv` — **`{len(zym_manifest_rows):,}`** rows balancing Wave-7.1 `zymctrl_base` + `zymctrl_fulldist` against `natural_strata_12k.fasta` (`med=235 aa`).",
        f"3. `round2/matched_family_pairs_v3_w71.tsv` — **`{len(all_rows):,}`** total synthetic rows across Waves 1–7.1 (**`{disk_clean_pairs:,}`** `clean_all_folds_pair=1` pairs; exact 30-column v3 schema).",
        f"4. `round2/natural_matched_family_v3_w71.fasta` — **`{len(matched_records):,}`** deduplicated clean matched-family naturals (`0` orphans, `0` missing SHAs, `0` `aux_v26_strict_exclusions` hits, `med_len={med_nat:.1f}` aa, `mean_len={mean_nat:.1f}` aa).",
        f"   - Origins: `{dict(sorted(nat_origin_counts.items()))}` (includes ONLY paired `W71NetNew` targets — never the unpaired/drifted targets).",
        f"   - Strata: `{dict(sorted(st_counts.items()))}`",
        "",
        "## Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 5e-2 --min-seq-id 0.25 --max-seqs 5000`, bidirectional)",
        f"- `natural_matched_family_v3_w71.fasta` vs `natural_strata_12k.fasta`: **`{len(v_n12)}` hits**",
        f"- `natural_matched_family_v3_w71.fasta` vs `sprot_viral_holdout_ref.fasta`: **`{len(v_vir)}` hits**",
        f"- `natural_matched_family_v3_w71.fasta` vs `w55_holdout_clean_lt25.fasta`: **`{len(v_w55)}` hits**",
        f"- `load_matched_family_catalog` round-trip check: **PASSED** (`{len(cat.syn_sha_to_nat_sha):,}` unique syn SHAs -> `{len(cat.nat_sha_to_seq):,}` unique nat SHAs, `0` orphans, `0` missing).",
        f"- Borderline `-e 5e-2` hygiene audit on Wave-7 + Wave-7.1(Tracks 1+2) naturals (originally screened at `-e 1e-2`): dropped `{dict(w7_e5_drop_counts)}` rows from `clean_all_folds_pair=1` so the unified FASTA achieves strict 0-hit cleanliness at `-e 5e-2`.",
        "",
        "## ZymCTRL Wave-7.1 `Q(L)` Length-Balance Manifest (`w71_zymctrl_ql_keep_manifest.tsv`)",
        "| Cell | Prior Elig N (med) | W7.1 Raw N (med) | Before Comb N / med / KS / L-AUC | W7.1 Kept / Drop (W5.5 excl) | After Comb N / med / KS / L-AUC |",
        "| :--- | ---: | ---: | :---: | :---: | :---: |",
    ]
    for cell in ("zymctrl_base", "zymctrl_fulldist"):
        s = zym_stats[cell]
        md_lines.append(
            f"| `{cell}` | {s['prior_elig_n']:,} ({s['prior_elig_med']:.1f}) | {s['w71_raw_n']:,} ({s['w71_raw_med']:.1f}) | "
            f"{s['comb_before_n']:,} / {s['comb_before_med']:.1f} / `{s['comb_before_ks']:.4f}` / `{s['comb_before_lauc']:.4f}` | "
            f"**{s['w71_kept_n']:,}** / {s['w71_dropped_n']:,} ({s['w71_w55_excl']}) | "
            f"**{s['comb_after_n']:,}** / {s['comb_after_med']:.1f} / **`{s['comb_after_ks']:.4f}`** / **`{s['comb_after_lauc']:.4f}`** |"
        )

    md_lines.extend(
        [
            "",
            "## Unified Manifest Breakdown by Wave (`matched_family_pairs_v3_w71.tsv`)",
            "| Wave | Total Rows | Train-Excluded | Clean 1:1 Pairs |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for w in ("round2", "pilot", "wave3", "wave4", "wave5", "wave55", "wave6", "wave7", "wave71"):
        if wave_tot[w]:
            md_lines.append(f"| `{w}` | {wave_tot[w]:,} | {wave_excl[w]:,} | {wave_clean[w]:,} |")

    md_lines.extend(
        [
            "",
            "## Track-3 Wave-7.1 Audit (10 FASTAs, 9,385 Seqs)",
            "| Cell | Total | Excluded (W5.5 / Q(L)) | Active Elig | Clean 1:1 Pairs | De Novo (`no_nat`) | Drop `nat12k` | Drop `syn12k` | Drop `viral` | Drop `w55h` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, cell, _, _ in TRACK3_W71_SPECS:
        d = t3_by_cell[cell]
        md_lines.append(
            f"| `{cell}` | {d['total']:,} | {d['excluded']:,} | {d['elig']:,} | {d['clean_pair']:,} | "
            f"{d['no_nat']:,} | {d['drop_nat12k']:,} | {d['drop_syn12k']:,} | {d['drop_viral']:,} | {d['drop_w55h']:,} |"
        )

    md_lines.extend(
        [
            "",
            "## Reproduction Command",
            "```bash",
            f"/home/iodide/projects/pangram-bio/.venv/bin/python {Path(__file__).resolve()} "
            f"--zymctrl-max-ks-base {args.zymctrl_max_ks_base:.3f} --zymctrl-max-ks-fulldist {args.zymctrl_max_ks_fulldist:.3f}",
            "```",
            "",
        ]
    )
    OUT_README_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[write] Provenance README -> {OUT_README_MD.name}", flush=True)
    print(f"\n[DONE] Built & verified all v3 W7.1 training inputs in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
