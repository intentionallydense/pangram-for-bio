#!/usr/bin/env python3
"""Comprehensive Forensic Confounder Audit Across the Full pangram-bio Dataset.

Audits ALL active synthetic waves (R2, W3, W4, W5, W5.5, W6, W7, and W7.1 by default —
plus separate hygiene scan of R1 & Pilot) against ALL active natural pools
(`natural_strata_12k.fasta`, `natural_aux_hardmine_v26.fasta`,
`natural_matched_family_v3.fasta`, plus Track 2 net-new `W71U50_*` targets in
`round2/inputs_cache/wave71/w71_protmamba_nat_targets.fasta`), evaluating BOTH:
  - Raw full sequences, and
  - Exact detector-seen interior sequences (`normalize_construct_seq(seq)[10:-5]`).

Modules:
  A. Hygiene, exact/trimmed duplicates, cross-pool collisions, 12-mer overlap,
     `construct_normalizer` trigger rates, unstripped cloning-tag/scar scan,
     per-cell counts (before vs. after W7.1), and structure-cell stratum coverage.
  B. Length distribution, quantization/caps, KS/TVD, discrete length-only AUROC,
     `Q(L)`-balanced ProtMamba manifest audit, and before/after W7.1 length fixes.
  C. Positional & terminal artifacts (N0..29, C-30..-1), surviving signal-peptide/charge-dipole
     confounders inside the N-10/C-5 trimmed window, and N-to-C gradients.
  D. Trimmed 1-mer composition, variance collapse (`std_syn/std_nat`), Cys parity & zero-Cys,
     internal Met density, and length-adjusted missing-AA (pangram) coverage.
  E. Second-order covariance & proteome-origin shortcuts: GC axis (`GARP - FYMINK`),
     Mahalanobis distance to Natural AA ellipsoid, pairwise AA correlation shifts, and
     cross-pool / cross-stratum natural heterogeneity.
  F. Biophysical & structural confounders: exact pI & neutral trough `[6.6, 7.6]`,
     equivalence ratios (`E/(E+D)`, `K/(K+R)`, `E+K+A`, etc.), TM-helix proxy (`max_kd19`),
     TOP-IDP disorder, sliding-window local entropy, and hydrophobic/charge periodicity.
  G. Repeat, homopolymer, homodipeptide excess/deficit (rep-pen artifacts), zlib compression,
     internal k-mer self-repetition, and canonical biological motifs.
  H. Dipeptide (400d, raw + 1-mer O/E), gapped dipeptide (lags 2/3/4), and tripeptide (8000d) shortcuts.
  I. Adversarial non-neural surface detector benchmark (5-fold CV, LR + HistGBDT) across
     feature blocks, waves, conditioning regimes, natural strata, 1:1 matched pairs (W7 + W7.1),
     AND all 31 canonical cells (saved to deepdive JSON).
  J. Forensics on actual v2.7 OOF predictions (`oof_predictions_v2_7.tsv` &
     `wave55_stress_predictions_v2_7.tsv`): confounder correlations (raw + length-controlled
     partial Spearman) inside naturals & synthetics, Natural FP profile, Synthetic evader
     profile, and surface-predictable R^2 of v2.7 logits.

Outputs (W7.1 default mode, preserving pre-W7.1 baseline files untouched):
  - `round2/full_dataset_confounders_w71_report.txt`
  - `round2/full_dataset_confounders_w71_summary.json`
  - `round2/full_dataset_confounders_w71_deepdive.json`

Use `--w2-w7-only` to reproduce the pre-W7.1 W2–W7 baseline outputs.
"""
from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import ks_2samp, pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

from common import CANONICAL_AA_STR, is_valid_synthetic_seq, longest_homopolymer_run, parse_fasta  # noqa: E402
from construct_normalizer import normalize_construct_seq, sanitize_aa_seq, strip_construct_tags  # noqa: E402

TRIM_N = 10
TRIM_C = 5
SEED = 42
N_WORKERS = min(8, max(1, os.cpu_count() or 1))

AA_LIST = list(CANONICAL_AA_STR)
AA_TO_IDX = {a: i for i, a in enumerate(AA_LIST)}
AA_BYTES = {ord(a): i for i, a in enumerate(AA_LIST)}

# Biophysical tables (indexed 0..19 in CANONICAL_AA_STR = "ACDEFGHIKLMNPQRSTVWY")
# Kyte-Doolittle hydropathy
KD_TABLE = np.array(
    [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3],
    dtype=np.float32,
)
# TOP-IDP disorder propensity (Campen et al. 2008)
TOP_IDP_TABLE = np.array(
    [0.06, 0.02, 0.192, 0.736, -0.697, 0.166, 0.303, -0.486, 0.586, -0.326, -0.397, 0.007, 0.987, 0.318, 0.18, 0.341, 0.059, -0.121, -0.884, -0.51],
    dtype=np.float32,
)
# Charge at pH 7.4
CHARGE_TABLE = np.array(
    [0, 0, -1, -1, 0, 0, 0.1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
    dtype=np.float32,
)
# pKa values (EMBOSS)
PKA_NTERM = 8.6
PKA_CTERM = 3.6
PKA_POS = {AA_TO_IDX["K"]: 10.8, AA_TO_IDX["R"]: 12.5, AA_TO_IDX["H"]: 6.5}
PKA_NEG = {AA_TO_IDX["D"]: 3.9, AA_TO_IDX["E"]: 4.1, AA_TO_IDX["C"]: 8.5, AA_TO_IDX["Y"]: 10.1}

GARP_IDX = [AA_TO_IDX[a] for a in "GARP"]
FYMINK_IDX = [AA_TO_IDX[a] for a in "FYMINK"]
HYDRO_IDX = [AA_TO_IDX[a] for a in "AILMFWV"]
AROM_IDX = [AA_TO_IDX[a] for a in "FWY"]
POS_IDX = [AA_TO_IDX[a] for a in "KR"]
NEG_IDX = [AA_TO_IDX[a] for a in "DE"]

# Unstripped tag / scar / localization motif regexes
TAG_SCAR_REGEXES: List[Tuple[str, re.Pattern[str]]] = [
    ("His4+", re.compile(r"H{4,}")),
    ("His6+", re.compile(r"H{6,}")),
    ("GGGGS", re.compile(r"GGGGS")),
    ("GGGS", re.compile(r"GGGS")),
    ("GSGS_GSSG", re.compile(r"GSGS|GSSG")),
    ("TEV_ENLYFQ", re.compile(r"ENLYFQ")),
    ("Thrombin_LVPRGS", re.compile(r"LVPRGS")),
    ("HRV3C_LEVLFQ", re.compile(r"LEVLFQ")),
    ("FLAG_DYKDDD", re.compile(r"DYKDDD")),
    ("Strep_WSHPQF", re.compile(r"WSHPQF")),
    ("HA_YPYDVPD", re.compile(r"YPYDVPD")),
    ("Myc_EQKLISE", re.compile(r"EQKLISE")),
    ("GSHM_scar", re.compile(r"GSHM")),
    ("MGSS_scar", re.compile(r"MGSS")),
    ("AAALE_scar", re.compile(r"AAALE")),
    ("DDDDK", re.compile(r"DDDDK")),
    ("LPETG", re.compile(r"LPETG")),
    ("KDEL_HDEL", re.compile(r"[KH]DEL")),
]

BIO_MOTIF_REGEXES: List[Tuple[str, re.Pattern[str]]] = [
    ("N_glyco", re.compile(r"N[^P][ST]")),
    ("CXXC", re.compile(r"C..C")),
    ("GXGXXG", re.compile(r"G.G..G")),
    ("GXXG", re.compile(r"G..G")),
    ("PXXP", re.compile(r"P..P")),
    ("Acidic4+", re.compile(r"[DE]{4,}")),
    ("Basic4+", re.compile(r"[KR]{4,}")),
    ("LeuZip", re.compile(r"L.{6}L.{6}L")),
    ("PP_di", re.compile(r"PP")),
    ("PG_GP", re.compile(r"PG|GP")),
    ("GG_di", re.compile(r"GG")),
]

# Conditioning mapping for all waves
COND_MAP_PATTERNS: List[Tuple[str, str]] = [
    ("homolog", "homolog"),
    ("protmamba", "homolog"),
    ("struct", "structure"),
    ("invfold", "structure"),
    ("esm_if1", "structure"),
    ("esm-if1", "structure"),
    ("if1_", "structure"),
    ("mpnn", "structure"),
    ("proteinmpnn", "structure"),
    ("saprot", "structure"),
    ("sap_", "structure"),
    ("esm3", "structure"),
    ("esm-3", "structure"),
    ("zymctrl", "ec_tag"),
    ("scaffold", "scaffold"),
    ("partial", "partial"),
    ("primed", "primed"),
]


def infer_conditioning(stem: str) -> str:
    low = stem.lower()
    for pat, cond in COND_MAP_PATTERNS:
        if pat in low:
            return cond
    return "uncond"


def canonical_cell_name(stem: str) -> str:
    s = stem
    for pfx in ("w5_", "w55_", "w6_", "w7_", "w71_"):
        if s.startswith(pfx):
            s = s[len(pfx):]
            break
    aliases = {
        "evodiff_640m": "EvoDiff",
        "pg2_fulldist": "pg2_fulldist_clean",
        "esm_if1": "ESM-IF1",
        "esm3": "ESM-3_Open",
        "proteinmpnn": "ProteinMPNN",
        "saprot": "Saprot",
        "dplm2_invfold": "dplm2_650m_invfold",
    }
    return aliases.get(s, s)


def extract_stratum(header: str) -> str:
    m = re.search(r"stratum=([^\s]+)", header)
    if m:
        return m.group(1)
    if "DarkMatter" in header:
        return "DarkMatter_Metagenomic"
    if "Post2021" in header or "Temporal" in header:
        return "Post2021_Temporal"
    if "Excised" in header:
        return "Excised_Domains"
    if "Pre2021" in header or "InDist" in header:
        return "Pre2021_InDist"
    return "Unknown"


def seq_sha256(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def trim_seq(s: str, trim_n: int = TRIM_N, trim_c: int = TRIM_C) -> str:
    if len(s) <= trim_n + trim_c + 1:
        return s
    return s[trim_n : len(s) - trim_c]


def compute_pi_from_counts(counts: np.ndarray) -> float:
    """Fast bisection Henderson-Hasselbalch isoelectric point."""
    nK, nR, nH = float(counts[8]), float(counts[14]), float(counts[6])
    nD, nE, nC, nY = float(counts[2]), float(counts[3]), float(counts[1]), float(counts[19])
    lo, hi = 2.0, 13.5
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        pos = (
            1.0 / (1.0 + 10.0 ** (mid - PKA_NTERM))
            + nK / (1.0 + 10.0 ** (mid - 10.8))
            + nR / (1.0 + 10.0 ** (mid - 12.5))
            + nH / (1.0 + 10.0 ** (mid - 6.5))
        )
        neg = (
            1.0 / (1.0 + 10.0 ** (PKA_CTERM - mid))
            + nD / (1.0 + 10.0 ** (3.9 - mid))
            + nE / (1.0 + 10.0 ** (4.1 - mid))
            + nC / (1.0 + 10.0 ** (8.5 - mid))
            + nY / (1.0 + 10.0 ** (10.1 - mid))
        )
        if pos > neg:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# Feature names for the per-sequence rich feature vector (computed on trimmed interior seq!)
SCALAR_FEAT_NAMES: List[str] = (
    [f"aa_{a}" for a in AA_LIST]  # 0..19
    + [
        "raw_len",                # 20
        "trim_len",               # 21
        "norm_stripped_n",        # 22
        "norm_stripped_c",        # 23
        "len_mod10_zero",         # 24
        "len_mod5_zero",          # 25
        "n_distinct_aa",          # 26
        "shannon_ent",            # 27
        "max_single_aa_frac",     # 28
        "max_run",                # 29
        "homodipep_obs",          # 30
        "homodipep_excess",       # 31
        "uniq_4mer_ratio",        # 32
        "uniq_6mer_ratio",        # 33
        "zlib_ratio",             # 34
        "cys_zero",               # 35
        "cys_even_ge2",           # 36 (1 if C>=2 and even, 0 if C>=2 and odd, 0.5 if C<2)
        "cys_count",              # 37
        "int_met_zero",           # 38
        "garp_frac",              # 39
        "fymink_frac",            # 40
        "gc_axis",                # 41 (GARP - FYMINK)
        "pi",                     # 42
        "pi_in_trough",           # 43 (6.6 <= pI <= 7.6)
        "ncpr",                   # 44
        "abs_ncpr",               # 45
        "fcr",                    # 46 (D+E+K+R)
        "hydro_frac",             # 47
        "arom_frac",              # 48
        "pg_frac",                # 49
        "eka_frac",               # 50
        "ratio_E_ED",             # 51
        "ratio_K_KR",             # 52
        "ratio_I_ILV",            # 53
        "ratio_S_ST",             # 54
        "ratio_N_NQ",             # 55
        "ratio_F_FYW",            # 56
        "kd_mean",                # 57
        "kd_std",                 # 58
        "max_kd19",               # 59 (TM helix proxy)
        "tm_ge16",                # 60
        "tm_ge18",                # 61
        "top_idp_mean",           # 62
        "uversky_score",          # 63 (kd_mean - 2.785*abs_ncpr)
        "min_ent20",              # 64
        "q10_ent20",              # 65
        "std_ent20",              # 66
        "frac_low_ent20",         # 67
        "win_kd_std",             # 68 (20-aa window mean KD std -> domain heterogeneity)
        "win_chg_std",            # 69 (20-aa window mean charge std)
        "kd_acf1",                # 70
        "kd_acf2",                # 71 (beta-strand)
        "kd_acf3",                # 72 (alpha-helix)
        "kd_acf4",                # 73 (alpha-helix)
        "chg_acf1",               # 74
        "chg_acf2",               # 75
        "chg_acf3",               # 76
        "chg_acf4",               # 77
        # Near-terminal surviving signals INSIDE trim (raw 10..24 and -20..-6) + N->C gradients
        "nt15_kd_diff",           # 78 (mean KD of trim[:15] - interior mean KD -> signal peptide h-region!)
        "nt15_alvf_diff",         # 79 (A+L+V+F frac in trim[:15] - interior)
        "nt15_chg_diff",          # 80 (net charge of trim[:15] - interior)
        "ct15_kd_diff",           # 81 (mean KD of trim[-15:] - interior)
        "ct15_chg_diff",          # 82 (net charge of trim[-15:] - interior)
        "nc_half_kd_diff",        # 83 (N-half KD - C-half KD)
        "nc_half_chg_diff",       # 84 (N-half chg - C-half chg)
        "nc_half_ent_diff",       # 85 (N-half ent - C-half ent)
        # Raw N0..9 / C-5..-1 diagnostics (for comparison against trimmed!)
        "raw_starts_M",           # 86
        "raw_n10_kd",             # 87
        "raw_n10_chg",            # 88
        "raw_c5_chg",             # 89
        # Motif densities (per 100 aa in trimmed seq)
        "motif_nglyco_d",         # 90
        "motif_cxxc_d",           # 91
        "motif_gxgxxg_d",         # 92
        "motif_gxxg_d",           # 93
        "motif_pxxp_d",           # 94
        "motif_acidic4_d",        # 95
        "motif_basic4_d",         # 96
        "motif_leuzip_d",         # 97
        "motif_pp_d",             # 98
        "motif_pggp_d",           # 99
        "motif_gg_d",             # 100
        "any_unstripped_tag_trim",# 101
    ]
)


def _extract_chunk(seqs: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    """Worker function computing rich features, dipeptides, gapped dipeptides, positional counts, and tag counts."""
    n_seq = len(seqs)
    n_feat = len(SCALAR_FEAT_NAMES)
    X = np.zeros((n_seq, n_feat), dtype=np.float32)
    dipep = np.zeros((n_seq, 400), dtype=np.float32)
    # Accumulate positional AA counts: raw N0..29 (30x20), raw C-30..-1 (30x20)
    pos_n = np.zeros((30, 20), dtype=np.int64)
    pos_c = np.zeros((30, 20), dtype=np.int64)
    # Accumulate gapped dipeptides lag 2, 3, 4 (3 x 400)
    gap_sum = np.zeros((3, 400), dtype=np.float64)
    tag_trim_hits: Dict[str, int] = defaultdict(int)
    strip_tag_hits: Dict[str, int] = defaultdict(int)

    for i, raw in enumerate(seqs):
        s_clean = sanitize_aa_seq(raw)
        sr = strip_construct_tags(s_clean)
        s_norm = sr.cleaned_seq
        for tn in sr.stripped_n_tags:
            strip_tag_hits[f"N:{tn}"] += 1
        for tn in sr.stripped_c_tags:
            strip_tag_hits[f"C:{tn}"] += 1

        raw_L = len(s_clean)
        st = trim_seq(s_norm)
        L = len(st)
        if L < 5:
            st = s_clean
            L = max(1, len(st))

        # Raw positional counts (on s_norm, before N-10/C-5 trim, matching detector input!)
        norm_L = len(s_norm)
        raw_arr = np.frombuffer(s_norm.encode("ascii"), dtype=np.uint8)
        idx_norm = np.empty(norm_L, dtype=np.int16)
        for k_pos in range(min(30, norm_L)):
            ai = AA_BYTES.get(int(raw_arr[k_pos]), -1)
            if ai >= 0:
                pos_n[k_pos, ai] += 1
        for k_pos in range(min(30, norm_L)):
            ai = AA_BYTES.get(int(raw_arr[norm_L - 1 - k_pos]), -1)
            if ai >= 0:
                pos_c[29 - k_pos, ai] += 1

        # Trimmed index array
        b_arr = np.frombuffer(st.encode("ascii"), dtype=np.uint8)
        idx = np.array([AA_BYTES.get(int(b), 0) for b in b_arr], dtype=np.int32)
        counts = np.bincount(idx, minlength=20).astype(np.float32)
        freqs = counts / float(L)
        X[i, :20] = freqs

        X[i, 20] = float(raw_L)
        X[i, 21] = float(L)
        X[i, 22] = float(sr.stripped_n_len)
        X[i, 23] = float(sr.stripped_c_len)
        X[i, 24] = 1.0 if (raw_L % 10 == 0) else 0.0
        X[i, 25] = 1.0 if (raw_L % 5 == 0) else 0.0
        X[i, 26] = float(np.count_nonzero(counts))

        nz = freqs[freqs > 0]
        ent = float(-np.sum(nz * np.log2(nz)))
        X[i, 27] = ent
        X[i, 28] = float(np.max(freqs))
        X[i, 29] = float(longest_homopolymer_run(st))

        # Dipeptides & homodipeptides
        if L > 1:
            dp_idx = idx[:-1] * 20 + idx[1:]
            dp_c = np.bincount(dp_idx, minlength=400).astype(np.float32) / float(L - 1)
            dipep[i] = dp_c
            homo_obs = float(np.mean(idx[:-1] == idx[1:]))
            homo_exp = float(np.sum(freqs * freqs))
            X[i, 30] = homo_obs
            X[i, 31] = homo_obs - homo_exp
            for gi, lag in enumerate((2, 3, 4)):
                if L > lag:
                    g_idx = idx[:-lag] * 20 + idx[lag:]
                    gap_sum[gi] += np.bincount(g_idx, minlength=400).astype(np.float64) / float(L - lag)

        # Internal k-mer self-repetition & zlib ratio
        if L >= 4:
            n4 = L - 3
            X[i, 32] = float(len({st[k : k + 4] for k in range(n4)})) / float(n4)
        else:
            X[i, 32] = 1.0
        if L >= 6:
            n6 = L - 5
            X[i, 33] = float(len({st[k : k + 6] for k in range(n6)})) / float(n6)
        else:
            X[i, 33] = 1.0
        X[i, 34] = float(len(zlib.compress(st.encode("ascii"), level=6))) / float(L)

        # Cysteine & Internal Met
        c_cnt = int(counts[1])
        X[i, 35] = 1.0 if c_cnt == 0 else 0.0
        X[i, 36] = 0.5 if c_cnt < 2 else (1.0 if (c_cnt % 2 == 0) else 0.0)
        X[i, 37] = float(c_cnt)
        X[i, 38] = 1.0 if int(counts[10]) == 0 else 0.0

        # GC axis
        garp = float(np.sum(freqs[GARP_IDX]))
        fymink = float(np.sum(freqs[FYMINK_IDX]))
        X[i, 39] = garp
        X[i, 40] = fymink
        X[i, 41] = garp - fymink

        # pI & charge
        pi_val = compute_pi_from_counts(counts)
        X[i, 42] = pi_val
        X[i, 43] = 1.0 if (6.6 <= pi_val <= 7.6) else 0.0
        pos_f = float(freqs[8] + freqs[14])
        neg_f = float(freqs[2] + freqs[3])
        ncpr = pos_f - neg_f
        X[i, 44] = ncpr
        X[i, 45] = abs(ncpr)
        X[i, 46] = pos_f + neg_f
        X[i, 47] = float(np.sum(freqs[HYDRO_IDX]))
        X[i, 48] = float(np.sum(freqs[AROM_IDX]))
        X[i, 49] = float(freqs[12] + freqs[5])
        X[i, 50] = float(freqs[3] + freqs[8] + freqs[0])

        # Equivalence ratios (with tiny smooth Laplace prior so 0/0 -> 0.5)
        X[i, 51] = float((counts[3] + 0.5) / (counts[3] + counts[2] + 1.0))  # E/(E+D)
        X[i, 52] = float((counts[8] + 0.5) / (counts[8] + counts[14] + 1.0))  # K/(K+R)
        X[i, 53] = float((counts[7] + 0.5) / (counts[7] + counts[9] + counts[17] + 1.5))  # I/(I+L+V)
        X[i, 54] = float((counts[15] + 0.5) / (counts[15] + counts[16] + 1.0))  # S/(S+T)
        X[i, 55] = float((counts[11] + 0.5) / (counts[11] + counts[13] + 1.0))  # N/(N+Q)
        X[i, 56] = float((counts[4] + 0.5) / (counts[4] + counts[19] + counts[18] + 1.5))  # F/(F+Y+W)

        # Hydropathy, TM helix, TOP-IDP, Uversky
        kd_seq = KD_TABLE[idx]
        chg_seq = CHARGE_TABLE[idx]
        kd_mean = float(np.mean(kd_seq))
        kd_std = float(np.std(kd_seq))
        X[i, 57] = kd_mean
        X[i, 58] = kd_std
        if L >= 19:
            cs = np.empty(L + 1, dtype=np.float32)
            cs[0] = 0.0
            np.cumsum(kd_seq, out=cs[1:])
            w19 = (cs[19:] - cs[:-19]) / 19.0
            max_kd19 = float(np.max(w19))
        else:
            max_kd19 = kd_mean
        X[i, 59] = max_kd19
        X[i, 60] = 1.0 if max_kd19 >= 1.6 else 0.0
        X[i, 61] = 1.0 if max_kd19 >= 1.8 else 0.0
        X[i, 62] = float(np.mean(TOP_IDP_TABLE[idx]))
        # Scaled Kyte-Doolittle [0,1]: (kd+4.5)/9.0 vs Uversky line H = 1.151*R + 0.413
        kd_norm01 = (kd_mean + 4.5) / 9.0
        X[i, 63] = kd_norm01 - (1.151 * abs(ncpr) + 0.413)

        # Sliding-window (20-aa, stride 5) local entropy, KD std, charge std
        if L >= 20:
            ents = []
            wkds = []
            wchgs = []
            for start in range(0, L - 19, 5):
                sub = idx[start : start + 20]
                wc = np.bincount(sub, minlength=20)
                wp = wc[wc > 0] / 20.0
                ents.append(float(-np.sum(wp * np.log2(wp))))
                wkds.append(float(np.mean(kd_seq[start : start + 20])))
                wchgs.append(float(np.mean(chg_seq[start : start + 20])))
            ents_a = np.array(ents, dtype=np.float32)
            X[i, 64] = float(np.min(ents_a))
            X[i, 65] = float(np.quantile(ents_a, 0.10))
            X[i, 66] = float(np.std(ents_a))
            X[i, 67] = float(np.mean(ents_a < 2.5))
            X[i, 68] = float(np.std(wkds))
            X[i, 69] = float(np.std(wchgs))
        else:
            X[i, 64] = ent
            X[i, 65] = ent
            X[i, 66] = 0.0
            X[i, 67] = 1.0 if ent < 2.5 else 0.0
            X[i, 68] = 0.0
            X[i, 69] = 0.0

        # Hydropathy & Charge autocorrelation at lags 1..4
        kd_c = kd_seq - kd_mean
        kd_v = float(np.dot(kd_c, kd_c))
        if kd_v > 1e-6 and L > 5:
            for li_lag, lag in enumerate((1, 2, 3, 4)):
                X[i, 70 + li_lag] = float(np.dot(kd_c[:-lag], kd_c[lag:]) / kd_v)
        chg_c = chg_seq - float(np.mean(chg_seq))
        chg_v = float(np.dot(chg_c, chg_c))
        if chg_v > 1e-6 and L > 5:
            for li_lag, lag in enumerate((1, 2, 3, 4)):
                X[i, 74 + li_lag] = float(np.dot(chg_c[:-lag], chg_c[lag:]) / chg_v)

        # Surviving near-terminal signals inside trimmed seq + N-half vs C-half gradients
        w_end = min(15, L // 2)
        if w_end >= 5:
            nt_kd = float(np.mean(kd_seq[:w_end]))
            ct_kd = float(np.mean(kd_seq[-w_end:]))
            nt_chg = float(np.mean(chg_seq[:w_end]))
            ct_chg = float(np.mean(chg_seq[-w_end:]))
            mid_kd = float(np.mean(kd_seq[w_end:-w_end])) if L > 2 * w_end else kd_mean
            mid_chg = float(np.mean(chg_seq[w_end:-w_end])) if L > 2 * w_end else float(np.mean(chg_seq))
            alvf_mask = (idx == 0) | (idx == 9) | (idx == 17) | (idx == 4)
            nt_alvf = float(np.mean(alvf_mask[:w_end]))
            mid_alvf = float(np.mean(alvf_mask[w_end:-w_end])) if L > 2 * w_end else float(np.mean(alvf_mask))
            X[i, 78] = nt_kd - mid_kd
            X[i, 79] = nt_alvf - mid_alvf
            X[i, 80] = nt_chg - mid_chg
            X[i, 81] = ct_kd - mid_kd
            X[i, 82] = ct_chg - mid_chg

        half = L // 2
        if half >= 5:
            X[i, 83] = float(np.mean(kd_seq[:half]) - np.mean(kd_seq[half:]))
            X[i, 84] = float(np.mean(chg_seq[:half]) - np.mean(chg_seq[half:]))
            c_nh = np.bincount(idx[:half], minlength=20)
            p_nh = c_nh[c_nh > 0] / float(half)
            c_ch = np.bincount(idx[half:], minlength=20)
            p_ch = c_ch[c_ch > 0] / float(L - half)
            X[i, 85] = float(-np.sum(p_nh * np.log2(p_nh)) + np.sum(p_ch * np.log2(p_ch)))

        # Raw terminal diagnostics (for comparison)
        X[i, 86] = 1.0 if s_norm.startswith("M") else 0.0
        n10_idx = np.array([AA_BYTES.get(ord(c), 0) for c in s_norm[: min(10, norm_L)]], dtype=np.int32)
        c5_idx = np.array([AA_BYTES.get(ord(c), 0) for c in s_norm[max(0, norm_L - 5) :]], dtype=np.int32)
        X[i, 87] = float(np.mean(KD_TABLE[n10_idx])) if len(n10_idx) else 0.0
        X[i, 88] = float(np.mean(CHARGE_TABLE[n10_idx])) if len(n10_idx) else 0.0
        X[i, 89] = float(np.mean(CHARGE_TABLE[c5_idx])) if len(c5_idx) else 0.0

        # Biological motifs per 100 aa
        scale100 = 100.0 / float(L)
        for mi, (_, pat) in enumerate(BIO_MOTIF_REGEXES):
            X[i, 90 + mi] = float(len(pat.findall(st))) * scale100

        # Unstripped tags/scars inside trimmed interior
        any_tag = 0.0
        for tname, pat in TAG_SCAR_REGEXES:
            if pat.search(st):
                tag_trim_hits[tname] += 1
                any_tag = 1.0
        X[i, 101] = any_tag

    return X, dipep, pos_n, pos_c, gap_sum, dict(tag_trim_hits), dict(strip_tag_hits)


def extract_features_parallel(seqs: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, int]]:
    if len(seqs) < 2000 or N_WORKERS <= 1:
        return _extract_chunk(seqs)
    chunk_size = math.ceil(len(seqs) / N_WORKERS)
    chunks = [seqs[i : i + chunk_size] for i in range(0, len(seqs), chunk_size)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        results = list(ex.map(_extract_chunk, chunks))
    X = np.vstack([r[0] for r in results])
    dipep = np.vstack([r[1] for r in results])
    pos_n = np.sum([r[2] for r in results], axis=0)
    pos_c = np.sum([r[3] for r in results], axis=0)
    gap_sum = np.sum([r[4] for r in results], axis=0)
    tag_trim = Counter()
    strip_tag = Counter()
    for r in results:
        tag_trim.update(r[5])
        strip_tag.update(r[6])
    return X, dipep, pos_n, pos_c, gap_sum, dict(tag_trim), dict(strip_tag)


def jsd_bits_from_counts(c1: np.ndarray, c2: np.ndarray) -> float:
    p = (c1.astype(np.float64) + 1e-6)
    p /= p.sum()
    q = (c2.astype(np.float64) + 1e-6)
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """(mean(a) - mean(b)) / pooled_std."""
    va = float(np.var(a, ddof=1)) if len(a) > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if len(b) > 1 else 0.0
    sd = math.sqrt(0.5 * (va + vb))
    return float((np.mean(a) - np.mean(b)) / sd) if sd > 1e-12 else 0.0


def single_feat_auroc(syn_vals: np.ndarray, nat_vals: np.ndarray) -> float:
    y = np.r_[np.ones(len(syn_vals)), np.zeros(len(nat_vals))]
    s = np.r_[syn_vals, nat_vals]
    if np.std(s) < 1e-12:
        return 0.5
    return float(roc_auc_score(y, s))


def discrete_length_auroc(syn_lens: np.ndarray, nat_lens: np.ndarray, seed: int = SEED) -> float:
    """5-fold out-of-fold AUROC of an empirical integer-length log-odds classifier."""
    n = min(len(syn_lens), len(nat_lens))
    rng = np.random.RandomState(seed)
    sl = rng.choice(syn_lens, n, replace=False) if len(syn_lens) > n else syn_lens
    nl = rng.choice(nat_lens, n, replace=False) if len(nat_lens) > n else nat_lens
    X = np.r_[sl, nl].astype(np.int32)
    y = np.r_[np.ones(len(sl), dtype=np.int32), np.zeros(len(nl), dtype=np.int32)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(X, y):
        c_syn = np.bincount(np.clip(X[tr][y[tr] == 1], 0, 600), minlength=601).astype(np.float64) + 0.5
        c_nat = np.bincount(np.clip(X[tr][y[tr] == 0], 0, 600), minlength=601).astype(np.float64) + 0.5
        p_syn = c_syn / c_syn.sum()
        p_nat = c_nat / c_nat.sum()
        ll = np.log(p_syn / p_nat)
        oof[te] = ll[np.clip(X[te], 0, 600)]
    return float(roc_auc_score(y, oof))


def build_tripeptide_csr(seqs: Sequence[str]) -> csr_matrix:
    """Fast sparse 8000-dim tripeptide frequency matrix on trimmed sequences."""
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i, s in enumerate(seqs):
        st = trim_seq(normalize_construct_seq(sanitize_aa_seq(s), sanitize=False))
        L = len(st)
        if L < 3:
            continue
        b = np.frombuffer(st.encode("ascii"), dtype=np.uint8)
        arr = np.array([AA_BYTES.get(int(x), 0) for x in b], dtype=np.int32)
        t_idx = arr[:-2] * 400 + arr[1:-1] * 20 + arr[2:]
        u, c = np.unique(t_idx, return_counts=True)
        inv = 1.0 / float(L - 2)
        rows.extend([i] * len(u))
        cols.extend(u.tolist())
        vals.extend((c * inv).tolist())
    return csr_matrix((vals, (rows, cols)), shape=(len(seqs), 8000), dtype=np.float32)


def build_positional_onehot(seqs: Sequence[str], positions_n: Sequence[int], positions_c: Sequence[int]) -> np.ndarray:
    """One-hot AA encoding at selected raw N-term (`positions_n`, 0-based) and C-term (`positions_c`, negative)."""
    k_tot = len(positions_n) + len(positions_c)
    out = np.zeros((len(seqs), k_tot * 20), dtype=np.float32)
    for i, s in enumerate(seqs):
        sn = normalize_construct_seq(sanitize_aa_seq(s), sanitize=False)
        L = len(sn)
        col = 0
        for p in positions_n:
            if p < L:
                ai = AA_TO_IDX.get(sn[p], -1)
                if ai >= 0:
                    out[i, col * 20 + ai] = 1.0
            col += 1
        for p in positions_c:
            idx_p = L + p
            if 0 <= idx_p < L:
                ai = AA_TO_IDX.get(sn[idx_p], -1)
                if ai >= 0:
                    out[i, col * 20 + ai] = 1.0
            col += 1
    return out


def cv_eval_classifier(
    X_syn: Any,
    X_nat: Any,
    nat_strata: Optional[Sequence[str]] = None,
    model_kind: str = "lr",
    C: float = 0.5,
    seed: int = SEED,
) -> Dict[str, float]:
    """5-fold stratified CV returning AUROC, TPR@1%FPR (pooled + per-stratum), and OOF scores."""
    is_sparse = isinstance(X_syn, csr_matrix)
    if is_sparse:
        from scipy.sparse import vstack as sp_vstack
        X = sp_vstack([X_syn, X_nat]).tocsr()
    else:
        X = np.vstack([X_syn, X_nat])
    n_syn = X_syn.shape[0]
    n_nat = X_nat.shape[0]
    y = np.r_[np.ones(n_syn, dtype=np.int32), np.zeros(n_nat, dtype=np.int32)]

    # Stratify naturals by stratum if provided
    strat_labels = np.zeros(len(y), dtype=np.int32)
    strat_labels[:n_syn] = 1
    if nat_strata is not None:
        st_uniq = sorted(set(nat_strata))
        st_map = {st: 2 + j for j, st in enumerate(st_uniq)}
        strat_labels[n_syn:] = [st_map[st] for st in nat_strata]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, te in skf.split(np.zeros(len(y)), strat_labels):
        if model_kind == "lr":
            if is_sparse:
                clf = LogisticRegression(C=C, max_iter=500, solver="lbfgs", class_weight="balanced")
                clf.fit(X[tr], y[tr])
                oof[te] = clf.decision_function(X[te])
            else:
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[tr])
                Xte = sc.transform(X[te])
                clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
                clf.fit(Xtr, y[tr])
                oof[te] = clf.decision_function(Xte)
        elif model_kind == "hgb":
            w = np.ones(len(tr), dtype=np.float64)
            w[y[tr] == 1] = 0.5 / max(1, np.sum(y[tr] == 1))
            w[y[tr] == 0] = 0.5 / max(1, np.sum(y[tr] == 0))
            w *= len(tr)
            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=6,
                learning_rate=0.07,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=seed,
            )
            clf.fit(X[tr], y[tr], sample_weight=w)
            p = np.clip(clf.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
            oof[te] = np.log(p / (1.0 - p))
        else:
            raise ValueError(model_kind)

    syn_s = oof[:n_syn]
    nat_s = oof[n_syn:]
    auroc = float(roc_auc_score(y, oof))
    thr1 = float(np.quantile(nat_s, 0.99))
    tpr1 = float(np.mean(syn_s > thr1))
    out: Dict[str, float] = {"auroc": auroc, "tpr1_pool": tpr1}
    if nat_strata is not None:
        st_arr = np.array(nat_strata)
        for st in sorted(set(nat_strata)):
            m = st_arr == st
            if np.sum(m) >= 50:
                t_st = float(np.quantile(nat_s[m], 0.99))
                out[f"tpr1_{st}"] = float(np.mean(syn_s > t_st))
                out[f"auroc_{st}"] = float(roc_auc_score(np.r_[np.ones(n_syn), np.zeros(np.sum(m))], np.r_[syn_s, nat_s[m]]))
                out[f"fpr_{st}_at_pool1"] = float(np.mean(nat_s[m] > thr1))
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Full-dataset forensic confounder & balance audit.")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--include-w71",
        dest="include_w71",
        action="store_true",
        default=True,
        help="Include Wave 7.1 (default) and write to full_dataset_confounders_w71_* outputs.",
    )
    grp.add_argument(
        "--w2-w7-only",
        dest="include_w71",
        action="store_false",
        help="Reproduce the pre-Wave 7.1 baseline (Waves 2–7 only) writing to full_dataset_confounders_* outputs.",
    )
    ap.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Optional output filename prefix under round2/ (defaults to full_dataset_confounders_w71 when W7.1 is included, else full_dataset_confounders).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    include_w71 = bool(args.include_w71)
    wave_span_label = "W2–W7.1" if include_w71 else "W2–W7"
    wave_span_short = "W2-7.1" if include_w71 else "W2-7"
    out_prefix = args.output_prefix or ("full_dataset_confounders_w71" if include_w71 else "full_dataset_confounders")

    t0 = time.time()
    out_lines: List[str] = []
    P = out_lines.append
    summary: Dict[str, Any] = {
        "include_w71": include_w71,
        "wave_span": wave_span_label,
    }
    deepdive: Dict[str, Any] = {}

    P("=" * 124)
    P(f"FULL-DATASET FORENSIC CONFOUNDER AUDIT (WAVES {'2–7.1' if include_w71 else '2–7'} SYNTHETICS vs ALL NATURAL POOLS + v2.7 OOF FORENSICS)")
    P("=" * 124)

    # =========================================================================
    # 0. LOAD ALL DATASETS
    # =========================================================================
    print("[1/10] Loading all synthetic waves and natural pools...")
    ACTIVE_SYN_WAVES = [
        ("R2", REPO_ROOT / "sequences_round2"),
        ("W3", REPO_ROOT / "sequences_wave3"),
        ("W4", REPO_ROOT / "sequences_wave4_filtered"),
        ("W5", REPO_ROOT / "sequences_wave5_filtered"),
        ("W5.5", REPO_ROOT / "sequences_wave55_filtered"),
        ("W6", REPO_ROOT / "sequences_wave6_filtered"),
        ("W7", REPO_ROOT / "sequences_wave7_filtered"),
    ]
    if include_w71:
        ACTIVE_SYN_WAVES.append(("W7.1", REPO_ROOT / "sequences_wave71_filtered"))
    LEGACY_WAVES = [
        ("R1_legacy", REPO_ROOT / "sequences"),
        ("Pilot", REPO_ROOT / "round2" / "sequences_pilot"),
    ]
    NAT_POOLS: List[Tuple[str, Path, Optional[str]]] = [
        ("Nat12k", ROUND2_DIR / "natural_strata_12k.fasta", None),
        ("AuxV26", ROUND2_DIR / "natural_aux_hardmine_v26.fasta", None),
        ("MatchedV3", ROUND2_DIR / "natural_matched_family_v3.fasta", None),
    ]
    w71_pm_nat_path = ROUND2_DIR / "inputs_cache" / "wave71" / "w71_protmamba_nat_targets.fasta"
    if include_w71 and w71_pm_nat_path.exists():
        # Include net-new Track 2 ProtMamba UniRef50 targets (W71U50_*; the remaining 339 targets are already in AuxV26)
        NAT_POOLS.append(("W71NetNew", w71_pm_nat_path, "w71_netnew"))

    syn_records: List[Dict[str, Any]] = []
    wave_raw_counts: Dict[str, Tuple[int, int]] = {}
    for wname, wdir in ACTIVE_SYN_WAVES:
        raw_tot = valid_tot = 0
        for fp in sorted(wdir.glob("*.fasta")):
            cell = canonical_cell_name(fp.stem)
            cond = infer_conditioning(fp.stem)
            recs = parse_fasta(fp)
            for idx_in_file, (hdr, seq) in enumerate(recs):
                raw_tot += 1
                ok = is_valid_synthetic_seq(seq)
                if ok:
                    valid_tot += 1
                syn_records.append(
                    {
                        "wave": wname,
                        "file": fp.stem,
                        "cell": cell,
                        "cond": cond,
                        "stratum": extract_stratum(hdr),
                        "header": hdr,
                        "seq": seq,
                        "valid": ok,
                    }
                )
        wave_raw_counts[wname] = (raw_tot, valid_tot)

    legacy_records: List[Dict[str, Any]] = []
    for wname, wdir in LEGACY_WAVES:
        raw_tot = valid_tot = 0
        for fp in sorted(wdir.glob("*.fasta")):
            cell = canonical_cell_name(fp.stem)
            cond = infer_conditioning(fp.stem)
            for hdr, seq in parse_fasta(fp):
                raw_tot += 1
                ok = is_valid_synthetic_seq(seq)
                if ok:
                    valid_tot += 1
                legacy_records.append(
                    {"wave": wname, "file": fp.stem, "cell": cell, "cond": cond, "header": hdr, "seq": seq, "valid": ok}
                )
        wave_raw_counts[wname] = (raw_tot, valid_tot)

    nat_records: List[Dict[str, Any]] = []
    nat_raw_counts: Dict[str, Tuple[int, int]] = {}
    for pname, fp, hdr_filter in NAT_POOLS:
        raw_tot = valid_tot = 0
        for hdr, seq in parse_fasta(fp):
            if hdr_filter is not None and hdr_filter not in hdr:
                continue
            raw_tot += 1
            ok = is_valid_synthetic_seq(seq)
            if ok:
                valid_tot += 1
            nat_records.append(
                {
                    "pool": pname,
                    "stratum": extract_stratum(hdr),
                    "header": hdr,
                    "seq": seq,
                    "valid": ok,
                }
            )
        nat_raw_counts[pname] = (raw_tot, valid_tot)

    # Filter to valid sequences for main feature extraction
    syn_valid = [r for r in syn_records if r["valid"]]
    nat_valid = [r for r in nat_records if r["valid"]]
    print(f"   Active synthetics: {len(syn_records)} raw ({len(syn_valid)} valid)")
    print(f"   Active naturals  : {len(nat_records)} raw ({len(nat_valid)} valid)")
    print(f"   Legacy R1+Pilot  : {len(legacy_records)} raw")

    # =========================================================================
    # MODULE A: HYGIENE, DUPLICATES, CROSS-POOL COLLISIONS & 12-MER REUSE
    # =========================================================================
    print("[2/10] Running Module A: Hygiene, duplicates, collisions, 12-mer overlap...")
    P("\n" + "=" * 124)
    P("MODULE A: DATASET HYGIENE, QUALITY-GATE PASS RATES, DUPLICATES, CROSS-CLASS COLLISIONS & 12-MER REUSE")
    P("=" * 124)

    P("\nA1. Quality-gate (`is_valid_synthetic_seq`) pass rates & exact duplicates:")
    P(f"  {'Group':<16} | {'Raw N':>7} | {'Valid N':>7} | {'Pass%':>6} | {'Unique Seq':>10} | {'Intra-Dup':>9} | {'Unique Trim':>11}")
    P("  " + "-" * 84)
    for wname, _ in ACTIVE_SYN_WAVES + LEGACY_WAVES:
        raw_n, val_n = wave_raw_counts[wname]
        recs = [r for r in (syn_records if wname not in ("R1_legacy", "Pilot") else legacy_records) if r["wave"] == wname and r["valid"]]
        u_seq = len({r["seq"] for r in recs})
        u_trim = len({trim_seq(normalize_construct_seq(r["seq"])) for r in recs})
        P(f"  {wname:<16} | {raw_n:>7d} | {val_n:>7d} | {100*val_n/max(1,raw_n):>5.1f}% | {u_seq:>10d} | {val_n-u_seq:>9d} | {u_trim:>11d}")
    for pname, _, _ in NAT_POOLS:
        raw_n, val_n = nat_raw_counts[pname]
        recs = [r for r in nat_valid if r["pool"] == pname]
        u_seq = len({r["seq"] for r in recs})
        u_trim = len({trim_seq(normalize_construct_seq(r["seq"])) for r in recs})
        P(f"  {pname:<16} | {raw_n:>7d} | {val_n:>7d} | {100*val_n/max(1,raw_n):>5.1f}% | {u_seq:>10d} | {val_n-u_seq:>9d} | {u_trim:>11d}")

    # Cross-pool exact & trimmed duplicates
    syn_all_set = {r["seq"] for r in syn_valid}
    syn_trim_set = {trim_seq(normalize_construct_seq(r["seq"])) for r in syn_valid}
    nat_sets = {p: {r["seq"] for r in nat_valid if r["pool"] == p} for p, _, _ in NAT_POOLS}
    nat_trim_sets = {p: {trim_seq(normalize_construct_seq(r["seq"])) for r in nat_valid if r["pool"] == p} for p, _, _ in NAT_POOLS}
    nat_all_set = set().union(*nat_sets.values())
    nat_all_trim = set().union(*nat_trim_sets.values())

    syn_dup_total = len(syn_valid) - len(syn_all_set)
    nat_dup_across = sum(len(s) for s in nat_sets.values()) - len(nat_all_set)
    syn_nat_exact = len(syn_all_set & nat_all_set)
    syn_nat_trim = len(syn_trim_set & nat_all_trim)

    nat_pool_str = "/".join(p for p, _, _ in NAT_POOLS)
    P(f"\nA2. Cross-wave & Cross-class Exact/Trimmed Overlap (Active {wave_span_label} vs {nat_pool_str}):")
    P(f"  Total Active Syn valid={len(syn_valid)}, unique_raw={len(syn_all_set)} (total cross+intra dups={syn_dup_total}), unique_trim={len(syn_trim_set)}")
    P(f"  Total Active Nat valid={len(nat_valid)}, unique_raw={len(nat_all_set)} (cross-pool overlap={nat_dup_across}), unique_trim={len(nat_all_trim)}")
    overlap_parts = [
        f"Nat12k ∩ AuxV26 = {len(nat_sets['Nat12k'] & nat_sets['AuxV26'])}",
        f"Nat12k ∩ MatchedV3 = {len(nat_sets['Nat12k'] & nat_sets['MatchedV3'])}",
        f"AuxV26 ∩ MatchedV3 = {len(nat_sets['AuxV26'] & nat_sets['MatchedV3'])}",
    ]
    if "W71NetNew" in nat_sets:
        overlap_parts.extend([
            f"W71NetNew ∩ Nat12k = {len(nat_sets['W71NetNew'] & nat_sets['Nat12k'])}",
            f"W71NetNew ∩ AuxV26 = {len(nat_sets['W71NetNew'] & nat_sets['AuxV26'])}",
            f"W71NetNew ∩ MatchedV3 = {len(nat_sets['W71NetNew'] & nat_sets['MatchedV3'])}",
        ])
    P("  " + ", ".join(overlap_parts))
    P(f"  SYN ∩ NAT exact raw collisions = {syn_nat_exact}, exact trimmed collisions = {syn_nat_trim}")
    if syn_nat_trim > 0:
        coll = syn_trim_set & nat_all_trim
        by_wave = Counter(r["wave"] + ":" + r["cell"] for r in syn_valid if trim_seq(normalize_construct_seq(r["seq"])) in coll)
        P(f"    Collision breakdown (top 10): {by_wave.most_common(10)}")

    # Exact duplicate hotspots by cell
    cell_seq_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in syn_valid:
        cell_seq_counts[r["cell"]][r["seq"]] += 1
    dup_cells = [(c, sum(v - 1 for v in cnt.values() if v > 1), sum(cnt.values())) for c, cnt in cell_seq_counts.items()]
    dup_cells = sorted([x for x in dup_cells if x[1] > 0], key=lambda x: -x[1])
    P(f"  Synthetic cells with exact duplicates across {wave_span_label} ({len(dup_cells)} cells): " + ", ".join(f"{c}:{d}/{t}" for c, d, t in dup_cells[:12]))

    summary["hygiene"] = {
        "syn_raw_total": len(syn_records),
        "syn_valid_total": len(syn_valid),
        "syn_unique_raw": len(syn_all_set),
        "syn_unique_trim": len(syn_trim_set),
        "syn_dups_total": syn_dup_total,
        "nat_raw_total": len(nat_records),
        "nat_valid_total": len(nat_valid),
        "nat_unique_raw": len(nat_all_set),
        "nat_unique_trim": len(nat_all_trim),
        "nat_cross_pool_overlap": nat_dup_across,
        "syn_nat_exact_collisions": syn_nat_exact,
        "syn_nat_trim_collisions": syn_nat_trim,
        "wave_counts": {w: {"raw": r, "valid": v} for w, (r, v) in wave_raw_counts.items()},
        "nat_pool_counts": {p: {"raw": r, "valid": v} for p, (r, v) in nat_raw_counts.items()},
    }

    # 12-mer exact substring reuse check (sampled / full on unique trimmed seqs)
    print("   Scanning exact 12-mer sharing (syn-syn template/motif collapse & syn-nat hits)...")
    k12_syn_owners: Dict[str, int] = Counter()
    k12_nat_set: set[str] = set()
    for s in nat_all_trim:
        for j in range(0, len(s) - 11, 3):  # stride 3 covers every 14-mer and samples 12-mers cleanly
            k12_nat_set.add(s[j : j + 12])
    syn_hit_nat12 = 0
    syn_hit_nat12_by_cond = Counter()
    syn_tot_by_cond = Counter()
    # Check 12-mer collisions within synthetics (by sampling stride 4)
    k12_syn_seen: Dict[str, int] = defaultdict(int)
    for r in syn_valid:
        st = trim_seq(normalize_construct_seq(r["seq"]))
        syn_tot_by_cond[r["cond"]] += 1
        seen_local = set()
        hit_n = False
        for j in range(0, len(st) - 11, 3):
            km = st[j : j + 12]
            if not hit_n and km in k12_nat_set:
                hit_n = True
            if km not in seen_local:
                seen_local.add(km)
                k12_syn_seen[km] += 1
        if hit_n:
            syn_hit_nat12 += 1
            syn_hit_nat12_by_cond[r["cond"]] += 1

    # Count how many synthetics share a 12-mer with >=5 or >=20 OTHER synthetics!
    hot_k12_5 = {km for km, c in k12_syn_seen.items() if c >= 5}
    hot_k12_20 = {km for km, c in k12_syn_seen.items() if c >= 20}
    hot_k12_100 = {km for km, c in k12_syn_seen.items() if c >= 100}
    syn_in_hot20_by_cell = Counter()
    syn_tot_by_cell = Counter()
    for r in syn_valid:
        st = trim_seq(normalize_construct_seq(r["seq"]))
        syn_tot_by_cell[r["cell"]] += 1
        for j in range(0, len(st) - 11, 3):
            if st[j : j + 12] in hot_k12_20:
                syn_in_hot20_by_cell[r["cell"]] += 1
                break

    # Compare with natural 12-mer reuse rate (Nat12k + AuxV26)
    k12_nat_freq: Dict[str, int] = defaultdict(int)
    nat_unique_list = list(nat_all_trim)
    for st in nat_unique_list:
        seen_local = set()
        for j in range(0, len(st) - 11, 3):
            km = st[j : j + 12]
            if km not in seen_local:
                seen_local.add(km)
                k12_nat_freq[km] += 1
    nat_hot_k12_20 = {km for km, c in k12_nat_freq.items() if c >= 20}
    nat_in_hot20 = sum(1 for st in nat_unique_list if any(st[j : j + 12] in nat_hot_k12_20 for j in range(0, len(st) - 11, 3)))

    top_syn_k12 = sorted(k12_syn_seen.items(), key=lambda x: -x[1])[:12]
    top_nat_k12 = sorted(k12_nat_freq.items(), key=lambda x: -x[1])[:8]
    P(f"\nA3. Exact 12-mer Substring Reuse Inside Trimmed Interior (Template/Motif Collapse Audit):")
    P(f"  Synthetics sharing an exact 12-mer with ANY active natural: {syn_hit_nat12}/{len(syn_valid)} ({100*syn_hit_nat12/len(syn_valid):.2f}%)")
    for cond, tot in sorted(syn_tot_by_cond.items()):
        h = syn_hit_nat12_by_cond[cond]
        P(f"    cond={cond:<10}: {h:>5d}/{tot:>5d} ({100*h/tot:>5.2f}%)")
    P(f"  12-mers appearing in >=20 sequences: Syn={len(hot_k12_20)} (>=100: {len(hot_k12_100)}) vs Nat={len(nat_hot_k12_20)}")
    syn_hot20_tot = sum(syn_in_hot20_by_cell.values())
    P(f"  Sequences containing a >=20-count 12-mer: Syn={syn_hot20_tot}/{len(syn_valid)} ({100*syn_hot20_tot/len(syn_valid):.2f}%) vs Nat={nat_in_hot20}/{len(nat_unique_list)} ({100*nat_in_hot20/len(nat_unique_list):.2f}%)")
    P(f"  Top repeated Syn 12-mers: " + ", ".join(f"{k}({v})" for k, v in top_syn_k12))
    P(f"  Top repeated Nat 12-mers: " + ", ".join(f"{k}({v})" for k, v in top_nat_k12))
    top_hot_cells = sorted([(c, syn_in_hot20_by_cell[c], syn_tot_by_cell[c], 100 * syn_in_hot20_by_cell[c] / syn_tot_by_cell[c]) for c in syn_in_hot20_by_cell], key=lambda x: -x[3])
    P(f"  Cells with highest >=20-count 12-mer sharing: " + ", ".join(f"{c}:{p:.1f}%({h}/{t})" for c, h, t, p in top_hot_cells[:10]))

    # =========================================================================
    # EXTRACT FULL FEATURE MATRICES (PARALLEL ON 8 CPUs)
    # =========================================================================
    print(f"[3/10] Extracting 102 rich biophysical/positional/motif features + 400 dipeptides across all {(len(syn_valid)+len(nat_valid))/1000:.1f}k sequences...")
    t_ex = time.time()
    syn_seqs = [r["seq"] for r in syn_valid]
    nat_seqs = [r["seq"] for r in nat_valid]
    X_syn, D_syn, posN_syn, posC_syn, gap_syn_sum, tag_trim_syn, strip_syn = extract_features_parallel(syn_seqs)
    X_nat, D_nat, posN_nat, posC_nat, gap_nat_sum, tag_trim_nat, strip_nat = extract_features_parallel(nat_seqs)
    print(f"   Feature extraction done in {time.time() - t_ex:.1f}s.")

    # Index arrays for slicing
    syn_waves = np.array([r["wave"] for r in syn_valid])
    syn_cells = np.array([r["cell"] for r in syn_valid])
    syn_conds = np.array([r["cond"] for r in syn_valid])
    syn_strata = np.array([r["stratum"] for r in syn_valid])
    nat_pools = np.array([r["pool"] for r in nat_valid])
    nat_strata = np.array([r["stratum"] for r in nat_valid])

    m_nat12k = nat_pools == "Nat12k"
    m_aux26 = nat_pools == "AuxV26"
    m_matv3 = nat_pools == "MatchedV3"
    m_w71nn = nat_pools == "W71NetNew"

    # A4. Construct normalizer trigger rates & unstripped interior tags/scars
    P(f"\nA4. `construct_normalizer` Trigger Rates & Unstripped Tag/Linker Motifs Inside Trimmed Interior `seq[10:-5]`:")
    syn_stripped = (X_syn[:, 22] > 0) | (X_syn[:, 23] > 0)
    nat_stripped = (X_nat[:, 22] > 0) | (X_nat[:, 23] > 0)
    P(f"  construct_normalizer triggered: Syn={100*np.mean(syn_stripped):.3f}% ({int(np.sum(syn_stripped))}/{len(X_syn)}) vs Nat={100*np.mean(nat_stripped):.3f}% ({int(np.sum(nat_stripped))}/{len(X_nat)})")
    nat_strip_parts = [f"{p}={100*np.mean(nat_stripped[nat_pools==p]):.3f}%" for p, _, _ in NAT_POOLS]
    P("    By Nat pool: " + ", ".join(nat_strip_parts))
    P(f"    By Syn wave: " + ", ".join(f"{w}={100*np.mean(syn_stripped[syn_waves==w]):.2f}%" for w, _ in ACTIVE_SYN_WAVES))
    P(f"    Top stripped tags (Syn): {sorted(strip_syn.items(), key=lambda x:-x[1])[:8]}")
    P(f"    Top stripped tags (Nat): {sorted(strip_nat.items(), key=lambda x:-x[1])[:8]}")
    P(f"  Unstripped tag/scar/linker motifs INSIDE `seq[10:-5]`:")
    P(f"    {'Motif':<18} | {'Syn %':>8} | {'Nat12k %':>9} | {'AuxV26 %':>9} | {'Syn/Nat12k':>10}")
    P("    " + "-" * 64)
    # Count exact motifs per pool quickly for Nat12k vs AuxV26 vs Syn
    nat12k_trim = [trim_seq(normalize_construct_seq(s)) for s in np.array(nat_seqs)[m_nat12k]]
    aux26_trim = [trim_seq(normalize_construct_seq(s)) for s in np.array(nat_seqs)[m_aux26]]
    for tname, pat in TAG_SCAR_REGEXES:
        sc = tag_trim_syn.get(tname, 0)
        sp = 100.0 * sc / len(syn_valid)
        n12c = sum(1 for s in nat12k_trim if pat.search(s))
        a26c = sum(1 for s in aux26_trim if pat.search(s))
        n12p = 100.0 * n12c / len(nat12k_trim)
        a26p = 100.0 * a26c / len(aux26_trim)
        if sp >= 0.05 or n12p >= 0.05:
            ratio = (sp + 1e-4) / (n12p + 1e-4)
            P(f"    {tname:<18} | {sp:>7.3f}% | {n12p:>8.3f}% | {a26p:>8.3f}% | {ratio:>9.2f}x")

    # A5. Per-Cell Active Synthetic Counts (Before W2–W7 vs After W2–W7.1)
    P(f"\nA5. Per-Cell Active Synthetic Counts Across All {len(set(syn_cells))} Canonical Cells ({'Before W2–W7 vs After W2–W7.1' if include_w71 else 'W2–W7'}):")
    P(f"  {'Cell':<26} | {'Cond':<9} | {'W2-W7':>7} | {'W7.1':>6} | {'Total':>7} | {'Gain':>8}")
    P("  " + "-" * 78)
    per_cell_counts_summary: List[Dict[str, Any]] = []
    cond_order = {"structure": 0, "homolog": 1, "ec_tag": 2, "uncond": 3}
    all_canon_cells = sorted(
        set(syn_cells),
        key=lambda c: (cond_order.get(syn_conds[syn_cells == c][0], 9), c.lower()),
    )
    for c in all_canon_cells:
        mc = syn_cells == c
        c_cond = str(syn_conds[mc][0])
        n_tot = int(np.sum(mc))
        n_w71 = int(np.sum(mc & (syn_waves == "W7.1")))
        n_pre = n_tot - n_w71
        gain_str = f"+{100.0 * n_w71 / n_pre:.1f}%" if (n_w71 > 0 and n_pre > 0) else ("NEW" if n_w71 > 0 else "—")
        P(f"  {c:<26} | {c_cond:<9} | {n_pre:>7d} | {n_w71:>6d} | {n_tot:>7d} | {gain_str:>8}")
        per_cell_counts_summary.append({
            "cell": c,
            "cond": c_cond,
            "n_w2_w7": n_pre,
            "n_w71": n_w71,
            "n_total": n_tot,
            "gain_pct": round(100.0 * n_w71 / n_pre, 2) if n_pre > 0 else None,
        })
    n_lt1000_pre = sum(1 for r in per_cell_counts_summary if r["n_w2_w7"] < 1000)
    n_lt1000_post = sum(1 for r in per_cell_counts_summary if r["n_total"] < 1000)
    n_lt1200_post = [r["cell"] + f"({r['n_total']})" for r in per_cell_counts_summary if r["n_total"] < 1200]
    P(f"  Cells <1,000 seqs: {n_lt1000_pre} (W2–W7) -> {n_lt1000_post} ({wave_span_label}); Cells <1,200 now: {', '.join(n_lt1200_post) if n_lt1200_post else 'None'}")
    summary["per_cell_counts"] = per_cell_counts_summary

    # A6. Structure-Cell Stratum Coverage (Before vs. After Wave 7.1)
    P(f"\nA6. Structure-Cell Stratum Coverage (Pre-W7 R2–W6 vs W7 Matched vs W7.1 Matched vs Combined W7+W7.1):")
    STRATA_4 = ["DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains", "Pre2021_InDist"]
    struct_cells = sorted({c for c in set(syn_cells) if syn_conds[syn_cells == c][0] == "structure"})
    P(f"  {'Cell / Slice':<26} | {'R2-W6':>6} | {'Dark':>5} | {'Post':>5} | {'ExDom':>5} | {'Pre21':>5} | {'Matched':>7} | {'AllTot':>6}")
    P("  " + "-" * 86)
    struct_stratum_summary: Dict[str, Any] = {"by_cell": {}, "totals": {}}
    for c in struct_cells:
        mc = syn_cells == c
        m_pre7 = mc & (~np.isin(syn_waves, ["W7", "W7.1"]))
        m_w7 = mc & (syn_waves == "W7")
        m_w71 = mc & (syn_waves == "W7.1")
        m_comb = m_w7 | m_w71
        pre7_n = int(np.sum(m_pre7))
        w7_st = {st: int(np.sum(m_w7 & (syn_strata == st))) for st in STRATA_4}
        w71_st = {st: int(np.sum(m_w71 & (syn_strata == st))) for st in STRATA_4}
        comb_st = {st: w7_st[st] + w71_st[st] for st in STRATA_4}
        P(f"  {c + ' (W7 only)':<26} | {pre7_n:>6d} | {w7_st['DarkMatter_Metagenomic']:>5d} | {w7_st['Post2021_Temporal']:>5d} | {w7_st['Excised_Domains']:>5d} | {w7_st['Pre2021_InDist']:>5d} | {sum(w7_st.values()):>7d} | {pre7_n+sum(w7_st.values()):>6d}")
        if include_w71:
            P(f"  {c + ' (+W7.1)':<26} | {'':>6} | {w71_st['DarkMatter_Metagenomic']:>+5d} | {w71_st['Post2021_Temporal']:>+5d} | {w71_st['Excised_Domains']:>+5d} | {w71_st['Pre2021_InDist']:>+5d} | {sum(w71_st.values()):>+7d} |")
            P(f"  {c + ' (W7+W7.1)':<26} | {pre7_n:>6d} | {comb_st['DarkMatter_Metagenomic']:>5d} | {comb_st['Post2021_Temporal']:>5d} | {comb_st['Excised_Domains']:>5d} | {comb_st['Pre2021_InDist']:>5d} | {sum(comb_st.values()):>7d} | {pre7_n+sum(comb_st.values()):>6d}")
        struct_stratum_summary["by_cell"][c] = {
            "pre_w7_r2_w6": pre7_n,
            "w7": w7_st,
            "w71": w71_st,
            "w7_plus_w71": comb_st,
            "total_w2_w7": pre7_n + sum(w7_st.values()),
            "total_w2_w71": pre7_n + sum(comb_st.values()),
        }
    m_st_all = syn_conds == "structure"
    pre7_tot = int(np.sum(m_st_all & (~np.isin(syn_waves, ["W7", "W7.1"]))))
    w7_tot = {st: int(np.sum(m_st_all & (syn_waves == "W7") & (syn_strata == st))) for st in STRATA_4}
    w71_tot = {st: int(np.sum(m_st_all & (syn_waves == "W7.1") & (syn_strata == st))) for st in STRATA_4}
    comb_tot = {st: w7_tot[st] + w71_tot[st] for st in STRATA_4}
    P("  " + "-" * 86)
    P(f"  {'TOTAL STRUCT (W7 only)':<26} | {pre7_tot:>6d} | {w7_tot['DarkMatter_Metagenomic']:>5d} | {w7_tot['Post2021_Temporal']:>5d} | {w7_tot['Excised_Domains']:>5d} | {w7_tot['Pre2021_InDist']:>5d} | {sum(w7_tot.values()):>7d} | {pre7_tot+sum(w7_tot.values()):>6d}")
    if include_w71:
        P(f"  {'TOTAL STRUCT (+W7.1)':<26} | {'':>6} | {w71_tot['DarkMatter_Metagenomic']:>+5d} | {w71_tot['Post2021_Temporal']:>+5d} | {w71_tot['Excised_Domains']:>+5d} | {w71_tot['Pre2021_InDist']:>+5d} | {sum(w71_tot.values()):>+7d} |")
        P(f"  {'TOTAL STRUCT (W7+W7.1)':<26} | {pre7_tot:>6d} | {comb_tot['DarkMatter_Metagenomic']:>5d} | {comb_tot['Post2021_Temporal']:>5d} | {comb_tot['Excised_Domains']:>5d} | {comb_tot['Pre2021_InDist']:>5d} | {sum(comb_tot.values()):>7d} | {pre7_tot+sum(comb_tot.values()):>6d}")
        w7_sum = max(1, sum(w7_tot.values()))
        comb_sum = max(1, sum(comb_tot.values()))
        P(
            "  Matched Structure Stratum Share: "
            + " | ".join(
                f"{st.split('_')[0]}: {100*w7_tot[st]/w7_sum:.1f}%->{100*comb_tot[st]/comb_sum:.1f}%"
                for st in STRATA_4
            )
        )
    struct_stratum_summary["totals"] = {
        "pre_w7_r2_w6": pre7_tot,
        "w7": w7_tot,
        "w71": w71_tot,
        "w7_plus_w71": comb_tot,
        "total_w2_w7": pre7_tot + sum(w7_tot.values()),
        "total_w2_w71": pre7_tot + sum(comb_tot.values()),
    }
    summary["structure_stratum_coverage"] = struct_stratum_summary

    # =========================================================================
    # MODULE B: LENGTH DISTRIBUTION, QUANTIZATION & CAPS
    # =========================================================================
    print("[4/10] Running Module B: Length distribution, quantization, caps, discrete length AUROC...")
    P("\n" + "=" * 124)
    P("MODULE B: LENGTH DISTRIBUTION, QUANTIZATION, HARD CAPS & DISCRETE-LENGTH SHORTCUTS")
    P("=" * 124)

    nat12k_len = X_nat[m_nat12k, 20]
    aux26_len = X_nat[m_aux26, 20]

    def len_metrics(lens: np.ndarray, is_nat12k: bool = False) -> Dict[str, Any]:
        ks12 = float(ks_2samp(lens, nat12k_len).statistic)
        ks26 = float(ks_2samp(lens, aux26_len).statistic)
        c_l = np.bincount(np.clip(lens.astype(int), 0, 505), minlength=506).astype(np.float64)
        p_l = c_l / c_l.sum()
        c_n = np.bincount(np.clip(nat12k_len.astype(int), 0, 505), minlength=506).astype(np.float64)
        p_n = c_n / c_n.sum()
        tvd = 0.5 * float(np.sum(np.abs(p_l - p_n)))
        max_p = float(np.max(p_l))
        max_bin = int(np.argmax(p_l))
        f50 = 100.0 * float(np.mean(lens == 50))
        f500 = 100.0 * float(np.mean(lens == 500))
        fm10 = 100.0 * float(np.mean((lens % 10) == 0))
        au_l = 0.500 if is_nat12k else discrete_length_auroc(lens, nat12k_len)
        return {
            "n": int(len(lens)),
            "median": round(float(np.median(lens)), 1),
            "q25": round(float(np.quantile(lens, 0.25)), 1),
            "q75": round(float(np.quantile(lens, 0.75)), 1),
            "ks12k": round(ks12, 4),
            "ks_aux": round(ks26, 4),
            "tvd12k": round(tvd, 4),
            "len_auroc": round(au_l, 4),
            "pct_eq50": round(f50, 2),
            "pct_eq500": round(f500, 2),
            "pct_mod10": round(fm10, 2),
            "spike_pct": round(100.0 * max_p, 2),
            "spike_len": max_bin,
        }

    def fmt_len_row(label: str, m: Dict[str, Any]) -> str:
        return (
            f"  {label:<24} | {m['n']:>6d} | {m['median']:>5.0f} ({m['q25']:>3.0f}-{m['q75']:>3.0f}) | "
            f"{m['ks12k']:>5.3f} | {m['ks_aux']:>5.3f} | {m['tvd12k']:>5.3f} | {m['len_auroc']:>5.3f} | "
            f"{m['pct_eq50']:>4.1f}%/{m['pct_eq500']:>4.1f}% | {m['pct_mod10']:>4.1f}% | {m['spike_pct']:>4.1f}%@{m['spike_len']}"
        )

    def len_row(label: str, lens: np.ndarray) -> str:
        return fmt_len_row(label, len_metrics(lens, is_nat12k=(label == "Nat12k")))

    P(f"  {'Group':<24} | {'N':>6} | {'Med (IQR)':>14} | {'KS12k':>5} | {'KSAux':>5} | {'TVD12':>5} | {'L-AUC':>5} | {'=50/=500':>11} | {'%10==0':>5} | {'MaxSpike':>10}")
    P("  " + "-" * 116)
    mod_b_groups: Dict[str, Any] = {}
    for g_label, g_lens in (
        [("Nat12k (All 4 strata)", nat12k_len)]
        + [(f"  Nat12k:{st[:16]}", X_nat[m_nat12k & (nat_strata == st), 20]) for st in sorted(set(nat_strata[m_nat12k]))]
        + [("AuxV26 (All 4 strata)", aux26_len), ("MatchedV3", X_nat[m_matv3, 20])]
        + ([("W71NetNew (ProtMamba)", X_nat[m_w71nn, 20])] if np.any(m_w71nn) else [])
    ):
        gm = len_metrics(g_lens)
        mod_b_groups[g_label.strip()] = gm
        P(fmt_len_row(g_label, gm))
    P("  " + "-" * 116)
    all_syn_m = len_metrics(X_syn[:, 20])
    mod_b_groups[f"ALL ACTIVE SYN ({wave_span_short})"] = all_syn_m
    P(fmt_len_row(f"ALL ACTIVE SYN ({wave_span_short})", all_syn_m))
    for w, _ in ACTIVE_SYN_WAVES:
        wm = len_metrics(X_syn[syn_waves == w, 20])
        mod_b_groups[f"Wave {w}"] = wm
        P(fmt_len_row(f"  Wave {w}", wm))
    P("  " + "-" * 116)
    for cond in sorted(set(syn_conds)):
        cm = len_metrics(X_syn[syn_conds == cond, 20])
        mod_b_groups[f"Cond {cond}"] = cm
        P(fmt_len_row(f"  Cond {cond}", cm))
    summary["length_by_group"] = mod_b_groups

    # Flag worst per-cell length confounders (all 31 cells sorted by L-AUC)
    P(f"\nB2. Per-Cell Length Confounder Ranking (All {len(set(syn_cells))} Canonical Cells, sorted by Discrete Length AUROC vs Nat12k):")
    cell_len_stats = []
    for c in sorted(set(syn_cells)):
        cl = X_syn[syn_cells == c, 20]
        if len(cl) < 50:
            continue
        cm = len_metrics(cl)
        cell_len_stats.append((cm["len_auroc"], cm["ks12k"], c, cm))
    cell_len_stats.sort(key=lambda x: (-x[0], -x[1]))
    for au_l, ks12, c, cm in cell_len_stats:
        P(
            f"  {c:<26} N={cm['n']:>5d} | L-AUC={au_l:.3f} | KS={ks12:.3f} | TVD={cm['tvd12k']:.3f} | "
            f"med={cm['median']:>5.1f} ({cm['q25']:>3.0f}-{cm['q75']:>3.0f}) | spike={cm['spike_pct']:>4.1f}%@{cm['spike_len']} | "
            f"=50:{cm['pct_eq50']:>4.1f}% =500:{cm['pct_eq500']:>4.1f}%"
        )
    summary["length_hotspots"] = [
        {"cell": c, **cm}
        for _, _, c, cm in cell_len_stats
    ]

    # B3. Q(L)-Balanced ProtMamba Manifest Audit (w7_protmamba_ql_keep_manifest.tsv)
    pm_manifest_path = ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv"
    if pm_manifest_path.exists():
        keep_shas_pm = set()
        drop_shas_pm = set()
        with open(pm_manifest_path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if int(row["keep_ql_balanced"]) == 1:
                    keep_shas_pm.add(row["syn_seq_sha256"])
                else:
                    drop_shas_pm.add(row["syn_seq_sha256"])
        m_pm = syn_cells == "protmamba_qlfix"
        m_pm_w7 = m_pm & (syn_waves == "W7")
        m_pm_w71 = m_pm & (syn_waves == "W7.1")
        m_pm_pre7 = m_pm & (~np.isin(syn_waves, ["W7", "W7.1"]))
        pm_w7_keep_mask = np.zeros(len(syn_valid), dtype=bool)
        for idx_i in np.where(m_pm_w7)[0]:
            if seq_sha256(syn_valid[idx_i]["seq"]) in keep_shas_pm:
                pm_w7_keep_mask[idx_i] = True
        P(f"\nB3. `Q(L)`-Balanced ProtMamba Length Audit (`w7_protmamba_ql_keep_manifest.tsv`: keep={len(keep_shas_pm)}, drop={len(drop_shas_pm)}):")
        P(f"  {'ProtMamba Slice':<24} | {'N':>6} | {'Med (IQR)':>14} | {'KS12k':>5} | {'KSAux':>5} | {'TVD12':>5} | {'L-AUC':>5} | {'=50/=500':>11} | {'%10==0':>5} | {'MaxSpike':>10}")
        P("  " + "-" * 116)
        pm_slices = [
            ("PM W2-W7 (raw)", m_pm & (syn_waves != "W7.1")),
            ("PM W7 (raw)", m_pm_w7),
            ("PM W7 (manifest keep=1)", pm_w7_keep_mask),
        ]
        if include_w71:
            pm_slices.extend([
                ("PM W7.1 (all)", m_pm_w71),
                ("PM W7(keep)+W7.1", pm_w7_keep_mask | m_pm_w71),
                ("PM W2-W7.1 (raw)", m_pm),
                ("PM W2-W7.1 (manifest)", m_pm_pre7 | pm_w7_keep_mask | m_pm_w71),
            ])
        pm_audit_summary: Dict[str, Any] = {
            "manifest_keep_count": len(keep_shas_pm),
            "manifest_drop_count": len(drop_shas_pm),
            "slices": {},
        }
        for sl_lbl, sl_m in pm_slices:
            sm = len_metrics(X_syn[sl_m, 20])
            pm_audit_summary["slices"][sl_lbl] = sm
            P(fmt_len_row(sl_lbl, sm))
        summary["protmamba_ql_manifest_audit"] = pm_audit_summary

    # B4. Targeted W7.1 Length-Fix Before vs After Comparison
    if include_w71:
        P("\nB4. Before (W2–W7) vs After (W2–W7.1) Length Confounder Comparison for All 17 Wave-7.1 Updated Cells:")
        P(f"  {'Cell':<26} | {'Pre N':>5} -> {'PostN':>5} | {'PreMed':>6}->{'PostMd':>6} | {'PreKS':>5}->{'PstKS':>5} | {'PreLAUC':>7}->{'PstLAUC':>7} | {'PreSpk':>10} -> {'PstSpk':>10}")
        P("  " + "-" * 114)
        w71_cells_updated = sorted({r["cell"] for r in syn_valid if r["wave"] == "W7.1"})
        len_before_after: List[Dict[str, Any]] = []
        for c in w71_cells_updated:
            m_pre = (syn_cells == c) & (syn_waves != "W7.1")
            m_post = syn_cells == c
            mp = len_metrics(X_syn[m_pre, 20])
            mq = len_metrics(X_syn[m_post, 20])
            len_before_after.append({"cell": c, "before_w2_w7": mp, "after_w2_w71": mq})
            P(
                f"  {c:<26} | {mp['n']:>5d} -> {mq['n']:>5d} | {mp['median']:>6.1f}->{mq['median']:>6.1f} | "
                f"{mp['ks12k']:>5.3f}->{mq['ks12k']:>5.3f} | {mp['len_auroc']:>7.3f}->{mq['len_auroc']:>7.3f} | "
                f"{mp['spike_pct']:>4.1f}%@{mp['spike_len']:<3d} -> {mq['spike_pct']:>4.1f}%@{mq['spike_len']:<3d}"
            )
        summary["w71_length_before_after"] = len_before_after

    # =========================================================================
    # MODULE C: POSITIONAL & TERMINAL CONFOUNDERS (BEYOND N-10 / C-5!)
    # =========================================================================
    print("[5/10] Running Module C: Positional & terminal confounders (pos 0..29, -30..-1)...")
    P("\n" + "=" * 124)
    P("MODULE C: POSITIONAL & TERMINAL CONFOUNDERS (TRIMMED-AWAY N0..9/C-5..-1 vs SURVIVING N10..29/C-30..-6!)")
    P("=" * 124)

    # Recompute Nat12k-only positional counts for clean comparison
    _, _, posN_n12, posC_n12, _, _, _ = extract_features_parallel([s for s, m in zip(nat_seqs, m_nat12k) if m])
    # Also compute interior baseline AA counts for JSD reference
    int_nat12_f = np.mean(X_nat[m_nat12k, :20], axis=0)
    int_syn_f = np.mean(X_syn[:, :20], axis=0)
    int_jsd = jsd_bits_from_counts(int_syn_f * 1e6, int_nat12_f * 1e6)

    P(f"  Interior global AA JSD(ActiveSyn || Nat12k) = {int_jsd:.5f} bits")
    P(f"\n  N-terminus position-by-position JSD(Syn || Nat12k) [TRIM_N=10 cutline marked with '--- TRIM ---']:")
    pos_n_jsds = []
    for p in range(30):
        js = jsd_bits_from_counts(posN_syn[p], posN_n12[p])
        pos_n_jsds.append(js)
        ps = posN_syn[p] / max(1, posN_syn[p].sum())
        pn = posN_n12[p] / max(1, posN_n12[p].sum())
        diff = ps - pn
        top_pos = np.argsort(-diff)[:2]
        top_neg = np.argsort(diff)[:2]
        tag = "TRIMMED" if p < TRIM_N else "VISIBLE"
        if p == TRIM_N:
            P("  ------------------------- TRIM_N = 10 CUTLINE (EVERYTHING BELOW IS VISIBLE TO DETECTOR!) -------------------------")
        if p < 25:
            P(
                f"    N+{p:<2d} [{tag}] | JSD={js:.5f} ({js/max(1e-6,int_jsd):>5.1f}x int) | "
                f"Syn+: {AA_LIST[top_pos[0]]}({100*diff[top_pos[0]]:>+5.2f}pp) {AA_LIST[top_pos[1]]}({100*diff[top_pos[1]]:>+5.2f}pp) | "
                f"Nat+: {AA_LIST[top_neg[0]]}({100*diff[top_neg[0]]:>+5.2f}pp) {AA_LIST[top_neg[1]]}({100*diff[top_neg[1]]:>+5.2f}pp)"
            )

    P(f"\n  C-terminus position-by-position JSD(Syn || Nat12k) [TRIM_C=5 cutline marked]:")
    pos_c_jsds = []
    for idx_c in range(30):
        rel = idx_c - 30  # -30 .. -1
        js = jsd_bits_from_counts(posC_syn[idx_c], posC_n12[idx_c])
        pos_c_jsds.append(js)
        ps = posC_syn[idx_c] / max(1, posC_syn[idx_c].sum())
        pn = posC_n12[idx_c] / max(1, posC_n12[idx_c].sum())
        diff = ps - pn
        top_pos = np.argsort(-diff)[:2]
        top_neg = np.argsort(diff)[:2]
        tag = "VISIBLE" if rel < -TRIM_C else "TRIMMED"
        if rel == -TRIM_C:
            P("  ------------------------- TRIM_C = 5 CUTLINE (EVERYTHING ABOVE IS VISIBLE TO DETECTOR!) -------------------------")
        if rel >= -18:
            P(
                f"    C{rel:<3d} [{tag}] | JSD={js:.5f} ({js/max(1e-6,int_jsd):>5.1f}x int) | "
                f"Syn+: {AA_LIST[top_pos[0]]}({100*diff[top_pos[0]]:>+5.2f}pp) {AA_LIST[top_pos[1]]}({100*diff[top_pos[1]]:>+5.2f}pp) | "
                f"Nat+: {AA_LIST[top_neg[0]]}({100*diff[top_neg[0]]:>+5.2f}pp) {AA_LIST[top_neg[1]]}({100*diff[top_neg[1]]:>+5.2f}pp)"
            )

    summary["pos_n_jsd"] = [round(x, 6) for x in pos_n_jsds]
    summary["pos_c_jsd"] = [round(x, 6) for x in pos_c_jsds]
    summary["int_aa_jsd"] = round(int_jsd, 6)

    # Check Met1 rate across waves and natural strata (raw, before trimming)
    P("\n  Raw Met1 (`starts with M`) & Surviving Near-Terminal Signal Peptide / Charge Dipole (inside `seq[10:-5]`):")
    for label, mask_is_syn, mask in [
        ("Nat12k (All)", False, m_nat12k),
        ("  Nat12k:Pre2021_InDist", False, m_nat12k & (nat_strata == "Pre2021_InDist")),
        ("  Nat12k:Post2021_Temp", False, m_nat12k & (nat_strata == "Post2021_Temporal")),
        ("  Nat12k:DarkMatter", False, m_nat12k & (nat_strata == "DarkMatter_Metagenomic")),
        ("  Nat12k:Excised_Domains", False, m_nat12k & (nat_strata == "Excised_Domains")),
        ("AuxV26 (All)", False, m_aux26),
        ("MatchedV3 (All)", False, m_matv3),
        ("ALL ACTIVE SYN", True, np.ones(len(X_syn), dtype=bool)),
        ("  Syn:uncond", True, syn_conds == "uncond"),
        ("  Syn:structure", True, syn_conds == "structure"),
        ("  Syn:homolog", True, syn_conds == "homolog"),
        ("  Syn:ec_tag", True, syn_conds == "ec_tag"),
        ("  Syn:Wave7", True, syn_waves == "W7"),
    ] + ([("  Syn:Wave7.1", True, syn_waves == "W7.1")] if include_w71 else []):
        arr = X_syn[mask] if mask_is_syn else X_nat[mask]
        P(
            f"    {label:<24} | Met1={100*np.mean(arr[:,86]):>5.1f}% | "
            f"nt15_KD_diff={np.mean(arr[:,78]):>+6.3f} | nt15_ALVF_diff={100*np.mean(arr[:,79]):>+5.2f}pp | "
            f"nt15_chg_diff={np.mean(arr[:,80]):>+6.3f} | ct15_chg_diff={np.mean(arr[:,82]):>+6.3f} | "
            f"NC_KD={np.mean(arr[:,83]):>+6.3f} | NC_chg={np.mean(arr[:,84]):>+6.3f}"
        )

    # =========================================================================
    # MODULE D, E, F, G: COMPLETE FEATURE-BY-FEATURE CONFOUNDER SCAN (TRIMMED!)
    # =========================================================================
    print("[6/10] Running Modules D-G: 1-mer, variance collapse, covariance/GC, biophysics, repeats, motifs...")
    P("\n" + "=" * 124)
    P("MODULES D, E, F, G: COMPLETE TRIMMED-INTERIOR (`seq[10:-5]`) CONFOUNDER RANKING (ALL ACTIVE SYN vs NAT12K)")
    P("=" * 124)

    # Build a cell-balanced synthetic index set so large waves don't swamp small cells in global effect sizes
    rng = np.random.RandomState(SEED)
    syn_bal_idx_list = []
    for c in sorted(set(syn_cells)):
        idx_c = np.where(syn_cells == c)[0]
        take = min(500, len(idx_c))
        syn_bal_idx_list.append(rng.choice(idx_c, take, replace=False))
    syn_bal_idx = np.concatenate(syn_bal_idx_list)

    X_syn_bal = X_syn[syn_bal_idx]
    X_nat12 = X_nat[m_nat12k]
    X_aux26 = X_nat[m_aux26]

    feat_rows = []
    for fi, fname in enumerate(SCALAR_FEAT_NAMES):
        sv = X_syn_bal[:, fi]
        nv = X_nat12[:, fi]
        av = X_aux26[:, fi]
        # Special handling for cys_even_ge2 (only where cys_count >= 2)
        if fname == "cys_even_ge2":
            sv_e = sv[X_syn_bal[:, 37] >= 2]
            nv_e = nv[X_nat12[:, 37] >= 2]
            av_e = av[X_aux26[:, 37] >= 2]
            au = single_feat_auroc(sv_e, nv_e)
            d = cohens_d(sv_e, nv_e)
            ks = ks_2samp(sv_e, nv_e).statistic
            s_mu, s_sd = float(np.mean(sv_e)), float(np.std(sv_e))
            n_mu, n_sd = float(np.mean(nv_e)), float(np.std(nv_e))
            a_mu = float(np.mean(av_e))
        else:
            au = single_feat_auroc(sv, nv)
            d = cohens_d(sv, nv)
            ks = ks_2samp(sv, nv).statistic
            s_mu, s_sd = float(np.mean(sv)), float(np.std(sv))
            n_mu, n_sd = float(np.mean(nv)), float(np.std(nv))
            a_mu = float(np.mean(av))
        sd_ratio = s_sd / max(1e-9, n_sd)
        # Also nonlinear 1D AUROC via |z - mu_nat| (catches variance collapse / U-shapes!)
        z_abs_syn = np.abs(sv - n_mu)
        z_abs_nat = np.abs(nv - n_mu)
        au_abs = single_feat_auroc(z_abs_syn, z_abs_nat)
        best_sep = max(abs(au - 0.5), abs(au_abs - 0.5))
        feat_rows.append(
            {
                "idx": fi,
                "name": fname,
                "auroc": au,
                "auroc_abs": au_abs,
                "best_sep": best_sep,
                "cohens_d": d,
                "ks": ks,
                "syn_mean": s_mu,
                "nat12_mean": n_mu,
                "aux26_mean": a_mu,
                "syn_sd": s_sd,
                "nat12_sd": n_sd,
                "sd_ratio": sd_ratio,
            }
        )

    feat_rows_sorted = sorted(feat_rows, key=lambda r: -r["best_sep"])
    P(f"\n  Top 45 Most Discriminative Single Features (Trimmed `seq[10:-5]`, Cell-Balanced Syn N={len(syn_bal_idx)} vs Nat12k N={len(X_nat12)}):")
    P(f"  {'Feature':<24} | {'1D-AUC':>6} | {'|z|-AUC':>7} | {'Cohen d':>7} | {'KS':>5} | {'Syn Mean':>9} | {'Nat12k':>9} | {'AuxV26':>9} | {'SD_S/N':>6}")
    P("  " + "-" * 108)
    for r in feat_rows_sorted[:45]:
        P(
            f"  {r['name']:<24} | {r['auroc']:>6.3f} | {r['auroc_abs']:>7.3f} | {r['cohens_d']:>+7.3f} | {r['ks']:>5.3f} | "
            f"{r['syn_mean']:>9.4f} | {r['nat12_mean']:>9.4f} | {r['aux26_mean']:>9.4f} | {r['sd_ratio']:>6.2f}"
        )
    summary["top_scalar_features"] = feat_rows_sorted[:45]

    # Variance collapse table (features where SD_S/SD_N is most extreme!)
    P("\n  Variance-Collapse / Dispersion-Mismatch Confounders (lowest & highest `SD_Syn / SD_Nat12k` among continuous features):")
    cont_rows = [r for r in feat_rows if r["nat12_sd"] > 1e-4 and r["name"] not in ("raw_len", "trim_len", "norm_stripped_n", "norm_stripped_c", "any_unstripped_tag_trim")]
    by_sd = sorted(cont_rows, key=lambda r: r["sd_ratio"])
    P("    Most COLLAPSED in Synthetics (SD_S/N << 1 -> nonlinear detectors spot 'too average' sequences!):")
    for r in by_sd[:12]:
        P(f"      {r['name']:<24} SD_S/N={r['sd_ratio']:.3f} | |z|-AUC={r['auroc_abs']:.3f} | 1D-AUC={r['auroc']:.3f} | Syn={r['syn_mean']:.4f}±{r['syn_sd']:.4f} vs Nat={r['nat12_mean']:.4f}±{r['nat12_sd']:.4f}")
    P("    Most OVER-DISPERSED in Synthetics (SD_S/N >> 1):")
    for r in by_sd[-8:][::-1]:
        P(f"      {r['name']:<24} SD_S/N={r['sd_ratio']:.3f} | |z|-AUC={r['auroc_abs']:.3f} | 1D-AUC={r['auroc']:.3f} | Syn={r['syn_mean']:.4f}±{r['syn_sd']:.4f} vs Nat={r['nat12_mean']:.4f}±{r['nat12_sd']:.4f}")

    # Conditioning-regime breakdown for key biophysical confounders
    KEY_BIOPHYS = [
        ("aa_C", "Cys%"),
        ("cys_zero", "Zero-Cys"),
        ("cys_even_ge2", "EvenC|>=2"),
        ("aa_M", "IntMet%"),
        ("eka_frac", "E+K+A"),
        ("ratio_E_ED", "E/(E+D)"),
        ("ratio_K_KR", "K/(K+R)"),
        ("gc_axis", "GC_axis"),
        ("pi_in_trough", "pI_trough"),
        ("tm_ge16", "TM>=1.6"),
        ("top_idp_mean", "TOP-IDP"),
        ("min_ent20", "MinEnt20"),
        ("kd_acf3", "KD_acf3"),
        ("kd_acf4", "KD_acf4"),
        ("homodipep_excess", "HomoEx"),
        ("zlib_ratio", "ZlibRat"),
    ]
    P(f"\n  Key Confounder Breakdown by Natural Stratum, Synthetic Conditioning Regime & Wave 7{' / 7.1' if include_w71 else ''}:")
    hdr_b = f"  {'Group':<22} | " + " | ".join(f"{short:>8}" for _, short in KEY_BIOPHYS[:10])
    P(hdr_b)
    P("  " + "-" * len(hdr_b))
    groups_bio = [
        ("Nat12k:All", X_nat12),
        ("  Pre2021_InDist", X_nat[m_nat12k & (nat_strata == "Pre2021_InDist")]),
        ("  Post2021_Temp", X_nat[m_nat12k & (nat_strata == "Post2021_Temporal")]),
        ("  DarkMatter", X_nat[m_nat12k & (nat_strata == "DarkMatter_Metagenomic")]),
        ("  Excised_Domains", X_nat[m_nat12k & (nat_strata == "Excised_Domains")]),
        ("AuxV26:All", X_aux26),
        ("MatchedV3:All", X_nat[m_matv3]),
    ]
    if np.any(m_w71nn):
        groups_bio.append(("W71NetNew:All", X_nat[m_w71nn]))
    groups_bio.extend([
        ("Syn:All(bal)", X_syn_bal),
        ("  Syn:uncond", X_syn[syn_conds == "uncond"]),
        ("  Syn:structure", X_syn[syn_conds == "structure"]),
        ("  Syn:homolog", X_syn[syn_conds == "homolog"]),
        ("  Syn:ec_tag", X_syn[syn_conds == "ec_tag"]),
        ("  Syn:Wave7(all)", X_syn[syn_waves == "W7"]),
    ])
    if include_w71:
        groups_bio.append(("  Syn:Wave7.1(all)", X_syn[syn_waves == "W7.1"]))
    name_to_fi = {n: i for i, n in enumerate(SCALAR_FEAT_NAMES)}
    bio_table_summary = {}
    for glabel, arr in groups_bio:
        vals = []
        row_d = {}
        for fn, short in KEY_BIOPHYS:
            fi = name_to_fi[fn]
            if fn == "cys_even_ge2":
                sub = arr[arr[:, 37] >= 2, fi]
                v = float(np.mean(sub)) if len(sub) else float("nan")
            else:
                v = float(np.mean(arr[:, fi]))
            row_d[fn] = round(v, 5)
            vals.append(v)
        bio_table_summary[glabel.strip()] = row_d
        P(f"  {glabel:<22} | " + " | ".join(f"{v:>8.4f}" for v in vals[:10]))
    P("")
    hdr_b2 = f"  {'Group':<22} | " + " | ".join(f"{short:>8}" for _, short in KEY_BIOPHYS[10:])
    P(hdr_b2)
    P("  " + "-" * len(hdr_b2))
    for glabel, arr in groups_bio:
        vals = [float(np.mean(arr[:, name_to_fi[fn]])) for fn, _ in KEY_BIOPHYS[10:]]
        P(f"  {glabel:<22} | " + " | ".join(f"{v:>8.4f}" for v in vals))
    summary["biophys_by_group"] = bio_table_summary

    # MODULE E: Second-Order Covariance & Mahalanobis Distance to Natural 19-AA Ellipsoid
    P("\nE1. Second-Order AA Covariance, Genomic-GC Coupling & Mahalanobis Distance to Natural AA Ellipsoid:")
    A_nat12 = X_nat12[:, :19].astype(np.float64)  # 19 linearly independent AAs
    A_syn_b = X_syn_bal[:, :19].astype(np.float64)
    mu_n = np.mean(A_nat12, axis=0)
    cov_n = np.cov(A_nat12, rowvar=False) + np.eye(19) * 1e-6
    inv_cov_n = np.linalg.inv(cov_n)
    cov_s = np.cov(A_syn_b, rowvar=False)
    diff_n = A_nat12 - mu_n
    diff_s = A_syn_b - mu_n
    mah_n = np.sqrt(np.sum((diff_n @ inv_cov_n) * diff_n, axis=1))
    mah_s = np.sqrt(np.sum((diff_s @ inv_cov_n) * diff_s, axis=1))
    au_mah = single_feat_auroc(mah_s, mah_n)
    r_garp_n = float(pearsonr(X_nat12[:, 39], X_nat12[:, 40])[0])
    r_garp_s = float(pearsonr(X_syn_bal[:, 39], X_syn_bal[:, 40])[0])
    P(f"  Mahalanobis dist from Nat12k 19-AA centroid: Syn med={np.median(mah_s):.3f} (mean={np.mean(mah_s):.3f}) vs Nat12k med={np.median(mah_n):.3f} (mean={np.mean(mah_n):.3f}) -> AUROC={au_mah:.3f}")
    for cond in ("uncond", "structure", "homolog", "ec_tag"):
        ds_c = X_syn[syn_conds == cond, :19].astype(np.float64) - mu_n
        mc = np.sqrt(np.sum((ds_c @ inv_cov_n) * ds_c, axis=1))
        rc = float(pearsonr(X_syn[syn_conds == cond, 39], X_syn[syn_conds == cond, 40])[0])
        sd_gc = float(np.std(X_syn[syn_conds == cond, 41]))
        P(f"    cond={cond:<10}: Mah med={np.median(mc):.3f} (AUROC={single_feat_auroc(mc, mah_n):.3f}), r(GARP,FYMINK)={rc:+.3f}, std(GC_axis)={sd_gc:.4f}")
    P(f"  Genomic GC coupling r(GARP, FYMINK): Nat12k={r_garp_n:+.3f} (std(GC_axis)={np.std(X_nat12[:,41]):.4f}) vs Syn(bal)={r_garp_s:+.3f} (std(GC_axis)={np.std(X_syn_bal[:,41]):.4f})")

    # Top shifted pairwise AA correlations (Corr_syn - Corr_nat12)
    corr_n = np.corrcoef(X_nat12[:, :20], rowvar=False)
    corr_s = np.corrcoef(X_syn_bal[:, :20], rowvar=False)
    pair_shifts = []
    for a in range(20):
        for b in range(a + 1, 20):
            pair_shifts.append((abs(corr_s[a, b] - corr_n[a, b]), corr_s[a, b] - corr_n[a, b], AA_LIST[a], AA_LIST[b], corr_s[a, b], corr_n[a, b]))
    pair_shifts.sort(reverse=True)
    P("  Top 10 Shifted Pairwise AA-AA Correlations (across proteins):")
    for _, dlt, a, b, cs, cn in pair_shifts[:10]:
        P(f"    Corr({a},{b}): Syn={cs:+.3f} vs Nat12k={cn:+.3f} (delta={dlt:+.3f})")

    # =========================================================================
    # MODULE H: DIPEPTIDES (RAW + O/E), GAPPED DIPEPTIDES & TRIPEPTIDES
    # =========================================================================
    print("[7/10] Running Module H: Dipeptide O/E, gapped dipeptides, and tripeptide shortcuts...")
    P("\n" + "=" * 124)
    P("MODULE H: DIPEPTIDE (RAW & 1-MER O/E), GAPPED-DIPEPTIDE (LAG 2/3/4) & TRIPEPTIDE SHORTCUTS (TRIMMED `seq[10:-5]`)")
    P("=" * 124)

    D_syn_bal = D_syn[syn_bal_idx]
    D_nat12 = D_nat[m_nat12k]
    p_dp_syn = np.mean(D_syn_bal, axis=0)
    p_dp_nat = np.mean(D_nat12, axis=0)
    p1_syn = np.mean(X_syn_bal[:, :20], axis=0)
    p1_nat = np.mean(X_nat12[:, :20], axis=0)
    exp_syn = np.outer(p1_syn, p1_syn).ravel()
    exp_nat = np.outer(p1_nat, p1_nat).ravel()
    oe_syn = (p_dp_syn + 1e-7) / (exp_syn + 1e-7)
    oe_nat = (p_dp_nat + 1e-7) / (exp_nat + 1e-7)
    log2_oe_ratio = np.log2(oe_syn / oe_nat)
    log2_raw_ratio = np.log2((p_dp_syn + 1e-7) / (p_dp_nat + 1e-7))

    dp_names = [a + b for a in AA_LIST for b in AA_LIST]
    # Top raw dipeptides by |log2 ratio| (filtering tiny counts)
    dp_raw_order = np.argsort(-np.abs(log2_raw_ratio))
    P("\nH1. Top 16 Raw Dipeptide Enrichments/Depletions (Syn vs Nat12k):")
    P(f"  {'Dipep':<6} | {'Syn%':>7} | {'Nat12%':>7} | {'log2(S/N)':>9} | {'Syn O/E':>7} | {'Nat O/E':>7} | {'log2(OE_S/N)':>12}")
    P("  " + "-" * 72)
    for k in dp_raw_order[:16]:
        P(f"  {dp_names[k]:<6} | {100*p_dp_syn[k]:>6.3f}% | {100*p_dp_nat[k]:>6.3f}% | {log2_raw_ratio[k]:>+9.3f} | {oe_syn[k]:>7.3f} | {oe_nat[k]:>7.3f} | {log2_oe_ratio[k]:>+12.3f}")

    # Top 1-mer-NORMALIZED dipeptide O/E shifts (pure sequential correlation, beyond 1-mer AA!)
    dp_oe_order = np.argsort(-np.abs(log2_oe_ratio))
    P("\nH2. Top 16 PURE Dipeptide O/E Shifts (After Removing 1-mer AA Composition!):")
    P(f"  {'Dipep':<6} | {'Syn O/E':>7} | {'Nat O/E':>7} | {'log2(OE_S/N)':>12} | {'Syn%':>7} | {'Nat12%':>7}")
    P("  " + "-" * 60)
    for k in dp_oe_order[:16]:
        P(f"  {dp_names[k]:<6} | {oe_syn[k]:>7.3f} | {oe_nat[k]:>7.3f} | {log2_oe_ratio[k]:>+12.3f} | {100*p_dp_syn[k]:>6.3f}% | {100*p_dp_nat[k]:>6.3f}%")

    # Gapped dipeptides (lag 2, 3, 4) — normalized by 1-mer O/E!
    gap_syn_mean = gap_syn_sum / float(len(syn_valid))
    gap_nat_mean = gap_nat_sum / float(len(nat_valid))
    p1_syn_all = np.mean(X_syn[:, :20], axis=0)
    p1_nat_all = np.mean(X_nat[:, :20], axis=0)
    exp_s_all = np.outer(p1_syn_all, p1_syn_all).ravel()
    exp_n_all = np.outer(p1_nat_all, p1_nat_all).ravel()
    P("\nH3. Top Gapped-Dipeptide O/E Shifts (Local Structural Contacts: i,i+2 / i,i+3 / i,i+4):")
    for gi, lag in enumerate((2, 3, 4)):
        g_oe_s = (gap_syn_mean[gi] + 1e-7) / (exp_s_all + 1e-7)
        g_oe_n = (gap_nat_mean[gi] + 1e-7) / (exp_n_all + 1e-7)
        g_lr = np.log2(g_oe_s / g_oe_n)
        top_g = np.argsort(-np.abs(g_lr))[:8]
        sep = "." * (lag - 1)
        items = [f"{dp_names[k][0]}{sep}{dp_names[k][1]}({g_oe_s[k]:.2f}/{g_oe_n[k]:.2f}, {g_lr[k]:+.2f})" for k in top_g]
        P(f"  Lag {lag} (Syn_OE/Nat_OE, log2): " + ", ".join(items))

    # =========================================================================
    # MODULE I: ADVERSARIAL NON-NEURAL SURFACE DETECTOR BENCHMARK
    # =========================================================================
    print("[8/10] Running Module I: Adversarial non-neural surface detector benchmark (5-fold CV)...")
    P("\n" + "=" * 124)
    P("MODULE I: ADVERSARIAL NON-NEURAL DETECTOR BENCHMARK (HOW MUCH AUROC & TPR@1%FPR FROM CONFOUNDERS ALONE?)")
    P("=" * 124)

    syn_bal_seqs = [syn_seqs[i] for i in syn_bal_idx]
    nat12_seqs = [s for s, m in zip(nat_seqs, m_nat12k) if m]
    nat12_st = list(nat_strata[m_nat12k])

    # Build positional & tripeptide matrices for syn_bal vs nat12k
    pos_trim_away_syn = build_positional_onehot(syn_bal_seqs, list(range(0, 10)), list(range(-5, 0)))
    pos_trim_away_nat = build_positional_onehot(nat12_seqs, list(range(0, 10)), list(range(-5, 0)))
    pos_visible_syn = build_positional_onehot(syn_bal_seqs, list(range(10, 30)), list(range(-25, -5)))
    pos_visible_nat = build_positional_onehot(nat12_seqs, list(range(10, 30)), list(range(-25, -5)))
    T3_syn = build_tripeptide_csr(syn_bal_seqs)
    T3_nat = build_tripeptide_csr(nat12_seqs)

    # Feature index subsets (all strictly on TRIMMED interior seq except explicit raw tests!)
    idx_len = [20, 21, 24, 25]
    idx_aa = list(range(0, 20))
    idx_biophys_no_aa = list(range(26, 78)) + list(range(90, 102))  # complexity, cys, GC, pI, TM, disorder, periodicity, motifs
    idx_visible_term_scalars = list(range(78, 86))
    idx_all_trim_scalars = list(range(0, 22)) + list(range(24, 86)) + list(range(90, 102))  # NO raw N0..9/C-5..-1!

    # Compute Mahalanobis distance feature cleanly too (for summary only; HGB gets raw 20-AA directly)
    blocks = [
        ("1. Length only (L, L%5, L%10) [HGB]", X_syn_bal[:, idx_len], X_nat12[:, idx_len], "hgb"),
        ("2. RAW Termini (N0..9 + C-5..-1) [LR] (trimmed away)", pos_trim_away_syn, pos_trim_away_nat, "lr"),
        ("3. VISIBLE Near-Termini (N10..29 + C-25..-6) [LR]", pos_visible_syn, pos_visible_nat, "lr"),
        ("4. Trimmed 1-mer AA (20d) [LR - linear]", X_syn_bal[:, idx_aa], X_nat12[:, idx_aa], "lr"),
        ("5. Trimmed 1-mer AA (20d) [HGB - nonlin/cov]", X_syn_bal[:, idx_aa], X_nat12[:, idx_aa], "hgb"),
        ("6. Biophys+TM+pI+Periodicity+Repeats (no raw AA) [HGB]", X_syn_bal[:, idx_biophys_no_aa], X_nat12[:, idx_biophys_no_aa], "hgb"),
        ("7. Trimmed 2-mer Dipeptides (400d) [LR]", D_syn_bal, D_nat12, "lr"),
        ("8. Trimmed 3-mer Tripeptides (8000d) [LR]", T3_syn, T3_nat, "lr"),
        ("9. ALL Trimmed Interpretable Scalars (96d) [HGB]", X_syn_bal[:, idx_all_trim_scalars], X_nat12[:, idx_all_trim_scalars], "hgb"),
        ("10. ALL Trimmed Scalars + 400 Dipeps [LR]", np.hstack([X_syn_bal[:, idx_all_trim_scalars], D_syn_bal]), np.hstack([X_nat12[:, idx_all_trim_scalars], D_nat12]), "lr"),
    ]

    P(f"\nI1. Feature-Block Ablation (Cell-Balanced Active Syn {wave_span_label} N={len(syn_bal_idx)} vs Nat12k N={len(X_nat12)}, 5-fold CV):")
    P(f"  {'Confounder Feature Block':<54} | {'AUROC':>6} | {'@1%Pool':>7} | {'@1%InD':>7} | {'@1%Post':>7} | {'@1%Dark':>7} | {'@1%Dom':>7}")
    P("  " + "-" * 116)
    ablation_summary = []
    for bname, Xs_b, Xn_b, mkind in blocks:
        res = cv_eval_classifier(Xs_b, Xn_b, nat_strata=nat12_st, model_kind=mkind)
        ablation_summary.append({"block": bname, **{k: round(v, 4) for k, v in res.items()}})
        P(
            f"  {bname:<54} | {res['auroc']:>6.3f} | {100*res['tpr1_pool']:>6.1f}% | "
            f"{100*res.get('tpr1_Pre2021_InDist',0):>6.1f}% | {100*res.get('tpr1_Post2021_Temporal',0):>6.1f}% | "
            f"{100*res.get('tpr1_DarkMatter_Metagenomic',0):>6.1f}% | {100*res.get('tpr1_Excised_Domains',0):>6.1f}%"
        )
    summary["surface_ablation"] = ablation_summary

    # Per-Wave & Per-Conditioning Surface Vulnerability (using Block 9: ALL Trimmed Scalars HGB)
    P(f"\nI2. Surface Confounder Vulnerability by Wave & Conditioning Regime (96d Trimmed Scalars HGB vs Nat12k, 5-fold CV):")
    P(f"  {'Slice':<24} | {'N_syn':>6} | {'1mer-LR':>7} | {'1mer-HGB':>8} | {'Bio-HGB':>7} | {'96d-HGB':>7} | {'@1%Pool':>7} | {'@1%InD':>7} | {'@1%Dark':>7}")
    P("  " + "-" * 102)
    wave_vuln = []
    slices_i2 = [(f"Wave:{w}", syn_waves == w) for w, _ in ACTIVE_SYN_WAVES] + [(f"Cond:{c}", syn_conds == c) for c in ("uncond", "structure", "homolog", "ec_tag")]
    for sl_name, mask in slices_i2:
        idx_m = np.where(mask)[0]
        if len(idx_m) > 6000:
            idx_m = rng.choice(idx_m, 6000, replace=False)
        r_1lr = cv_eval_classifier(X_syn[idx_m][:, idx_aa], X_nat12[:, idx_aa], model_kind="lr")
        r_1hg = cv_eval_classifier(X_syn[idx_m][:, idx_aa], X_nat12[:, idx_aa], model_kind="hgb")
        r_bio = cv_eval_classifier(X_syn[idx_m][:, idx_biophys_no_aa], X_nat12[:, idx_biophys_no_aa], model_kind="hgb")
        r_all = cv_eval_classifier(X_syn[idx_m][:, idx_all_trim_scalars], X_nat12[:, idx_all_trim_scalars], nat_strata=nat12_st, model_kind="hgb")
        wave_vuln.append(
            {
                "slice": sl_name,
                "n_syn": int(np.sum(mask)),
                "aa_lr": round(r_1lr["auroc"], 4),
                "aa_hgb": round(r_1hg["auroc"], 4),
                "bio_hgb": round(r_bio["auroc"], 4),
                "all96_hgb": round(r_all["auroc"], 4),
                "tpr1_pool": round(r_all["tpr1_pool"], 4),
            }
        )
        P(
            f"  {sl_name:<24} | {int(np.sum(mask)):>6d} | {r_1lr['auroc']:>7.3f} | {r_1hg['auroc']:>8.3f} | "
            f"{r_bio['auroc']:>7.3f} | {r_all['auroc']:>7.3f} | {100*r_all['tpr1_pool']:>6.1f}% | "
            f"{100*r_all.get('tpr1_Pre2021_InDist',0):>6.1f}% | {100*r_all.get('tpr1_DarkMatter_Metagenomic',0):>6.1f}%"
        )
    summary["wave_cond_vulnerability"] = wave_vuln

    # Natural Pool vs Natural Pool Shift Check (Can a surface classifier tell Nat12k from AuxV26 or MatchedV3?!)
    P(f"\nI3. Natural-Pool & Natural-Stratum Shift Check (96d Trimmed Scalars HGB — measures train/eval natural mismatch!):")
    nat_shift_pairs = [
        ("AuxV26 vs Nat12k (ALL)", m_aux26, m_nat12k),
        ("MatchedV3 vs Nat12k (ALL)", m_matv3, m_nat12k),
        ("AuxV26 vs Nat12k (Pre2021_InDist)", m_aux26 & (nat_strata == "Pre2021_InDist"), m_nat12k & (nat_strata == "Pre2021_InDist")),
        ("AuxV26 vs Nat12k (Post2021_Temp)", m_aux26 & (nat_strata == "Post2021_Temporal"), m_nat12k & (nat_strata == "Post2021_Temporal")),
        ("AuxV26 vs Nat12k (DarkMatter)", m_aux26 & (nat_strata == "DarkMatter_Metagenomic"), m_nat12k & (nat_strata == "DarkMatter_Metagenomic")),
        ("AuxV26 vs Nat12k (Excised_Domains)", m_aux26 & (nat_strata == "Excised_Domains"), m_nat12k & (nat_strata == "Excised_Domains")),
        ("Nat12k: DarkMatter vs Pre2021_InDist", m_nat12k & (nat_strata == "DarkMatter_Metagenomic"), m_nat12k & (nat_strata == "Pre2021_InDist")),
        ("Nat12k: Excised_Dom vs Pre2021_InDist", m_nat12k & (nat_strata == "Excised_Domains"), m_nat12k & (nat_strata == "Pre2021_InDist")),
        ("Nat12k: Post2021 vs Pre2021_InDist", m_nat12k & (nat_strata == "Post2021_Temporal"), m_nat12k & (nat_strata == "Pre2021_InDist")),
    ]
    if np.any(m_w71nn):
        nat_shift_pairs.extend([
            ("W71NetNew vs Nat12k (ALL)", m_w71nn, m_nat12k),
            ("W71NetNew vs Nat12k (DarkMatter)", m_w71nn, m_nat12k & (nat_strata == "DarkMatter_Metagenomic")),
        ])
    nat_shift_summary = []
    for pname, ma, mb in nat_shift_pairs:
        ia = np.where(ma)[0]
        ib = np.where(mb)[0]
        if len(ia) > 6000:
            ia = rng.choice(ia, 6000, replace=False)
        if len(ib) > 6000:
            ib = rng.choice(ib, 6000, replace=False)
        r_ns = cv_eval_classifier(X_nat[ia][:, idx_all_trim_scalars], X_nat[ib][:, idx_all_trim_scalars], model_kind="hgb")
        r_ns_lr = cv_eval_classifier(X_nat[ia][:, idx_all_trim_scalars], X_nat[ib][:, idx_all_trim_scalars], model_kind="lr")
        nat_shift_summary.append({"pair": pname, "hgb_auroc": round(r_ns["auroc"], 4), "lr_auroc": round(r_ns_lr["auroc"], 4)})
        P(f"  {pname:<40} | HGB AUROC={r_ns['auroc']:.3f} | LR AUROC={r_ns_lr['auroc']:.3f}")
    summary["natural_pool_shifts"] = nat_shift_summary

    # I4. Wave-7 & Wave-7.1 1:1 Matched-Family Pair Audit (What confounders SURVIVE exact 1:1 natural counterpart pairing?!)
    P(f"\nI4. Wave-7{' & Wave-7.1' if include_w71 else ''} 1:1 Matched-Family Pair Confounder Audit (Each synthetic vs its OWN paired natural target!):")
    matched_pair_summary: Dict[str, Any] = {}
    nat_target_by_sha = {
        seq_sha256(r["seq"]): i
        for i, r in enumerate(nat_valid)
        if r["pool"] in ("AuxV26", "W71NetNew")
    }

    def _eval_matched_pairs(tag: str, pairs_syn: np.ndarray, pairs_nat: np.ndarray, pairs_conds: np.ndarray) -> Dict[str, Any]:
        out_mp: Dict[str, Any] = {"n_total": int(len(pairs_syn)), "slices": {}}
        for sub_name, mask_p in [
            (f"ALL {tag} Pairs", np.ones(len(pairs_syn), dtype=bool)),
            (f"{tag} Structure Pairs", pairs_conds == "structure"),
            (f"{tag} Homolog Pairs", pairs_conds == "homolog"),
        ]:
            si_m = pairs_syn[mask_p]
            ni_m = pairs_nat[mask_p]
            if len(si_m) < 20:
                continue
            r_1 = cv_eval_classifier(X_syn[si_m][:, idx_aa], X_nat[ni_m][:, idx_aa], model_kind="lr")
            r_h = cv_eval_classifier(X_syn[si_m][:, idx_all_trim_scalars], X_nat[ni_m][:, idx_all_trim_scalars], model_kind="hgb")
            P(f"    {sub_name:<26} (N={len(si_m):>5d}) | 1-mer LR AUROC={r_1['auroc']:.3f} | 96d Trimmed HGB AUROC={r_h['auroc']:.3f} (@1%={100*r_h['tpr1_pool']:.1f}%)")
            deltas = X_syn[si_m][:, idx_all_trim_scalars] - X_nat[ni_m][:, idx_all_trim_scalars]
            mean_d = np.mean(deltas, axis=0)
            sd_d = np.std(deltas, axis=0) + 1e-9
            dz = mean_d / sd_d
            top_dz = np.argsort(-np.abs(dz))[:8]
            P("      Top paired shifts (Syn - PairedNat, paired d_z): " + ", ".join(
                f"{SCALAR_FEAT_NAMES[idx_all_trim_scalars[k]]}({dz[k]:+.2f})" for k in top_dz
            ))
            out_mp["slices"][sub_name] = {
                "n": int(len(si_m)),
                "lr_1mer_auroc": round(r_1["auroc"], 4),
                "hgb_96d_auroc": round(r_h["auroc"], 4),
                "hgb_96d_tpr1": round(r_h["tpr1_pool"], 4),
                "top_dz": [
                    {"feature": SCALAR_FEAT_NAMES[idx_all_trim_scalars[k]], "dz": round(float(dz[k]), 3)}
                    for k in top_dz
                ],
            }
        return out_mp

    w7_pair_syn_i, w7_pair_nat_i, w7_pair_conds = [], [], []
    w7_pairs_path = REPO_ROOT / "sequences_wave7_filtered" / "w7_matched_pairs.tsv"
    if w7_pairs_path.exists():
        w7_by_sha = {seq_sha256(r["seq"]): i for i, r in enumerate(syn_valid) if r["wave"] == "W7"}
        with open(w7_pairs_path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                si = w7_by_sha.get(row["syn_seq_sha256"])
                ni = nat_target_by_sha.get(row["nat_seq_sha256"])
                if si is not None and ni is not None:
                    w7_pair_syn_i.append(si)
                    w7_pair_nat_i.append(ni)
                    w7_pair_conds.append(row["conditioning"])
        P(f"  Matched W7 pairs joined: {len(w7_pair_syn_i)}")
        matched_pair_summary["W7"] = _eval_matched_pairs(
            "W7", np.array(w7_pair_syn_i), np.array(w7_pair_nat_i), np.array(w7_pair_conds)
        )

    if include_w71:
        w71_pair_syn_i, w71_pair_nat_i, w71_pair_conds, w71_pair_srcs = [], [], [], []
        w71_pairs_path = REPO_ROOT / "sequences_wave71_filtered" / "w71_matched_pairs.tsv"
        if w71_pairs_path.exists():
            w71_by_sha = {seq_sha256(r["seq"]): i for i, r in enumerate(syn_valid) if r["wave"] == "W7.1"}
            with open(w71_pairs_path) as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    si = w71_by_sha.get(row["syn_seq_sha256"])
                    ni = nat_target_by_sha.get(row["nat_seq_sha256"])
                    if si is not None and ni is not None:
                        w71_pair_syn_i.append(si)
                        w71_pair_nat_i.append(ni)
                        w71_pair_conds.append(row["conditioning"])
                        w71_pair_srcs.append(row.get("nat_source", ""))
            src_cnt = Counter(w71_pair_srcs)
            P(f"\n  Matched W7.1 pairs joined: {len(w71_pair_syn_i)} (nat_source={dict(src_cnt)})")
            matched_pair_summary["W7.1"] = _eval_matched_pairs(
                "W7.1", np.array(w71_pair_syn_i), np.array(w71_pair_nat_i), np.array(w71_pair_conds)
            )
            if w7_pair_syn_i and w71_pair_syn_i:
                comb_syn_i = np.r_[np.array(w7_pair_syn_i), np.array(w71_pair_syn_i)]
                comb_nat_i = np.r_[np.array(w7_pair_nat_i), np.array(w71_pair_nat_i)]
                comb_conds = np.r_[np.array(w7_pair_conds), np.array(w71_pair_conds)]
                P(f"\n  Combined W7+W7.1 matched pairs joined: {len(comb_syn_i)}")
                matched_pair_summary["W7+W7.1"] = _eval_matched_pairs("W7+W7.1", comb_syn_i, comb_nat_i, comb_conds)
    summary["matched_pair_audit"] = matched_pair_summary

    # I5. Per-Cell Surface Confounder Deepdive (All 31 Canonical Cells -> deepdive JSON)
    print(f"   Running I5: Per-cell 96d-HGB & 1mer-LR deepdive across all {len(set(syn_cells))} canonical cells...")
    P(f"\nI5. Per-Cell Surface Confounder Profile (All {len(set(syn_cells))} Canonical Cells vs Nat12k, 5-fold CV, max 2000 syn/cell):")
    P(f"  {'Cell':<26} | {'Cond':<9} | {'N_tot':>5} | {'96d-HGB':>7} | {'@1%Pool':>7} | {'1mer-LR':>7} | {'Ent':>5} | {'GC':>7} | {'Cys0%':>5} | {'Met0%':>5} | {'EKA%':>5}")
    P("  " + "-" * 116)
    cell_deepdive_rows: List[Dict[str, Any]] = []
    cell_len_lookup = {r["cell"]: r for r in summary["length_hotspots"]}
    for c in sorted(set(syn_cells)):
        mc = syn_cells == c
        idx_c = np.where(mc)[0]
        c_cond = str(syn_conds[idx_c[0]])
        n_tot_c = len(idx_c)
        n_w71_c = int(np.sum(mc & (syn_waves == "W7.1")))
        idx_eval = rng.choice(idx_c, 2000, replace=False) if n_tot_c > 2000 else idx_c
        r_c_hgb = cv_eval_classifier(X_syn[idx_eval][:, idx_all_trim_scalars], X_nat12[:, idx_all_trim_scalars], model_kind="hgb")
        r_c_lr = cv_eval_classifier(X_syn[idx_eval][:, idx_aa], X_nat12[:, idx_aa], model_kind="lr")
        xc_all = X_syn[idx_c]
        cl_info = cell_len_lookup.get(c, {})
        cell_deepdive_rows.append({
            "cell": c,
            "cond": c_cond,
            "n_tot": n_tot_c,
            "n_w2_w7": n_tot_c - n_w71_c,
            "n_w71": n_w71_c,
            "hgb96_auc": round(r_c_hgb["auroc"], 4),
            "hgb96_tpr1": round(r_c_hgb["tpr1_pool"], 4),
            "lr1mer_auc": round(r_c_lr["auroc"], 4),
            "len_auc": cl_info.get("len_auroc"),
            "ks12k": cl_info.get("ks12k"),
            "ent": round(float(np.mean(xc_all[:, name_to_fi["shannon_ent"]])), 3),
            "gc": round(float(np.mean(xc_all[:, name_to_fi["gc_axis"]])), 4),
            "cys0": round(100.0 * float(np.mean(xc_all[:, name_to_fi["cys_zero"]])), 1),
            "met0": round(100.0 * float(np.mean(xc_all[:, name_to_fi["int_met_zero"]])), 1),
            "eka": round(100.0 * float(np.mean(xc_all[:, name_to_fi["eka_frac"]])), 1),
            "hmex": round(float(np.mean(xc_all[:, name_to_fi["homodipep_excess"]])), 4),
            "kkr": round(float(np.mean(xc_all[:, name_to_fi["ratio_K_KR"]])), 3),
        })
    cell_deepdive_rows.sort(key=lambda r: -r["hgb96_auc"])
    for r in cell_deepdive_rows:
        P(
            f"  {r['cell']:<26} | {r['cond']:<9} | {r['n_tot']:>5d} | {r['hgb96_auc']:>7.4f} | "
            f"{100*r['hgb96_tpr1']:>6.1f}% | {r['lr1mer_auc']:>7.4f} | {r['ent']:>5.3f} | "
            f"{r['gc']:>+7.4f} | {r['cys0']:>5.1f} | {r['met0']:>5.1f} | {r['eka']:>5.1f}"
        )
    deepdive["per_cell"] = cell_deepdive_rows

    # =========================================================================
    # MODULE J: FORENSICS ON ACTUAL v2.7 OOF DETECTOR SCORES!
    # =========================================================================
    print("[9/10] Running Module J: Forensics on actual v2.7 OOF detector scores & Natural False Positives...")
    P("\n" + "=" * 124)
    P("MODULE J: ACTUAL v2.7 DETECTOR FORENSICS (WHICH CONFOUNDERS CORRELATE WITH v2.7 LOGITS & NATURAL FALSE POSITIVES?)")
    P("=" * 124)

    oof_path = ROUND2_DIR / "oof_predictions_v2_7.tsv"
    if oof_path.exists():
        from train_pertoken_detector import load_pertoken_benchmark_sequences
        pb_cells, pb_nat = load_pertoken_benchmark_sequences(
            natural_fasta=ROUND2_DIR / "natural_strata_12k.fasta",
            wave5_dir=REPO_ROOT / "sequences_wave5_filtered",
        )
        # Join every OOF row to its exact sequence
        oof_nat_seqs, oof_nat_logits, oof_nat_trim_logits, oof_nat_lora_logits, oof_nat_fp, oof_nat_strata = [], [], [], [], [], []
        oof_syn_seqs, oof_syn_logits, oof_syn_trim_logits, oof_syn_lora_logits, oof_syn_tp, oof_syn_cells, oof_syn_conds = [], [], [], [], [], [], []

        with open(oof_path) as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                li = int(row["local_idx"])
                lg_ens = float(row["logit_v27_ens_head_lora"])
                lg_trim = float(row["logit_trim"])
                lg_lora = float(row["logit_v27_lora_r16_qkv_ffn"])
                pred1 = int(row["pred_1pct_v27_ens_head_lora"])
                if row["kind"] == "natural":
                    seq = pb_nat.seqs[li]
                    assert len(seq) == int(row["raw_len"])
                    oof_nat_seqs.append(seq)
                    oof_nat_logits.append(lg_ens)
                    oof_nat_trim_logits.append(lg_trim)
                    oof_nat_lora_logits.append(lg_lora)
                    oof_nat_fp.append(pred1)
                    oof_nat_strata.append(row["source"])
                else:
                    src = row["source"]
                    seq = pb_cells[src].seqs[li]
                    assert len(seq) == int(row["raw_len"])
                    oof_syn_seqs.append(seq)
                    oof_syn_logits.append(lg_ens)
                    oof_syn_trim_logits.append(lg_trim)
                    oof_syn_lora_logits.append(lg_lora)
                    oof_syn_tp.append(pred1)
                    oof_syn_cells.append(src)
                    oof_syn_conds.append(row["conditioning"])

        X_on, D_on, _, _, _, _, _ = extract_features_parallel(oof_nat_seqs)
        X_os, D_os, _, _, _, _, _ = extract_features_parallel(oof_syn_seqs)
        y_on_lg = np.array(oof_nat_logits)
        y_os_lg = np.array(oof_syn_logits)
        y_on_tr = np.array(oof_nat_trim_logits)
        y_os_tr = np.array(oof_syn_trim_logits)
        y_on_fp = np.array(oof_nat_fp, dtype=bool)
        y_os_tp = np.array(oof_syn_tp, dtype=bool)
        st_on = np.array(oof_nat_strata)

        P(f"  Joined v2.7 OOF (Folds 0+1): {len(X_on)} eval naturals ({int(np.sum(y_on_fp))} FPs @1%) + {len(X_os)} eval synthetics ({int(np.sum(y_os_tp))} TPs @1%)")

        # J1. How much variance (R^2) of v2.7 logits is predictable purely from trimmed surface features?
        def oof_r2(X_in: np.ndarray, y_in: np.ndarray) -> Tuple[float, float]:
            skf_r = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            bins = np.digitize(y_in, np.quantile(y_in, [0.2, 0.4, 0.6, 0.8]))
            p_lr = np.zeros(len(y_in))
            p_hg = np.zeros(len(y_in))
            for tr, te in skf_r.split(X_in, bins):
                sc = StandardScaler()
                Xtr = sc.fit_transform(X_in[tr])
                Xte = sc.transform(X_in[te])
                p_lr[te] = Ridge(alpha=50.0).fit(Xtr, y_in[tr]).predict(Xte)
                p_hg[te] = HistGradientBoostingRegressor(max_iter=150, max_depth=5, learning_rate=0.06, min_samples_leaf=25, random_state=SEED).fit(X_in[tr], y_in[tr]).predict(X_in[te])
            return float(r2_score(y_in, p_lr)), float(r2_score(y_in, p_hg))

        r2_nat_96 = oof_r2(X_on[:, idx_all_trim_scalars], y_on_lg)
        r2_syn_96 = oof_r2(X_os[:, idx_all_trim_scalars], y_os_lg)
        r2_all_96 = oof_r2(np.vstack([X_on[:, idx_all_trim_scalars], X_os[:, idx_all_trim_scalars]]), np.r_[y_on_lg, y_os_lg])
        r2_nat_tr = oof_r2(X_on[:, idx_all_trim_scalars], y_on_tr)
        r2_all_tr = oof_r2(np.vstack([X_on[:, idx_all_trim_scalars], X_os[:, idx_all_trim_scalars]]), np.r_[y_on_tr, y_os_tr])
        P(f"\nJ1. Surface-Predictable Variance R^2 (96d Trimmed Interpretable Features -> Detector Logit, 5-fold CV):")
        P(f"  v27_ens_head_lora | Pooled: Ridge R^2={100*r2_all_96[0]:.1f}%, HGB R^2={100*r2_all_96[1]:.1f}% | Nat-only: Ridge={100*r2_nat_96[0]:.1f}%, HGB={100*r2_nat_96[1]:.1f}% | Syn-only: Ridge={100*r2_syn_96[0]:.1f}%, HGB={100*r2_syn_96[1]:.1f}%")
        P(f"  trim (baseline)   | Pooled: Ridge R^2={100*r2_all_tr[0]:.1f}%, HGB R^2={100*r2_all_tr[1]:.1f}% | Nat-only: Ridge={100*r2_nat_tr[0]:.1f}%, HGB={100*r2_nat_tr[1]:.1f}%")
        summary["v27_surface_r2"] = {
            "v27_pooled_ridge": round(r2_all_96[0], 4),
            "v27_pooled_hgb": round(r2_all_96[1], 4),
            "v27_nat_ridge": round(r2_nat_96[0], 4),
            "v27_nat_hgb": round(r2_nat_96[1], 4),
            "v27_syn_ridge": round(r2_syn_96[0], 4),
            "v27_syn_hgb": round(r2_syn_96[1], 4),
            "trim_pooled_hgb": round(r2_all_tr[1], 4),
            "trim_nat_hgb": round(r2_nat_tr[1], 4),
        }

        # J2. Feature correlations WITH v2.7 logit INSIDE NATURALS ALONE and INSIDE SYNTHETICS ALONE!
        corr_rows = []
        for fi in idx_all_trim_scalars:
            fn = SCALAR_FEAT_NAMES[fi]
            if np.std(X_on[:, fi]) < 1e-9 or np.std(X_os[:, fi]) < 1e-9:
                continue
            rn_s = float(spearmanr(X_on[:, fi], y_on_lg).statistic)
            rs_s = float(spearmanr(X_os[:, fi], y_os_lg).statistic)
            rn_p = float(pearsonr(X_on[:, fi], y_on_lg)[0])
            rn_tr = float(spearmanr(X_on[:, fi], y_on_tr).statistic)
            # Natural FP vs TN Cohen's d (top 5% naturals for statistical power + top 1% exact FPs)
            top5_nat = y_on_lg >= np.quantile(y_on_lg, 0.95)
            d_fp5 = cohens_d(X_on[top5_nat, fi], X_on[~top5_nat, fi])
            d_fp1 = cohens_d(X_on[y_on_fp, fi], X_on[~y_on_fp, fi])
            d_tp = cohens_d(X_os[y_os_tp, fi], X_os[~y_os_tp, fi])
            # Sign consistency: if a feature pushes BOTH naturals up AND synthetics up, it's an active confounder shortcut!
            corr_rows.append(
                {
                    "name": fn,
                    "rho_nat": rn_s,
                    "r_nat": rn_p,
                    "rho_syn": rs_s,
                    "rho_nat_trim": rn_tr,
                    "d_nat_top5": d_fp5,
                    "d_nat_fp1": d_fp1,
                    "d_syn_tp1": d_tp,
                    "same_sign": (rn_s * rs_s) > 0,
                }
            )

        corr_rows_nat = sorted(corr_rows, key=lambda r: -abs(r["rho_nat"]))
        P(f"\nJ2. Top 25 Confounders Correlated with `v27_ens_head_lora` Logit WITHIN NATURALS ALONE (N={len(X_on)}):")
        P("    (A feature with high |rho_nat| AND same-sign rho_syn is actively driving BOTH Synthetic TPs and Natural FPs!)")
        P(f"  {'Feature':<24} | {'rho_Nat':>8} | {'rho_Syn':>8} | {'rho_TrimN':>9} | {'NatTop5 d':>9} | {'NatFP1% d':>9} | {'SynTP1% d':>9} | {'Shortcut?':>9}")
        P("  " + "-" * 106)
        for r in corr_rows_nat[:25]:
            flag = "YES (same)" if (r["same_sign"] and abs(r["rho_nat"]) >= 0.08 and abs(r["rho_syn"]) >= 0.08) else ""
            P(
                f"  {r['name']:<24} | {r['rho_nat']:>+8.3f} | {r['rho_syn']:>+8.3f} | {r['rho_nat_trim']:>+9.3f} | "
                f"{r['d_nat_top5']:>+9.3f} | {r['d_nat_fp1']:>+9.3f} | {r['d_syn_tp1']:>+9.3f} | {flag:>9}"
            )
        summary["v27_nat_correlations"] = corr_rows_nat[:25]

        # Length-controlled partial Spearman correlations (residualize ranks on raw_len rank)
        from scipy.stats import rankdata

        def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
            rx = rankdata(x).astype(np.float64)
            ry = rankdata(y).astype(np.float64)
            rz = rankdata(z).astype(np.float64)
            rz_c = rz - np.mean(rz)
            denom = float(np.dot(rz_c, rz_c))
            if denom < 1e-9:
                return float(pearsonr(rx, ry)[0])
            bx = float(np.dot(rx - np.mean(rx), rz_c)) / denom
            by = float(np.dot(ry - np.mean(ry), rz_c)) / denom
            ex = (rx - np.mean(rx)) - bx * rz_c
            ey = (ry - np.mean(ry)) - by * rz_c
            if np.std(ex) < 1e-9 or np.std(ey) < 1e-9:
                return 0.0
            return float(pearsonr(ex, ey)[0])

        pcorr_rows = []
        len_on = X_on[:, 20]
        len_os = X_os[:, 20]
        for fi in idx_all_trim_scalars:
            fn = SCALAR_FEAT_NAMES[fi]
            if fn in ("raw_len", "trim_len"):
                continue
            if np.std(X_on[:, fi]) < 1e-9 or np.std(X_os[:, fi]) < 1e-9:
                continue
            prn = _partial_spearman(X_on[:, fi], y_on_lg, len_on)
            prs = _partial_spearman(X_os[:, fi], y_os_lg, len_os)
            pcorr_rows.append({
                "name": fn,
                "prho_nat": round(prn, 4),
                "prho_syn": round(prs, 4),
                "same_sign": bool((prn * prs) > 0),
            })
        pcorr_rows.sort(key=lambda r: -abs(r["prho_nat"]))
        deepdive["partial_corrs_v27"] = pcorr_rows[:25]

        # J3. Exact Natural False Positive (1% FPR) breakdown by stratum & top distinguishing characteristics
        P(f"\nJ3. Natural False Positives @1%FPR Profile (N_FP={int(np.sum(y_on_fp))}/{len(X_on)}):")
        for st in sorted(set(st_on)):
            m = st_on == st
            P(f"  Stratum {st:<24}: FP={int(np.sum(y_on_fp[m])):>2d}/{int(np.sum(m)):>4d} ({100*np.mean(y_on_fp[m]):>5.2f}%) | med_logit={np.median(y_on_lg[m]):>+6.2f} | q99={np.quantile(y_on_lg[m], 0.99):>+6.2f}")

        # Show top 12 features separating Natural FPs (1%) from Natural TNs
        by_fp1 = sorted(corr_rows, key=lambda r: -abs(r["d_nat_fp1"]))
        P("  Strongest Natural FP (1%) vs Natural TN shifts:")
        for r in by_fp1[:12]:
            fi = name_to_fi[r["name"]]
            P(f"    {r['name']:<24}: FP_mean={np.mean(X_on[y_on_fp, fi]):>8.4f} vs TN_mean={np.mean(X_on[~y_on_fp, fi]):>8.4f} (d={r['d_nat_fp1']:>+6.2f})")

        # J4. Check Wave-5.5 holdout stress evaders (lowest-scoring W5.5 synthetics)
        w55_pred_path = ROUND2_DIR / "wave55_stress_predictions_v2_7.tsv"
        w55_clean_fasta = ROUND2_DIR / "w55_holdout_clean_lt25.fasta"
        if w55_pred_path.exists() and w55_clean_fasta.exists():
            w55_by_gi = {}
            for hdr, seq in parse_fasta(w55_clean_fasta):
                m_gi = re.search(r"gi=(\d+)", hdr)
                if m_gi:
                    w55_by_gi[int(m_gi.group(1))] = seq
            w55_seqs_j, w55_lgs_j, w55_cells_j = [], [], []
            with open(w55_pred_path) as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    gi = int(row["global_idx"])
                    if gi in w55_by_gi:
                        w55_seqs_j.append(w55_by_gi[gi])
                        w55_lgs_j.append(float(row["ens_logit_v27_ens_head_lora"]))
                        w55_cells_j.append(row["cell"])
            if w55_seqs_j:
                X_w55, _, _, _, _, _, _ = extract_features_parallel(w55_seqs_j)
                y_w55 = np.array(w55_lgs_j)
                w55_corrs = []
                for fi in idx_all_trim_scalars:
                    if np.std(X_w55[:, fi]) > 1e-9:
                        rw = float(spearmanr(X_w55[:, fi], y_w55).statistic)
                        w55_corrs.append((abs(rw), rw, SCALAR_FEAT_NAMES[fi]))
                w55_corrs.sort(reverse=True)
                P(f"\nJ4. Clean W5.5 Holdout (N={len(X_w55)}) — Features Most Correlated with v2.7 Detection Score:")
                P("    (Positive rho = easier to catch; Negative rho = evades v2.7!)")
                P("    " + ", ".join(f"{fn}({rw:+.3f})" for _, rw, fn in w55_corrs[:14]))
                summary["w55_v27_correlations"] = [{"name": fn, "rho": round(rw, 4)} for _, rw, fn in w55_corrs[:14]]

    P(f"\nCompleted full-dataset confounder audit in {time.time() - t0:.1f}s.")
    report_txt = "\n".join(out_lines) + "\n"
    rep_path = ROUND2_DIR / f"{out_prefix}_report.txt"
    sum_path = ROUND2_DIR / f"{out_prefix}_summary.json"
    dd_path = ROUND2_DIR / f"{out_prefix}_deepdive.json"
    rep_path.write_text(report_txt, encoding="utf-8")
    def _json_default(obj: Any) -> Any:
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    sum_path.write_text(json.dumps(summary, indent=2, default=_json_default) + "\n", encoding="utf-8")
    dd_path.write_text(json.dumps(deepdive, indent=2, default=_json_default) + "\n", encoding="utf-8")
    print(f"[10/10] Wrote {rep_path}, {sum_path}, and {dd_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
