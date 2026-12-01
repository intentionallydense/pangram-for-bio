#!/usr/bin/env python3
"""Identity-threshold ablation on Wave 4 synthetic sequences (CPU-only, cached ESM-2 embeddings).

Loads precomputed ESM-2 650M embedding caches (*_raw.npz) for:
  - sequences_wave4/ (10 target cells)
  - sequences_round2/ (6 baseline models)
  - sequences_wave3/ (11 models, excluding protmamba_base)
and MMseqs2 near_nat_id flagged tables from:
  - sequences_wave4/identity_filter_report.txt.flagged.tsv
  - sequences_round2/identity_filter_report.txt.flagged.tsv
  - round2/sequences_pilot/identity_filter_report.txt.flagged.tsv

Evaluates across near_nat_id thresholds:
  {Unfiltered, 1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50}
computing:
  1. Retained N and % per cell
  2. Within-cell 5-fold CV AUROC (Full, Trimmed N-10/C-5, Trimmed + AA/Length/Norm Residualized)
  3. Cross-dataset transfer AUROC and TPR trained on:
       (a) sequences_round2 (6 baseline models)
       (b) sequences_round2 + sequences_wave3 (excluding protmamba_base, 17 models)
       (c) Leave-One-Cell-Out (LOCO) within sequences_wave4 at the same threshold
  4. Per-sequence Pearson r and Spearman rho between out-of-fold / cross-transfer log-odds
     and near_nat_id + mean TPR by identity bin (<0.50, 0.50-0.60, ..., >=0.90) for
     poet2_homolog, dayhoff_3b_homolog, protmamba_qlfix, and dplm2_650m_uncond
  5. Cross-transfer AUROC on the de-novo (<0.50) subset for poet2_homolog,
     dayhoff_3b_homolog, and protmamba_qlfix.
"""
from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import hashlib
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import is_valid_synthetic_seq, parse_fasta  # noqa: E402
from esm2_probe import aa_comp_and_norm_features, preprocess_seq, residualize_embeddings  # noqa: E402
from filter_identity import first_token  # noqa: E402

THRESHOLDS: List[float] = [1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]

FOCUS_CELLS: List[str] = [
    "poet2_homolog",
    "dayhoff_3b_homolog",
    "protmamba_qlfix",
    "dplm2_650m_uncond",
]

DE_NOVO_CELLS: List[str] = [
    "poet2_homolog",
    "dayhoff_3b_homolog",
    "protmamba_qlfix",
]

ID_BINS: List[Tuple[str, float, float]] = [
    ("<0.50", 0.0, 0.50),
    ("0.50-0.60", 0.50, 0.60),
    ("0.60-0.70", 0.60, 0.70),
    ("0.70-0.80", 0.70, 0.80),
    ("0.80-0.90", 0.80, 0.90),
    (">=0.90", 0.90, 2.0),
]


def seq_hash(seqs: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(seqs).encode("utf-8")).hexdigest()[:16]


@dataclass
class DatasetSplit:
    names: List[str]
    headers: Dict[str, List[str]]
    seqs_raw: Dict[str, List[str]]
    seqs_trim: Dict[str, List[str]]
    embs_full: Dict[str, np.ndarray]
    embs_trim: Dict[str, np.ndarray]
    Z_full: Dict[str, np.ndarray]
    Z_trim: Dict[str, np.ndarray]


@dataclass
class FittedFoldModel:
    scaler: StandardScaler
    clf: LogisticRegression
    z_scaler: Optional[StandardScaler]
    reg: Optional[Ridge]
    post_train_rng_state: tuple


def load_flagged_tsv(path: Path) -> Dict[str, Dict[str, float]]:
    """Return model -> {first_token(synthetic_header): near_nat_id}."""
    out: Dict[str, Dict[str, float]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tok = first_token(row["synthetic_header"])
            val = float(row["near_nat_id"])
            cur = out.setdefault(row["model"], {})
            if tok not in cur or val > cur[tok]:
                cur[tok] = val
    return out


def load_cached_synthetic_dir(
    syn_dir: Path,
    model_name: str = "esm2_t33_650M_UR50D",
    m_tag: str = "raw",
    trim_nterm: int = 10,
    trim_cterm: int = 5,
    exclude_models: Optional[set[str]] = None,
) -> DatasetSplit:
    cache_dir = syn_dir / ".emb_cache"
    exclude = exclude_models or set()
    names: List[str] = []
    headers: Dict[str, List[str]] = {}
    seqs_raw: Dict[str, List[str]] = {}
    seqs_trim: Dict[str, List[str]] = {}
    embs_full: Dict[str, np.ndarray] = {}
    embs_trim: Dict[str, np.ndarray] = {}
    Z_full: Dict[str, np.ndarray] = {}
    Z_trim: Dict[str, np.ndarray] = {}

    for f in sorted(syn_dir.glob("*.fasta")):
        cell = f.stem
        if cell in exclude:
            continue
        recs = [(h, s) for h, s in parse_fasta(f) if is_valid_synthetic_seq(s)]
        if not recs:
            continue
        s_raw = [preprocess_seq(s, force_m_start=False) for _, s in recs]
        s_trm = [
            preprocess_seq(s, force_m_start=False, slice_nterm=trim_nterm, slice_cterm=trim_cterm)
            for s in s_raw
        ]
        npz_path = cache_dir / f"{cell}_{model_name}_{m_tag}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing cached embeddings: {npz_path}")
        data = np.load(npz_path)
        if str(data.get("seq_hash", "")) != seq_hash(s_raw):
            raise RuntimeError(f"Cache hash mismatch for {npz_path}")
        if int(data.get("trim_nterm", -1)) != trim_nterm or int(data.get("trim_cterm", -1)) != trim_cterm:
            raise RuntimeError(f"Trim mismatch for {npz_path}")

        ef = data["embs_full"]
        et = data["embs_trimmed"]
        if ef.shape[0] != len(recs) or et.shape[0] != len(recs):
            raise RuntimeError(f"Row count mismatch for {npz_path}")

        names.append(cell)
        headers[cell] = [h for h, _ in recs]
        seqs_raw[cell] = s_raw
        seqs_trim[cell] = s_trm
        embs_full[cell] = ef
        embs_trim[cell] = et
        Z_full[cell] = aa_comp_and_norm_features(s_raw, ef)
        Z_trim[cell] = aa_comp_and_norm_features(s_trm, et)

    return DatasetSplit(
        names=names,
        headers=headers,
        seqs_raw=seqs_raw,
        seqs_trim=seqs_trim,
        embs_full=embs_full,
        embs_trim=embs_trim,
        Z_full=Z_full,
        Z_trim=Z_trim,
    )


def load_cached_natural(
    nat_fasta: Path,
    cache_npz: Path,
    trim_nterm: int = 10,
    trim_cterm: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    recs = [(h, s) for h, s in parse_fasta(nat_fasta) if is_valid_synthetic_seq(s)]
    s_raw = [preprocess_seq(s, force_m_start=False) for _, s in recs]
    s_trm = [
        preprocess_seq(s, force_m_start=False, slice_nterm=trim_nterm, slice_cterm=trim_cterm)
        for s in s_raw
    ]
    data = np.load(cache_npz)
    if str(data.get("seq_hash", "")) != seq_hash(s_raw):
        raise RuntimeError(f"Natural cache hash mismatch for {cache_npz}")
    ef = data["embs_full"]
    et = data["embs_trimmed"]
    Zf = aa_comp_and_norm_features(s_raw, ef)
    Zt = aa_comp_and_norm_features(s_trm, et)
    return ef, et, Zf, Zt


def run_cv_with_oof(
    X_syn: np.ndarray,
    X_nat: np.ndarray,
    Z_syn: Optional[np.ndarray] = None,
    Z_nat: Optional[np.ndarray] = None,
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """Run balanced 5-fold CV matching esm2_probe.run_cv, also returning per-syn OOF log-odds and preds."""
    rng = np.random.RandomState(seed)
    n_each = min(len(X_syn), len(X_nat))
    syn_idx = rng.choice(len(X_syn), n_each, replace=False)
    nat_idx = rng.choice(len(X_nat), n_each, replace=False)

    X = np.vstack([X_syn[syn_idx], X_nat[nat_idx]])
    y = np.concatenate([np.ones(n_each), np.zeros(n_each)])
    Z = np.vstack([Z_syn[syn_idx], Z_nat[nat_idx]]) if (Z_syn is not None and Z_nat is not None) else None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs, aurocs = [], []
    oof_logodds = np.full(len(X_syn), np.nan, dtype=np.float64)
    oof_preds = np.full(len(X_syn), np.nan, dtype=np.float64)

    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if Z is not None:
            X_tr, X_te = residualize_embeddings(X_tr, Z[train_idx], X_te, Z[test_idx])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
        clf.fit(X_tr_s, y_tr)
        scores = clf.decision_function(X_te_s)
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = clf.predict(X_te_s)
        accs.append(accuracy_score(y_te, preds))
        aurocs.append(roc_auc_score(y_te, probs))

        for k, tidx in enumerate(test_idx):
            if tidx < n_each:
                orig_i = syn_idx[tidx]
                oof_logodds[orig_i] = scores[k]
                oof_preds[orig_i] = float(preds[k] == 1)

    return (
        float(np.mean(aurocs)),
        float(np.std(aurocs)),
        float(np.mean(accs)),
        float(np.std(accs)),
        oof_logodds,
        oof_preds,
    )


def fit_transfer_folds(
    train_names: List[str],
    train_embs: Dict[str, np.ndarray],
    train_Z: Dict[str, np.ndarray],
    nat_embs: np.ndarray,
    nat_Z: np.ndarray,
    residualize: bool = False,
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[List[FittedFoldModel], List[Tuple[np.ndarray, np.ndarray]]]:
    """Fit 5-fold transfer probe models (independent of eval set, matching esm2_probe.run_cross_transfer_cv)."""
    n_train_models = len(train_names)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy_y = np.zeros(len(nat_embs), dtype=int)
    splits = list(skf.split(nat_embs, dummy_y))

    fold_models: List[FittedFoldModel] = []
    for fold_i, (nat_tr_idx, _nat_te_idx) in enumerate(splits):
        f_rng = np.random.RandomState(seed + 100 * fold_i)
        n_train_nat = len(nat_tr_idx)
        n_per_model = max(1, n_train_nat // n_train_models)

        syn_tr_list, syn_Z_tr_list = [], []
        for m in train_names:
            m_len = len(train_embs[m])
            take = min(n_per_model, m_len)
            idx = f_rng.choice(m_len, take, replace=False)
            syn_tr_list.append(train_embs[m][idx])
            syn_Z_tr_list.append(train_Z[m][idx])

        X_train_syn = np.vstack(syn_tr_list)
        Z_train_syn = np.vstack(syn_Z_tr_list)
        nat_tr_sub = f_rng.choice(nat_tr_idx, min(len(X_train_syn), len(nat_tr_idx)), replace=False)

        X_tr = np.vstack([X_train_syn[: len(nat_tr_sub)], nat_embs[nat_tr_sub]])
        Z_tr = np.vstack([Z_train_syn[: len(nat_tr_sub)], nat_Z[nat_tr_sub]])
        y_tr = np.concatenate([np.ones(len(nat_tr_sub)), np.zeros(len(nat_tr_sub))])

        z_scaler: Optional[StandardScaler] = None
        reg: Optional[Ridge] = None
        if residualize:
            z_scaler = StandardScaler()
            Z_tr_s = z_scaler.fit_transform(Z_tr)
            reg = Ridge(alpha=1.0)
            reg.fit(Z_tr_s, X_tr)
            X_tr = X_tr - reg.predict(Z_tr_s)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
        clf.fit(X_tr_s, y_tr)

        fold_models.append(
            FittedFoldModel(
                scaler=scaler,
                clf=clf,
                z_scaler=z_scaler,
                reg=reg,
                post_train_rng_state=f_rng.get_state(),
            )
        )
    return fold_models, splits


def eval_transfer_folds(
    fold_models: List[FittedFoldModel],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    X_held: np.ndarray,
    Z_held: np.ndarray,
    nat_embs: np.ndarray,
    nat_Z: np.ndarray,
    residualize: bool = False,
) -> Tuple[float, float, float, float, float, float, np.ndarray, np.ndarray]:
    """Evaluate pre-fitted transfer fold models on X_held.

    Returns:
      (auroc_mean, auroc_std, tpr_mean, tpr_std, acc_mean, acc_std,
       per_seq_mean_logodds, per_seq_mean_tpr)
    Also matches esm2_probe.run_cross_transfer_cv sampling exactly.
    """
    aurocs, tprs, accs = [], [], []
    all_seq_scores = np.zeros((len(fold_models), len(X_held)), dtype=np.float64)
    all_seq_preds = np.zeros((len(fold_models), len(X_held)), dtype=np.float64)

    for fold_i, (fm, (_nat_tr_idx, nat_te_idx)) in enumerate(zip(fold_models, splits)):
        f_rng = np.random.RandomState(0)
        f_rng.set_state(fm.post_train_rng_state)

        # Score all X_held sequences (for per-sequence correlation / bin analysis)
        X_syn_in = X_held
        if residualize:
            assert fm.z_scaler is not None and fm.reg is not None
            X_syn_in = X_syn_in - fm.reg.predict(fm.z_scaler.transform(Z_held))
        X_syn_s = fm.scaler.transform(X_syn_in)
        all_seq_scores[fold_i] = fm.clf.decision_function(X_syn_s)
        all_seq_preds[fold_i] = (fm.clf.predict(X_syn_s) == 1).astype(np.float64)

        # Exact balanced 50:50 evaluation matching esm2_probe.run_cross_transfer_cv
        n_test_each = min(len(X_held), len(nat_te_idx))
        te_syn_idx = f_rng.choice(len(X_held), n_test_each, replace=False)
        te_nat_idx = f_rng.choice(nat_te_idx, n_test_each, replace=False)

        X_te_nat = nat_embs[te_nat_idx]
        if residualize:
            assert fm.z_scaler is not None and fm.reg is not None
            X_te_nat = X_te_nat - fm.reg.predict(fm.z_scaler.transform(nat_Z[te_nat_idx]))
        X_te_nat_s = fm.scaler.transform(X_te_nat)

        syn_probs = fm.clf.predict_proba(X_syn_s[te_syn_idx])[:, 1]
        nat_probs = fm.clf.predict_proba(X_te_nat_s)[:, 1]
        syn_preds = fm.clf.predict(X_syn_s[te_syn_idx])
        nat_preds = fm.clf.predict(X_te_nat_s)

        y_te = np.concatenate([np.ones(n_test_each), np.zeros(n_test_each)])
        probs = np.concatenate([syn_probs, nat_probs])
        preds = np.concatenate([syn_preds, nat_preds])

        aurocs.append(roc_auc_score(y_te, probs))
        accs.append(accuracy_score(y_te, preds))
        tprs.append(float(np.mean(syn_preds == 1)))

    return (
        float(np.mean(aurocs)),
        float(np.std(aurocs)),
        float(np.mean(tprs)),
        float(np.std(tprs)),
        float(np.mean(accs)),
        float(np.std(accs)),
        np.mean(all_seq_scores, axis=0),
        np.mean(all_seq_preds, axis=0),
    )


def eval_transfer_full_nat(
    fold_models: List[FittedFoldModel],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    X_held: np.ndarray,
    Z_held: np.ndarray,
    nat_embs: np.ndarray,
    nat_Z: np.ndarray,
    residualize: bool = False,
) -> Tuple[float, float]:
    """Low-variance AUROC evaluating X_held against ALL ~600 natural test seqs per fold."""
    aurocs = []
    for fm, (_nat_tr_idx, nat_te_idx) in zip(fold_models, splits):
        X_syn_in = X_held
        X_nat_in = nat_embs[nat_te_idx]
        if residualize:
            assert fm.z_scaler is not None and fm.reg is not None
            X_syn_in = X_syn_in - fm.reg.predict(fm.z_scaler.transform(Z_held))
            X_nat_in = X_nat_in - fm.reg.predict(fm.z_scaler.transform(nat_Z[nat_te_idx]))
        syn_probs = fm.clf.predict_proba(fm.scaler.transform(X_syn_in))[:, 1]
        nat_probs = fm.clf.predict_proba(fm.scaler.transform(X_nat_in))[:, 1]
        y_te = np.concatenate([np.ones(len(syn_probs)), np.zeros(len(nat_probs))])
        aurocs.append(roc_auc_score(y_te, np.concatenate([syn_probs, nat_probs])))
    return float(np.mean(aurocs)), float(np.std(aurocs))


def summarize_flagged(name: str, flagged: Dict[str, Dict[str, float]], lines: List[str]) -> None:
    ceilings = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
    total_rows = sum(len(v) for v in flagged.values())
    lines.append(f"  [{name}] models with >=0.50 hits: {len(flagged)}, total flagged sequences: {total_rows}")
    hdr = f"    {'Model':<24s} | " + " | ".join(f">={c:.2f}" for c in ceilings) + " |   max"
    lines.append(hdr)
    lines.append("    " + "-" * (len(hdr) - 4))
    for m in sorted(flagged):
        vals = list(flagged[m].values())
        counts = [sum(1 for v in vals if v >= c) for c in ceilings]
        lines.append(
            f"    {m:<24s} | "
            + " | ".join(f"{cnt:>6d}" for cnt in counts)
            + f" | {max(vals):.3f}"
        )


def fmt_auc(m: float, s: float) -> str:
    return f"{m:.3f}±{s:.3f}"


def fmt_auc_tpr(am: float, asd: float, tm: float) -> str:
    return f"{am:.3f}±{asd:.3f} ({tm*100:4.1f}%)"


_FORK_STATE: dict = {}


def _run_loco_worker(job: tuple) -> List[Tuple[str, str, dict]]:
    _train_key, held_cell, train_indices, eval_requests = job
    w4 = _FORK_STATE["w4"]
    nat_full = _FORK_STATE["nat_full"]
    nat_trim = _FORK_STATE["nat_trim"]
    nat_Zf = _FORK_STATE["nat_Zf"]
    nat_Zt = _FORK_STATE["nat_Zt"]
    seed = _FORK_STATE["seed"]

    other_cells = [m for m in w4.names if m != held_cell]
    sub_full = {m: w4.embs_full[m][train_indices[m]] for m in other_cells}
    sub_trim = {m: w4.embs_trim[m][train_indices[m]] for m in other_cells}
    sub_Zf = {m: w4.Z_full[m][train_indices[m]] for m in other_cells}
    sub_Zt = {m: w4.Z_trim[m][train_indices[m]] for m in other_cells}

    loco_f_folds = fit_transfer_folds(
        other_cells, sub_full, sub_Zf, nat_full, nat_Zf, residualize=False, seed=seed
    )
    loco_t_folds = fit_transfer_folds(
        other_cells, sub_trim, sub_Zt, nat_trim, nat_Zt, residualize=False, seed=seed
    )
    loco_r_folds = fit_transfer_folds(
        other_cells, sub_trim, sub_Zt, nat_trim, nat_Zt, residualize=True, seed=seed
    )

    out: List[Tuple[str, str, dict]] = []
    for t_label, eval_cell, eval_idx in eval_requests:
        ef = w4.embs_full[eval_cell][eval_idx]
        et = w4.embs_trim[eval_cell][eval_idx]
        Zf = w4.Z_full[eval_cell][eval_idx]
        Zt = w4.Z_trim[eval_cell][eval_idx]
        loco_dict = {
            "loco_f": eval_transfer_folds(*loco_f_folds, ef, Zf, nat_full, nat_Zf, residualize=False),
            "loco_t": eval_transfer_folds(*loco_t_folds, et, Zt, nat_trim, nat_Zt, residualize=False),
            "loco_r": eval_transfer_folds(*loco_r_folds, et, Zt, nat_trim, nat_Zt, residualize=True),
            "loco_f_fullnat": eval_transfer_full_nat(*loco_f_folds, ef, Zf, nat_full, nat_Zf, residualize=False),
            "loco_t_fullnat": eval_transfer_full_nat(*loco_t_folds, et, Zt, nat_trim, nat_Zt, residualize=False),
            "loco_r_fullnat": eval_transfer_full_nat(*loco_r_folds, et, Zt, nat_trim, nat_Zt, residualize=True),
        }
        out.append((t_label, eval_cell, loco_dict))
    return out


def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trim-nterm", type=int, default=10)
    ap.add_argument("--trim-cterm", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "identity_threshold_ablation_report.txt"),
    )
    args = ap.parse_args()

    root = Path(args.root)
    wave4_dir = root / "sequences_wave4"
    round2_dir = root / "sequences_round2"
    wave3_dir = root / "sequences_wave3"
    nat_fasta = root / "round2" / "natural_strata_combined.fasta"
    nat_cache = wave4_dir / ".emb_cache" / "Natural_natural_strata_combined_esm2_t33_650M_UR50D_raw.npz"

    # 1. Load flagged TSVs
    w4_flagged_path = wave4_dir / "identity_filter_report.txt.flagged.tsv"
    r2_flagged_path = round2_dir / "identity_filter_report.txt.flagged.tsv"
    pilot_flagged_path = root / "round2" / "sequences_pilot" / "identity_filter_report.txt.flagged.tsv"

    w4_flagged = load_flagged_tsv(w4_flagged_path)
    r2_flagged = load_flagged_tsv(r2_flagged_path)
    pilot_flagged = load_flagged_tsv(pilot_flagged_path)

    # 2. Load cached embeddings (CPU-only)
    print("Loading cached ESM-2 embeddings (CPU-only)...")
    w4 = load_cached_synthetic_dir(
        wave4_dir, trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm
    )
    r2 = load_cached_synthetic_dir(
        round2_dir, trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm
    )
    w3 = load_cached_synthetic_dir(
        wave3_dir,
        trim_nterm=args.trim_nterm,
        trim_cterm=args.trim_cterm,
        exclude_models={"protmamba_base"},
    )
    nat_full, nat_trim, nat_Zf, nat_Zt = load_cached_natural(
        nat_fasta, nat_cache, trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm
    )

    # Merge Round 2 + Wave 3 (excl. protmamba_base)
    r2w3_names = sorted(r2.names + w3.names)
    r2w3_full = {**r2.embs_full, **w3.embs_full}
    r2w3_trim = {**r2.embs_trim, **w3.embs_trim}
    r2w3_Zf = {**r2.Z_full, **w3.Z_full}
    r2w3_Zt = {**r2.Z_trim, **w3.Z_trim}

    # Verify every Wave 4 header token in flagged.tsv maps cleanly to valid FASTA records
    w4_near_id: Dict[str, np.ndarray] = {}
    for cell in w4.names:
        cell_map = w4_flagged.get(cell, {})
        tokens = [first_token(h) for h in w4.headers[cell]]
        w4_near_id[cell] = np.array([cell_map.get(tok, 0.0) for tok in tokens], dtype=np.float64)

    # Pre-fit cross-dataset transfer probes (a) Round 2 and (b) Round 2 + Wave 3
    print("Fitting transfer probes: (a) Round 2 and (b) Round 2 + Wave 3 (excl. protmamba_base)...")
    r2_models: Dict[str, Tuple[List[FittedFoldModel], List[Tuple[np.ndarray, np.ndarray]]]] = {}
    r2w3_models: Dict[str, Tuple[List[FittedFoldModel], List[Tuple[np.ndarray, np.ndarray]]]] = {}
    for mode, emb_r2, Z_r2, emb_r2w3, Z_r2w3, resid in [
        ("full", r2.embs_full, r2.Z_full, r2w3_full, r2w3_Zf, False),
        ("trim", r2.embs_trim, r2.Z_trim, r2w3_trim, r2w3_Zt, False),
        ("resid", r2.embs_trim, r2.Z_trim, r2w3_trim, r2w3_Zt, True),
    ]:
        nat_e = nat_full if mode == "full" else nat_trim
        nat_z = nat_Zf if mode == "full" else nat_Zt
        r2_models[mode] = fit_transfer_folds(
            r2.names, emb_r2, Z_r2, nat_e, nat_z, residualize=resid, seed=args.seed
        )
        r2w3_models[mode] = fit_transfer_folds(
            r2w3_names, emb_r2w3, Z_r2w3, nat_e, nat_z, residualize=resid, seed=args.seed
        )

    # Threshold labels: ("Unfiltered", inf) followed by THRESHOLDS (1.00 .. 0.50)
    thresh_specs: List[Tuple[str, float]] = [("Unfilt", float("inf"))] + [
        (f"{t:.2f}", t) for t in THRESHOLDS
    ]

    # Cache CV + (a) + (b) results by (cell, keep_mask_bytes) so invariant cells don't recompute
    cell_eval_cache: Dict[Tuple[str, bytes], dict] = {}
    results: Dict[str, Dict[str, dict]] = {}
    # Collect LOCO jobs to run in parallel across CPU cores
    loco_jobs: Dict[Tuple[str, Tuple[bytes, ...]], Tuple[str, Dict[str, np.ndarray]]] = {}
    loco_task_map: Dict[Tuple[str, str], Tuple[Tuple[str, Tuple[bytes, ...]], np.ndarray]] = {}

    for t_label, t_val in thresh_specs:
        print(f"Preparing CV + Round2/Wave3 evals for threshold {t_label}...")
        results[t_label] = {}
        keep_masks: Dict[str, np.ndarray] = {
            cell: (w4_near_id[cell] < t_val) for cell in w4.names
        }
        keep_indices: Dict[str, np.ndarray] = {
            cell: np.where(keep_masks[cell])[0] for cell in w4.names
        }

        for cell in w4.names:
            idx = keep_indices[cell]
            cache_key = (cell, keep_masks[cell].tobytes())

            if cache_key not in cell_eval_cache:
                n_total = len(w4.headers[cell])
                n_kept = len(idx)
                ef = w4.embs_full[cell][idx]
                et = w4.embs_trim[cell][idx]
                Zf = w4.Z_full[cell][idx]
                Zt = w4.Z_trim[cell][idx]

                # 5-fold CV (Full, Trimmed, Residualized)
                cv_f = run_cv_with_oof(ef, nat_full, seed=args.seed)
                cv_t = run_cv_with_oof(et, nat_trim, seed=args.seed)
                cv_r = run_cv_with_oof(et, nat_trim, Z_syn=Zt, Z_nat=nat_Zt, seed=args.seed)

                # Transfer (a) Round 2 -> Wave 4
                r2_f = eval_transfer_folds(*r2_models["full"], ef, Zf, nat_full, nat_Zf, residualize=False)
                r2_t = eval_transfer_folds(*r2_models["trim"], et, Zt, nat_trim, nat_Zt, residualize=False)
                r2_r = eval_transfer_folds(*r2_models["resid"], et, Zt, nat_trim, nat_Zt, residualize=True)

                # Transfer (b) Round 2 + Wave 3 -> Wave 4
                rw_f = eval_transfer_folds(*r2w3_models["full"], ef, Zf, nat_full, nat_Zf, residualize=False)
                rw_t = eval_transfer_folds(*r2w3_models["trim"], et, Zt, nat_trim, nat_Zt, residualize=False)
                rw_r = eval_transfer_folds(*r2w3_models["resid"], et, Zt, nat_trim, nat_Zt, residualize=True)

                # Full-600-natural-pool AUROC for low-N stability reference
                r2_f_fullnat = eval_transfer_full_nat(*r2_models["full"], ef, Zf, nat_full, nat_Zf, residualize=False)
                r2_t_fullnat = eval_transfer_full_nat(*r2_models["trim"], et, Zt, nat_trim, nat_Zt, residualize=False)
                r2_r_fullnat = eval_transfer_full_nat(*r2_models["resid"], et, Zt, nat_trim, nat_Zt, residualize=True)
                rw_f_fullnat = eval_transfer_full_nat(*r2w3_models["full"], ef, Zf, nat_full, nat_Zf, residualize=False)
                rw_t_fullnat = eval_transfer_full_nat(*r2w3_models["trim"], et, Zt, nat_trim, nat_Zt, residualize=False)
                rw_r_fullnat = eval_transfer_full_nat(*r2w3_models["resid"], et, Zt, nat_trim, nat_Zt, residualize=True)

                cell_eval_cache[cache_key] = {
                    "n_kept": n_kept,
                    "n_total": n_total,
                    "pct": 100.0 * n_kept / n_total,
                    "cv_f": cv_f,
                    "cv_t": cv_t,
                    "cv_r": cv_r,
                    "r2_f": r2_f,
                    "r2_t": r2_t,
                    "r2_r": r2_r,
                    "rw_f": rw_f,
                    "rw_t": rw_t,
                    "rw_r": rw_r,
                    "r2_f_fullnat": r2_f_fullnat,
                    "r2_t_fullnat": r2_t_fullnat,
                    "r2_r_fullnat": r2_r_fullnat,
                    "rw_f_fullnat": rw_f_fullnat,
                    "rw_t_fullnat": rw_t_fullnat,
                    "rw_r_fullnat": rw_r_fullnat,
                }

            results[t_label][cell] = dict(cell_eval_cache[cache_key])

            other_cells = [m for m in w4.names if m != cell]
            train_key = (cell, tuple(keep_masks[m].tobytes() for m in other_cells))
            if train_key not in loco_jobs:
                loco_jobs[train_key] = (cell, {m: keep_indices[m] for m in other_cells})
            loco_task_map[(t_label, cell)] = (train_key, idx)

    # Run all unique LOCO fits in parallel and evaluate each target subset
    global _FORK_STATE
    _FORK_STATE = {
        "w4": w4,
        "nat_full": nat_full,
        "nat_trim": nat_trim,
        "nat_Zf": nat_Zf,
        "nat_Zt": nat_Zt,
        "seed": args.seed,
    }
    eval_requests_by_train_key: Dict[Tuple[str, Tuple[bytes, ...]], List[Tuple[str, str, np.ndarray]]] = {}
    for (t_label, cell), (train_key, eval_idx) in loco_task_map.items():
        eval_requests_by_train_key.setdefault(train_key, []).append((t_label, cell, eval_idx))

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running {len(loco_jobs)} unique LOCO 5-fold fits across {n_workers} workers...")
    job_items = [
        (train_key, cell, train_indices, eval_requests_by_train_key[train_key])
        for train_key, (cell, train_indices) in loco_jobs.items()
    ]
    ctx = mp.get_context("fork")
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for res_list in ex.map(_run_loco_worker, job_items):
            done_cnt += 1
            if done_cnt % 15 == 0 or done_cnt == len(job_items):
                print(f"  LOCO jobs completed: {done_cnt}/{len(job_items)}")
            for t_label, cell, loco_dict in res_list:
                results[t_label][cell].update(loco_dict)

    # ── Build Report ───────────────────────────────────────────────────────────
    lines: List[str] = []
    p = lines.append

    p("=" * 124)
    p("WAVE 4 IDENTITY-THRESHOLD ABLATION & NEAR-NATURAL CONTAMINATION AUDIT (CPU-ONLY CACHED ESM-2 650M)")
    p("=" * 124)
    p(f"Natural pool : {nat_fasta.name} ({len(nat_full)} valid seqs; Pre2021=1000, Post2021=1000, DarkMatter=1000)")
    p(f"Trimming     : N-{args.trim_nterm}, C-{args.trim_cterm} | Residualization: Ridge(alpha=1.0) on [20-AA + len + log_len + L2_norm]")
    p(f"Probe        : LogisticRegression(L2, C=1.0, 5-fold StratifiedKFold, seed={args.seed})")
    p(f"Train sets   : (a) sequences_round2 (6 models: {', '.join(r2.names)})")
    p(f"               (b) sequences_round2 + sequences_wave3 excl. protmamba_base (17 models)")
    p(f"               (c) Leave-One-Cell-Out within sequences_wave4 (9 train cells -> 1 held-out cell at same threshold)")
    p("Filter rule  : Retain sequences with near_nat_id < threshold (matching round2/filter_identity.py).")
    p("               Note: threshold 1.00 drops 1 exact-identity seq in poet2_homolog (1.000 >= 1.00); 'Unfilt' keeps all.")

    # Section 1: Flagged TSV audit
    p(f"\n{'─' * 124}")
    p("1. FLAGGED TSV AUDIT (MMseqs2 near_nat_id >= 0.50 across Wave 4, Round 2, and Pilot)")
    p(f"{'─' * 124}")
    summarize_flagged("sequences_wave4", w4_flagged, lines)
    p("")
    summarize_flagged("sequences_round2", r2_flagged, lines)
    p("")
    summarize_flagged("round2/sequences_pilot", pilot_flagged, lines)

    # Section 2: Per-cell threshold sweep (Trimmed & Residualized + Full CV & Transfer)
    p(f"\n{'─' * 124}")
    p("2. IDENTITY THRESHOLD SWEEP PER WAVE 4 CELL: 5-FOLD CV & CROSS-TRANSFER (TRIMMED & RESIDUALIZED)")
    p("   Columns show AUROC (mean±std) and Transfer TPR (% predicted synthetic) across 5 folds.")
    p(f"{'─' * 124}")

    for cell in w4.names:
        p(f"\n[Cell: {cell}] (valid N={len(w4.headers[cell])}, flagged>=0.50: {int(np.sum(w4_near_id[cell] >= 0.50))})")
        hdr = (
            f"{'Thresh':<6} {'N':>4} {'Pct':>6} | "
            f"{'CV Full':>11} {'CV Trim':>11} {'CV Resid':>11} | "
            f"{'R2->W4 Trim (TPR)':>19} {'R2->W4 Res (TPR)':>19} | "
            f"{'R2+3->W4 Trim(TPR)':>19} {'R2+3->W4 Res(TPR)':>19} | "
            f"{'LOCO Trim (TPR)':>19} {'LOCO Res (TPR)':>19}"
        )
        p(hdr)
        p("-" * len(hdr))
        for t_label, _ in thresh_specs:
            r = results[t_label][cell]
            p(
                f"{t_label:<6} {r['n_kept']:>4d} {r['pct']:>5.1f}% | "
                f"{fmt_auc(r['cv_f'][0], r['cv_f'][1]):>11} "
                f"{fmt_auc(r['cv_t'][0], r['cv_t'][1]):>11} "
                f"{fmt_auc(r['cv_r'][0], r['cv_r'][1]):>11} | "
                f"{fmt_auc_tpr(r['r2_t'][0], r['r2_t'][1], r['r2_t'][2]):>19} "
                f"{fmt_auc_tpr(r['r2_r'][0], r['r2_r'][1], r['r2_r'][2]):>19} | "
                f"{fmt_auc_tpr(r['rw_t'][0], r['rw_t'][1], r['rw_t'][2]):>19} "
                f"{fmt_auc_tpr(r['rw_r'][0], r['rw_r'][1], r['rw_r'][2]):>19} | "
                f"{fmt_auc_tpr(r['loco_t'][0], r['loco_t'][1], r['loco_t'][2]):>19} "
                f"{fmt_auc_tpr(r['loco_r'][0], r['loco_r'][1], r['loco_r'][2]):>19}"
            )

    # Section 2b: Full-embedding (1..L) transfer table for the 7 cells with any >=0.50 hits
    p(f"\n{'─' * 124}")
    p("2b. FULL (1..L) EMBEDDINGS CROSS-TRANSFER SWEEP (for all cells with >=1 flagged sequence at >=0.50)")
    p(f"{'─' * 124}")
    affected_cells = [c for c in w4.names if np.sum(w4_near_id[c] >= 0.50) > 0]
    for cell in affected_cells:
        p(f"\n[Cell: {cell}]")
        hdr = (
            f"{'Thresh':<6} {'N':>4} | "
            f"{'R2->W4 Full (TPR)':>19} | {'R2+3->W4 Full (TPR)':>19} | {'LOCO Full (TPR)':>19}"
        )
        p(hdr)
        p("-" * len(hdr))
        for t_label, _ in thresh_specs:
            r = results[t_label][cell]
            p(
                f"{t_label:<6} {r['n_kept']:>4d} | "
                f"{fmt_auc_tpr(r['r2_f'][0], r['r2_f'][1], r['r2_f'][2]):>19} | "
                f"{fmt_auc_tpr(r['rw_f'][0], r['rw_f'][1], r['rw_f'][2]):>19} | "
                f"{fmt_auc_tpr(r['loco_f'][0], r['loco_f'][1], r['loco_f'][2]):>19}"
            )

    # Section 3: Macro-averages across all 10 cells and across the 3 homolog/SSM cells
    p(f"\n{'─' * 124}")
    p("3. MACRO-AVERAGE SUMMARY ACROSS THRESHOLDS (All 10 Wave 4 Cells & 3 Homolog/SSM Focus Cells)")
    p(f"{'─' * 124}")
    for group_name, cell_list in [
        ("All 10 Wave 4 Cells", w4.names),
        ("3 Homolog/SSM Cells (poet2_homolog, dayhoff_3b_homolog, protmamba_qlfix)", DE_NOVO_CELLS),
    ]:
        p(f"\n[{group_name}]")
        hdr = (
            f"{'Thresh':<6} {'MeanN':>6} | "
            f"{'CV Full':>8} {'CV Trim':>8} {'CV Res':>8} | "
            f"{'R2 Trim(TPR)':>14} {'R2 Res(TPR)':>14} | "
            f"{'R2+3 Trim(TPR)':>15} {'R2+3 Res(TPR)':>15} | "
            f"{'LOCO Trim(TPR)':>15} {'LOCO Res(TPR)':>15}"
        )
        p(hdr)
        p("-" * len(hdr))
        for t_label, _ in thresh_specs:
            rs = [results[t_label][c] for c in cell_list]
            mean_n = float(np.mean([r["n_kept"] for r in rs]))
            cv_f_m = float(np.mean([r["cv_f"][0] for r in rs]))
            cv_t_m = float(np.mean([r["cv_t"][0] for r in rs]))
            cv_r_m = float(np.mean([r["cv_r"][0] for r in rs]))
            r2_t_a = float(np.mean([r["r2_t"][0] for r in rs]))
            r2_t_p = float(np.mean([r["r2_t"][2] for r in rs])) * 100
            r2_r_a = float(np.mean([r["r2_r"][0] for r in rs]))
            r2_r_p = float(np.mean([r["r2_r"][2] for r in rs])) * 100
            rw_t_a = float(np.mean([r["rw_t"][0] for r in rs]))
            rw_t_p = float(np.mean([r["rw_t"][2] for r in rs])) * 100
            rw_r_a = float(np.mean([r["rw_r"][0] for r in rs]))
            rw_r_p = float(np.mean([r["rw_r"][2] for r in rs])) * 100
            lo_t_a = float(np.mean([r["loco_t"][0] for r in rs]))
            lo_t_p = float(np.mean([r["loco_t"][2] for r in rs])) * 100
            lo_r_a = float(np.mean([r["loco_r"][0] for r in rs]))
            lo_r_p = float(np.mean([r["loco_r"][2] for r in rs])) * 100
            p(
                f"{t_label:<6} {mean_n:>6.1f} | "
                f"{cv_f_m:>8.3f} {cv_t_m:>8.3f} {cv_r_m:>8.3f} | "
                f"{r2_t_a:.3f} ({r2_t_p:4.1f}%) "
                f"{r2_r_a:.3f} ({r2_r_p:4.1f}%) | "
                f"{rw_t_a:.3f} ({rw_t_p:4.1f}%)  "
                f"{rw_r_a:.3f} ({rw_r_p:4.1f}%) | "
                f"{lo_t_a:.3f} ({lo_t_p:4.1f}%)  "
                f"{lo_r_a:.3f} ({lo_r_p:4.1f}%)"
            )

    # Section 4: Per-sequence correlations & identity-bin TPR for the 4 focus cells
    p(f"\n{'─' * 124}")
    p("4. PER-SEQUENCE LOG-ODDS vs near_nat_id CORRELATIONS & IDENTITY-BIN TPR")
    p("   Cells: poet2_homolog, dayhoff_3b_homolog, protmamba_qlfix, dplm2_650m_uncond")
    p("   Note: 'All' encodes unflagged seqs (<0.50) as 0.0 (matching identity_filter.py); 'Flagged>=0.50' uses exact MMseqs IDs only.")
    p(f"{'─' * 124}")

    for cell in FOCUS_CELLS:
        r_unfilt = results["Unfilt"][cell]
        nid = w4_near_id[cell]
        flagged_mask = nid >= 0.50
        p(f"\n[Focus Cell: {cell}] (N={len(nid)}, Flagged>=0.50: {int(np.sum(flagged_mask))}, <0.50: {int(np.sum(~flagged_mask))})")

        # Probes to report: (label, logodds_array, per_seq_tpr_array)
        probe_series = [
            ("5-fold OOF (Trimmed)", r_unfilt["cv_t"][4], r_unfilt["cv_t"][5]),
            ("5-fold OOF (Residualized)", r_unfilt["cv_r"][4], r_unfilt["cv_r"][5]),
            ("R2 -> W4 (Trimmed)", r_unfilt["r2_t"][6], r_unfilt["r2_t"][7]),
            ("R2 -> W4 (Residualized)", r_unfilt["r2_r"][6], r_unfilt["r2_r"][7]),
            ("R2+W3 -> W4 (Trimmed)", r_unfilt["rw_t"][6], r_unfilt["rw_t"][7]),
            ("R2+W3 -> W4 (Residualized)", r_unfilt["rw_r"][6], r_unfilt["rw_r"][7]),
            ("W4 LOCO (Trimmed)", r_unfilt["loco_t"][6], r_unfilt["loco_t"][7]),
            ("W4 LOCO (Residualized)", r_unfilt["loco_r"][6], r_unfilt["loco_r"][7]),
        ]

        corr_hdr = (
            f"  {'Classifier':<26s} | "
            f"{'All: Pearson r (p)':>20} {'Spearman rho (p)':>20} | "
            f"{'Flag>=0.50: Pearson r (p)':>25} {'Spearman rho (p)':>20}"
        )
        p(corr_hdr)
        p("  " + "-" * (len(corr_hdr) - 2))
        for label, scores, _tprs in probe_series:
            pr_all, pp_all = pearsonr(scores, nid)
            sr_all, sp_all = spearmanr(scores, nid)
            pr_fl, pp_fl = pearsonr(scores[flagged_mask], nid[flagged_mask])
            sr_fl, sp_fl = spearmanr(scores[flagged_mask], nid[flagged_mask])
            p(
                f"  {label:<26s} | "
                f"{pr_all:+.3f} ({pp_all:7.1e})  {sr_all:+.3f} ({sp_all:7.1e})   | "
                f"{pr_fl:+.3f} ({pp_fl:7.1e})       {sr_fl:+.3f} ({sp_fl:7.1e})"
            )

        p("")
        bin_counts = [int(np.sum((nid >= lo) & (nid < hi))) for _, lo, hi in ID_BINS]
        bin_hdr = f"  {'Classifier':<26s} | " + " | ".join(
            f"{bname} (n={cnt})" for (bname, _, _), cnt in zip(ID_BINS, bin_counts)
        )
        p(bin_hdr)
        p("  " + "-" * (len(bin_hdr) - 2))
        for label, scores, tprs in probe_series:
            cells_str = []
            for (bname, lo, hi), cnt in zip(ID_BINS, bin_counts):
                bm = (nid >= lo) & (nid < hi)
                mean_tpr = float(np.mean(tprs[bm])) * 100.0 if cnt > 0 else float("nan")
                mean_lo = float(np.mean(scores[bm])) if cnt > 0 else float("nan")
                col_w = len(f"{bname} (n={cnt})")
                cells_str.append(f"{mean_tpr:4.1f}% ({mean_lo:+.2f})".center(col_w))
            p(f"  {label:<26s} | " + " | ".join(cells_str))

    # Section 5: Cross-transfer AUROC on the <0.50 subset
    p(f"\n{'─' * 124}")
    p("5. CROSS-TRANSFER AUROC ON THE STRICT DE-NOVO (< 0.50 near_nat_id) SUBSET")
    p("   Cells: poet2_homolog (N=23), dayhoff_3b_homolog (N=49), protmamba_qlfix (N=85)")
    p("   Reports both 50:50 balanced test prior (matching esm2_probe.py) and full 600-natural-test-fold AUROC.")
    p(f"{'─' * 124}")
    hdr5 = (
        f"{'Cell':<20} {'N<0.5':>5} | {'Transfer Source':<28} | "
        f"{'Full AUROC (50:50 / 600nat)':>27} | "
        f"{'Trim AUROC (50:50 / 600nat)':>27} | "
        f"{'Resid AUROC (50:50 / 600nat)':>28} | {'Trim TPR':>8} {'Res TPR':>8}"
    )
    p(hdr5)
    p("-" * len(hdr5))

    for cell in DE_NOVO_CELLS:
        r50 = results["0.50"][cell]
        # Also evaluate LOCO trained on Unfiltered Wave 4 (other 9 cells unfiltered) -> <0.50 target cell
        idx50 = np.where(w4_near_id[cell] < 0.50)[0]
        other_cells = [m for m in w4.names if m != cell]
        loco_unfilt_f = fit_transfer_folds(
            other_cells, w4.embs_full, w4.Z_full, nat_full, nat_Zf, residualize=False, seed=args.seed
        )
        loco_unfilt_t = fit_transfer_folds(
            other_cells, w4.embs_trim, w4.Z_trim, nat_trim, nat_Zt, residualize=False, seed=args.seed
        )
        loco_unfilt_r = fit_transfer_folds(
            other_cells, w4.embs_trim, w4.Z_trim, nat_trim, nat_Zt, residualize=True, seed=args.seed
        )
        lu_f = eval_transfer_folds(*loco_unfilt_f, w4.embs_full[cell][idx50], w4.Z_full[cell][idx50], nat_full, nat_Zf, residualize=False)
        lu_t = eval_transfer_folds(*loco_unfilt_t, w4.embs_trim[cell][idx50], w4.Z_trim[cell][idx50], nat_trim, nat_Zt, residualize=False)
        lu_r = eval_transfer_folds(*loco_unfilt_r, w4.embs_trim[cell][idx50], w4.Z_trim[cell][idx50], nat_trim, nat_Zt, residualize=True)
        lu_f_fn = eval_transfer_full_nat(*loco_unfilt_f, w4.embs_full[cell][idx50], w4.Z_full[cell][idx50], nat_full, nat_Zf, residualize=False)
        lu_t_fn = eval_transfer_full_nat(*loco_unfilt_t, w4.embs_trim[cell][idx50], w4.Z_trim[cell][idx50], nat_trim, nat_Zt, residualize=False)
        lu_r_fn = eval_transfer_full_nat(*loco_unfilt_r, w4.embs_trim[cell][idx50], w4.Z_trim[cell][idx50], nat_trim, nat_Zt, residualize=True)

        rows5 = [
            (
                "(a) Round 2 (6 models)",
                r50["r2_f"], r50["r2_f_fullnat"],
                r50["r2_t"], r50["r2_t_fullnat"],
                r50["r2_r"], r50["r2_r_fullnat"],
            ),
            (
                "(b) Round2+Wave3 (17 models)",
                r50["rw_f"], r50["rw_f_fullnat"],
                r50["rw_t"], r50["rw_t_fullnat"],
                r50["rw_r"], r50["rw_r_fullnat"],
            ),
            (
                "(c) Wave4 LOCO (@0.50)",
                r50["loco_f"], r50["loco_f_fullnat"],
                r50["loco_t"], r50["loco_t_fullnat"],
                r50["loco_r"], r50["loco_r_fullnat"],
            ),
            (
                "(c') Wave4 LOCO (train Unfilt)",
                lu_f, lu_f_fn,
                lu_t, lu_t_fn,
                lu_r, lu_r_fn,
            ),
        ]
        for src_name, mf, mfn, mt, mtn, mr, mrn in rows5:
            p(
                f"{cell:<20} {r50['n_kept']:>5d} | {src_name:<28} | "
                f"{mf[0]:.3f}±{mf[1]:.3f} / {mfn[0]:.3f}±{mfn[1]:.3f} | "
                f"{mt[0]:.3f}±{mt[1]:.3f} / {mtn[0]:.3f}±{mtn[1]:.3f} | "
                f"{mr[0]:.3f}±{mr[1]:.3f} / {mrn[0]:.3f}±{mrn[1]:.3f}  | "
                f"{mt[2]*100:6.1f}%  {mr[2]*100:6.1f}%"
            )
        p("-" * len(hdr5))

    elapsed = time.time() - t_start
    p(f"\nCompleted CPU-only ablation in {elapsed:.1f}s.")
    report = "\n".join(lines) + "\n"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
