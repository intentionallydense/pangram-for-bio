#!/usr/bin/env python3
"""ESM-2 embedding linear probe: de-confounded synthetic vs natural protein distinguishability.

Fixes & de-confounding controls over the initial study:
  1. Zero natural train/test leakage in Leave-One-Model-Out (LOMO):
     Uses 5-fold stratified CV over the natural pool so each fold's natural test sequences
     are strictly unseen during training and StandardScaler fitting.
  2. Strict class & generator balance in LOMO & Pooled Binary:
     Downsamples training synthetic sequences equally across held-in generators to match
     the training natural count (50:50 train prior and 50:50 test prior).
  3. Symmetric N-terminal & C-terminal trimming (`--trim-nterm 10 --trim-cterm 5`):
     Applies the exact same sequence slicing AND/OR interior token pooling to both natural
     and synthetic sequences, eliminating N-terminal cleavage (`MM...`, `MS...`, `MP...`)
     and `--force-m-start` construct shortcuts.
  4. Symmetric quality filtering (`is_valid_synthetic_seq`):
     Enforces the exact same homopolymer (<=9), entropy (>=2.85), and single-AA (<=0.35)
     bounds on both natural and synthetic sequences.
  5. Stratified Natural Evaluation across 3 disjoint natural strata:
     - `Pre2021_InDist`         (Swiss-Prot <30% ID, disjoint from all synthetic templates)
     - `Post2021_Temporal`      (Post-ESM-2 cutoff >=2021-06, <25% ID to pre-2021 Swiss-Prot)
     - `DarkMatter_Metagenomic` (Post-2023 uncultured/MAG dark matter, <25% ID to Swiss-Prot)
     Tests directly whether a probe trained only on `Pre2021_InDist` natural sequences
     falsely flags unseen `Post2021_Temporal` or `DarkMatter_Metagenomic` natural proteins
     as synthetic (measuring ESM-2 UniRef50 pretraining memorization vs true generator artifacts).
  6. Composition & Norm Residualization (`OLS residualized probe`):
     Regresses out the 20-AA frequencies, sequence length, and embedding L2 norm on each
     training fold before fitting the linear probe, isolating higher-order sequence/structural
     features from bulk amino-acid composition and ESM-2 representation norm.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA, CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta
from construct_normalizer import normalize_construct_seq, sanitize_aa_seq


def extract_stratum(header: str) -> str:
    m = re.search(r"stratum=([^\s]+)", header)
    return m.group(1) if m else "Natural_All"


def preprocess_seq(
    seq: str,
    force_m_start: bool = False,
    slice_nterm: int = 0,
    slice_cterm: int = 0,
    strip_tags: bool = False,
) -> str:
    s = normalize_construct_seq(seq) if strip_tags else sanitize_aa_seq(seq)
    if force_m_start and s:
        s = "M" + s[1:] if not s.startswith("M") else s
    if slice_nterm > 0 or slice_cterm > 0:
        end = len(s) - slice_cterm if slice_cterm > 0 else len(s)
        if end - slice_nterm >= 30:
            s = s[slice_nterm:end]
    return s


def aa_comp_and_norm_features(seqs: List[str], embs: np.ndarray) -> np.ndarray:
    """Compute [20-dim AA composition, length, log(length), embedding L2 norm] per sequence."""
    feats = np.zeros((len(seqs), 23), dtype=np.float64)
    for i, s in enumerate(seqs):
        n = max(1, len(s))
        c = Counter(s)
        for j, aa in enumerate(CANONICAL_AA_STR):
            feats[i, j] = c.get(aa, 0) / n
        feats[i, 20] = float(n)
        feats[i, 21] = float(np.log(n))
    feats[:, 22] = np.linalg.norm(embs, axis=1)
    return feats


def residualize_embeddings(
    X_tr: np.ndarray,
    Z_tr: np.ndarray,
    X_te: np.ndarray,
    Z_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit Ridge regression Z -> X on train fold only, return residuals X - Z @ W."""
    z_scaler = StandardScaler()
    Z_tr_s = z_scaler.fit_transform(Z_tr)
    Z_te_s = z_scaler.transform(Z_te)
    reg = Ridge(alpha=1.0)
    reg.fit(Z_tr_s, X_tr)
    return X_tr - reg.predict(Z_tr_s), X_te - reg.predict(Z_te_s)


@torch.no_grad()
def extract_embeddings_DualPool(
    sequences: List[str],
    get_model,
    device: str = "cuda",
    batch_size: int = 16,
    max_len: int = 512,
    trim_nterm: int = 10,
    trim_cterm: int = 5,
    trim_mode: str = "post_esm",
    rope_buf_n: int = 2,
    rope_buf_c: int = 2,
    strip_tags: Optional[bool] = None,
    already_preprocessed: bool = False,
    cache_path: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract both full-sequence mean-pooled embeddings (1..L) and interior-pooled embeddings
    (`post_esm`: slice after ESM-2; `pre_esm`: slice flanks with RoPE edge buffer before ESM-2)."""
    if trim_mode not in ("post_esm", "pre_esm"):
        raise ValueError(f"Unsupported trim_mode={trim_mode!r}; expected 'post_esm' or 'pre_esm'")
    if strip_tags is None:
        strip_tags = trim_mode == "pre_esm"

    if already_preprocessed:
        work_sequences = [sanitize_aa_seq(s) for s in sequences]
    else:
        work_sequences = [
            normalize_construct_seq(s) if strip_tags else sanitize_aa_seq(s)
            for s in sequences
        ]

    seq_hash = hashlib.sha256("\n".join(work_sequences).encode("utf-8")).hexdigest()[:16]
    if cache_path and cache_path.exists():
        try:
            data = np.load(cache_path)
            cached_mode = str(data["trim_mode"]) if "trim_mode" in data else "post_esm"
            cached_strip = bool(data["strip_tags"]) if "strip_tags" in data else False
            cached_max_len = int(data["max_len"]) if "max_len" in data else 512
            cached_rbn = int(data["rope_buf_n"]) if "rope_buf_n" in data else 2
            cached_rbc = int(data["rope_buf_c"]) if "rope_buf_c" in data else 2
            if (
                str(data.get("seq_hash", "")) == seq_hash
                and int(data.get("trim_nterm", -1)) == trim_nterm
                and int(data.get("trim_cterm", -1)) == trim_cterm
                and cached_mode == trim_mode
                and cached_strip == bool(strip_tags)
                and cached_max_len == max_len
                and (trim_mode == "post_esm" or (cached_rbn == rope_buf_n and cached_rbc == rope_buf_c))
            ):
                print(f"  Loaded cached embeddings ({len(work_sequences)} seqs, {trim_mode}) from {cache_path.name}")
                return data["embs_full"], data["embs_trimmed"]
        except Exception:
            pass

    # Cache miss: load the ESM-2 weights now (lazily, so fully-cached runs
    # never need the weights or network access).
    model, batch_converter = get_model()
    n_layers = model.num_layers
    embs_full = []
    embs_trimmed = []
    for start in range(0, len(work_sequences), batch_size):
        batch_seqs = work_sequences[start : start + batch_size]
        batch_data = [(f"seq_{start+i}", s[:max_len]) for i, s in enumerate(batch_seqs)]
        _, _, batch_tokens = batch_converter(batch_data)
        batch_tokens = batch_tokens.to(device)

        results = model(batch_tokens, repr_layers=[n_layers], return_contacts=False)
        reps = results["representations"][n_layers]  # (B, L+2, D)

        for i, seq in enumerate(batch_seqs):
            seq_len = min(len(seq), max_len)
            # Full sequence tokens: 1 .. seq_len (excludes BOS=0 and EOS=seq_len+1)
            e_full = reps[i, 1 : seq_len + 1].float().mean(dim=0).cpu().numpy()
            embs_full.append(e_full)

            if trim_mode == "post_esm":
                # Symmetric interior window: 1+trim_nterm .. seq_len-trim_cterm (matches >=30 interior rule)
                t_start = 1 + trim_nterm
                t_end = seq_len + 1 - trim_cterm
                if t_end - t_start >= 30:
                    e_trim = reps[i, t_start:t_end].float().mean(dim=0).cpu().numpy()
                else:
                    e_trim = e_full
                embs_trimmed.append(e_trim)

        if trim_mode == "pre_esm":
            trim_batch_data = []
            trim_spans = []
            for i, seq in enumerate(batch_seqs):
                s_cap = seq[:max_len]
                L = len(s_cap)
                t_end = L - trim_cterm if trim_cterm > 0 else L
                if t_end - trim_nterm >= 30:
                    st, en = trim_nterm, t_end
                else:
                    st, en = 0, L
                esm_st = max(0, st - rope_buf_n)
                esm_en = min(L, en + rope_buf_c)
                s_esm = s_cap[esm_st:esm_en]
                tok_off = 1 + (st - esm_st)
                trim_batch_data.append((f"trim_{start+i}", s_esm))
                trim_spans.append((tok_off, en - st))
            _, _, trim_tokens = batch_converter(trim_batch_data)
            trim_tokens = trim_tokens.to(device)
            trim_res = model(trim_tokens, repr_layers=[n_layers], return_contacts=False)
            trim_reps = trim_res["representations"][n_layers]
            for i, (tok_off, L_i) in enumerate(trim_spans):
                e_trim = trim_reps[i, tok_off : tok_off + L_i].float().mean(dim=0).cpu().numpy()
                embs_trimmed.append(e_trim)

        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(work_sequences):
            print(f"  Embedded {min(start + batch_size, len(work_sequences))}/{len(work_sequences)} sequences")

    arr_full = np.array(embs_full, dtype=np.float32)
    arr_trim = np.array(embs_trimmed, dtype=np.float32)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_kw = dict(
            embs_full=arr_full,
            embs_trimmed=arr_trim,
            seq_hash=seq_hash,
            trim_nterm=trim_nterm,
            trim_cterm=trim_cterm,
            max_len=max_len,
        )
        if trim_mode != "post_esm":
            save_kw["trim_mode"] = trim_mode
            save_kw["rope_buf_n"] = rope_buf_n
            save_kw["rope_buf_c"] = rope_buf_c
        if strip_tags:
            save_kw["strip_tags"] = True
        np.savez_compressed(cache_path, **save_kw)
    return arr_full, arr_trim


def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray] = None,
    n_folds: int = 5,
    seed: int = 42,
    C: float = 1.0,
) -> Dict[str, Tuple[float, float]]:
    """5-fold stratified CV. If Z is provided, residualizes X on Z inside each CV fold."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs, aurocs = [], []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if Z is not None:
            X_tr, X_te = residualize_embeddings(X_tr, Z[train_idx], X_te, Z[test_idx])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(max_iter=2000, C=C, solver="lbfgs", random_state=seed)
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = clf.predict(X_te_s)
        accs.append(accuracy_score(y_te, preds))
        aurocs.append(roc_auc_score(y_te, probs))

    return {
        "acc": (float(np.mean(accs)), float(np.std(accs))),
        "auroc": (float(np.mean(aurocs)), float(np.std(aurocs))),
    }


def run_lomo_cv(
    held_out: str,
    model_names: List[str],
    model_embs: Dict[str, np.ndarray],
    model_Z: Dict[str, np.ndarray],
    nat_embs: np.ndarray,
    nat_Z: np.ndarray,
    residualize: bool = False,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Leak-free Leave-One-Model-Out via 5-fold CV over the natural pool.

    On each fold:
      - 80% of natural sequences form the negative training set (n_train_nat).
      - The remaining 20% of natural sequences form the strictly disjoint negative test set (n_test_nat).
      - Training positives are subsampled equally from the N-1 training synthetic models so
        total training positives == n_train_nat (strictly balanced 50:50 training prior).
      - Test positives are subsampled from the held-out synthetic model to match n_test_nat
        (strictly balanced 50:50 test prior).
    """
    rng = np.random.RandomState(seed)
    other_models = [m for m in model_names if m != held_out]
    n_other = len(other_models)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy_y = np.zeros(len(nat_embs), dtype=int)
    accs, aurocs = [], []

    for fold_i, (nat_tr_idx, nat_te_idx) in enumerate(skf.split(nat_embs, dummy_y)):
        f_rng = np.random.RandomState(seed + 100 * fold_i)
        n_train_nat = len(nat_tr_idx)
        n_per_model = n_train_nat // n_other

        syn_tr_list = []
        syn_Z_tr_list = []
        for m in other_models:
            m_len = len(model_embs[m])
            take = min(n_per_model, m_len)
            idx = f_rng.choice(m_len, take, replace=False)
            syn_tr_list.append(model_embs[m][idx])
            syn_Z_tr_list.append(model_Z[m][idx])

        X_train_syn = np.vstack(syn_tr_list)
        Z_train_syn = np.vstack(syn_Z_tr_list)
        # Match natural training count to exact synthetic training count
        nat_tr_sub = nat_tr_idx[: len(X_train_syn)]

        X_tr = np.vstack([X_train_syn, nat_embs[nat_tr_sub]])
        Z_tr = np.vstack([Z_train_syn, nat_Z[nat_tr_sub]])
        y_tr = np.concatenate([np.ones(len(X_train_syn)), np.zeros(len(nat_tr_sub))])

        # Strictly disjoint test set
        X_held = model_embs[held_out]
        Z_held = model_Z[held_out]
        n_test_each = min(len(X_held), len(nat_te_idx))
        te_syn_idx = f_rng.choice(len(X_held), n_test_each, replace=False)
        te_nat_idx = nat_te_idx[:n_test_each]

        X_te = np.vstack([X_held[te_syn_idx], nat_embs[te_nat_idx]])
        Z_te = np.vstack([Z_held[te_syn_idx], nat_Z[te_nat_idx]])
        y_te = np.concatenate([np.ones(n_test_each), np.zeros(n_test_each)])

        if residualize:
            X_tr, X_te = residualize_embeddings(X_tr, Z_tr, X_te, Z_te)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = clf.predict(X_te_s)
        accs.append(accuracy_score(y_te, preds))
        aurocs.append(roc_auc_score(y_te, probs))

    return {
        "acc": (float(np.mean(accs)), float(np.std(accs))),
        "auroc": (float(np.mean(aurocs)), float(np.std(aurocs))),
    }


def run_cross_transfer_cv(
    eval_name: str,
    eval_embs: Dict[str, np.ndarray],
    eval_Z: Dict[str, np.ndarray],
    train_model_names: List[str],
    train_embs: Dict[str, np.ndarray],
    train_Z: Dict[str, np.ndarray],
    nat_embs: np.ndarray,
    nat_Z: np.ndarray,
    residualize: bool = False,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Train probe on balanced `train_embs` vs 80% natural fold; test on unseen `eval_embs[eval_name]` vs 20% natural fold."""
    n_train_models = len(train_model_names)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    dummy_y = np.zeros(len(nat_embs), dtype=int)
    accs, aurocs, tprs = [], [], []

    for fold_i, (nat_tr_idx, nat_te_idx) in enumerate(skf.split(nat_embs, dummy_y)):
        f_rng = np.random.RandomState(seed + 100 * fold_i)
        n_train_nat = len(nat_tr_idx)
        n_per_model = max(1, n_train_nat // n_train_models)

        syn_tr_list, syn_Z_tr_list = [], []
        for m in train_model_names:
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

        X_held = eval_embs[eval_name]
        Z_held = eval_Z[eval_name]
        n_test_each = min(len(X_held), len(nat_te_idx))
        te_syn_idx = f_rng.choice(len(X_held), n_test_each, replace=False)
        te_nat_idx = f_rng.choice(nat_te_idx, n_test_each, replace=False)

        X_te = np.vstack([X_held[te_syn_idx], nat_embs[te_nat_idx]])
        Z_te = np.vstack([Z_held[te_syn_idx], nat_Z[te_nat_idx]])
        y_te = np.concatenate([np.ones(n_test_each), np.zeros(n_test_each)])

        if residualize:
            X_tr, X_te = residualize_embeddings(X_tr, Z_tr, X_te, Z_te)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
        clf.fit(X_tr_s, y_tr)
        probs = clf.predict_proba(X_te_s)[:, 1]
        preds = clf.predict(X_te_s)
        accs.append(accuracy_score(y_te, preds))
        aurocs.append(roc_auc_score(y_te, probs))
        tprs.append(float(np.mean(preds[:n_test_each] == 1)))

    return {
        "acc": (float(np.mean(accs)), float(np.std(accs))),
        "auroc": (float(np.mean(aurocs)), float(np.std(aurocs))),
        "tpr": (float(np.mean(tprs)), float(np.std(tprs))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-dir", required=True)
    ap.add_argument("--eval-dir", default=None, help="Optional held-out synthetic FASTA directory to evaluate transfer on")
    ap.add_argument("--natural", required=True)
    ap.add_argument("--model-name", default="esm2_t33_650M_UR50D")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--force-m-start", action="store_true")
    ap.add_argument("--trim-nterm", type=int, default=10,
                    help="Number of N-terminal residues to strip symmetrically in trimmed mode")
    ap.add_argument("--trim-cterm", type=int, default=5,
                    help="Number of C-terminal residues to strip symmetrically in trimmed mode")
    ap.add_argument("--trim-mode", choices=["post_esm", "pre_esm"], default="post_esm",
                    help="Slice flanks after ESM-2 (`post_esm`, default, keeps legacy .emb_cache) or before ESM-2 (`pre_esm`)")
    ap.add_argument("--strip-tags", dest="strip_tags", action="store_true", default=None,
                    help="Strip terminal cloning tags/leaders before ESM-2 (default: enabled in pre_esm mode)")
    ap.add_argument("--no-strip-tags", dest="strip_tags", action="store_false",
                    help="Disable terminal construct tag stripping")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    syn_dir = Path(args.synthetic_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else syn_dir / ".emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & symmetrically quality-filter synthetic sequences
    model_seqs_raw: Dict[str, List[str]] = {}
    for f in sorted(syn_dir.glob("*.fasta")):
        recs = parse_fasta(f)
        seqs = [s for _, s in recs if is_valid_synthetic_seq(s)]
        model_seqs_raw[f.stem] = seqs
        print(f"  Loaded {len(seqs):>5} valid seqs from {f.name}")

    # 2. Load & symmetrically quality-filter natural sequences (preserving stratum tags)
    nat_recs_raw = parse_fasta(Path(args.natural))
    nat_valid: List[Tuple[str, str]] = [
        (extract_stratum(h), s) for h, s in nat_recs_raw if is_valid_synthetic_seq(s)
    ]
    strata_counts = Counter(st for st, _ in nat_valid)
    print(f"  Natural valid pool: {len(nat_valid)} sequences across strata: {dict(strata_counts)}")

    strip_tags = (args.trim_mode == "pre_esm") if args.strip_tags is None else args.strip_tags

    # Apply symmetric M-start (and optional tag stripping) if requested
    model_seqs: Dict[str, List[str]] = {}
    for name, seqs in model_seqs_raw.items():
        model_seqs[name] = [preprocess_seq(s, force_m_start=args.force_m_start, strip_tags=strip_tags) for s in seqs]
    nat_seqs = [preprocess_seq(s, force_m_start=args.force_m_start, strip_tags=strip_tags) for _, s in nat_valid]
    nat_strata = [st for st, _ in nat_valid]

    # Also prepare sequence strings with N/C-terminal residues stripped for AA composition residualization
    model_seqs_trimmed = {
        name: [preprocess_seq(s, force_m_start=False, slice_nterm=args.trim_nterm, slice_cterm=args.trim_cterm) for s in seqs]
        for name, seqs in model_seqs.items()
    }
    nat_seqs_trimmed = [
        preprocess_seq(s, force_m_start=False, slice_nterm=args.trim_nterm, slice_cterm=args.trim_cterm)
        for s in nat_seqs
    ]

    # 3. Load ESM-2 lazily: only instantiated on the first embedding cache
    #    miss, so a fully-cached run needs neither the weights nor network.
    _model_cache: Dict[str, tuple] = {}

    def get_model():
        if "m" not in _model_cache:
            print(f"\nLoading {args.model_name}...")
            t0 = time.time()
            import esm
            model, alphabet = esm.pretrained.load_model_and_alphabet(args.model_name)
            model = model.to(device).eval()
            batch_converter = alphabet.get_batch_converter()
            _model_cache["m"] = (model, batch_converter)
            print(f"  Model loaded in {time.time() - t0:.1f}s (dim={model.embed_dim})")
        return _model_cache["m"]

    # 4. Extract Dual-Pooled Embeddings (Full 1..L and Symmetric Interior Trimmed 1+trim_nterm .. L-trim_cterm)
    model_names = sorted(model_seqs.keys())
    model_embs_full: Dict[str, np.ndarray] = {}
    model_embs_trim: Dict[str, np.ndarray] = {}
    model_Z_full: Dict[str, np.ndarray] = {}
    model_Z_trim: Dict[str, np.ndarray] = {}

    m_tag = "mstart" if args.force_m_start else "raw"
    if args.trim_mode != "post_esm":
        m_tag = f"{m_tag}_{args.trim_mode}" + ("" if strip_tags else "_nostrip")
    elif strip_tags:
        m_tag = f"{m_tag}_stripped"
    for name in model_names:
        c_path = cache_dir / f"{name}_{args.model_name}_{m_tag}.npz"
        ef, et = extract_embeddings_DualPool(
            model_seqs[name], get_model,
            device=device, batch_size=args.batch_size,
            trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm,
            trim_mode=args.trim_mode,
            strip_tags=strip_tags,
            already_preprocessed=True,
            cache_path=c_path,
        )
        model_embs_full[name] = ef
        model_embs_trim[name] = et
        model_Z_full[name] = aa_comp_and_norm_features(model_seqs[name], ef)
        model_Z_trim[name] = aa_comp_and_norm_features(model_seqs_trimmed[name], et)

    nat_c_path = cache_dir / f"Natural_{Path(args.natural).stem}_{args.model_name}_{m_tag}.npz"
    nat_embs_full, nat_embs_trim = extract_embeddings_DualPool(
        nat_seqs, get_model,
        device=device, batch_size=args.batch_size,
        trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm,
        trim_mode=args.trim_mode,
        strip_tags=strip_tags,
        already_preprocessed=True,
        cache_path=nat_c_path,
    )
    nat_Z_full = aa_comp_and_norm_features(nat_seqs, nat_embs_full)
    nat_Z_trim = aa_comp_and_norm_features(nat_seqs_trimmed, nat_embs_trim)
    emb_dim = nat_embs_full.shape[1]

    # Optional held-out evaluation directory (--eval-dir)
    eval_names: List[str] = []
    eval_embs_full: Dict[str, np.ndarray] = {}
    eval_embs_trim: Dict[str, np.ndarray] = {}
    eval_Z_full: Dict[str, np.ndarray] = {}
    eval_Z_trim: Dict[str, np.ndarray] = {}
    if args.eval_dir:
        eval_dir = Path(args.eval_dir)
        eval_cache = eval_dir / ".emb_cache"
        eval_cache.mkdir(parents=True, exist_ok=True)
        for f in sorted(eval_dir.glob("*.fasta")):
            recs = parse_fasta(f)
            raw_s = [s for _, s in recs if is_valid_synthetic_seq(s)]
            if not raw_s:
                continue
            ename = f.stem
            eval_names.append(ename)
            es = [preprocess_seq(s, force_m_start=args.force_m_start, strip_tags=strip_tags) for s in raw_s]
            es_trim = [
                preprocess_seq(s, force_m_start=False, slice_nterm=args.trim_nterm, slice_cterm=args.trim_cterm)
                for s in es
            ]
            c_path = eval_cache / f"{ename}_{args.model_name}_{m_tag}.npz"
            ef, et = extract_embeddings_DualPool(
                es, get_model,
                device=device, batch_size=args.batch_size,
                trim_nterm=args.trim_nterm, trim_cterm=args.trim_cterm,
                trim_mode=args.trim_mode,
                strip_tags=strip_tags,
                already_preprocessed=True,
                cache_path=c_path,
            )
            eval_embs_full[ename] = ef
            eval_embs_trim[ename] = et
            eval_Z_full[ename] = aa_comp_and_norm_features(es, ef)
            eval_Z_trim[ename] = aa_comp_and_norm_features(es_trim, et)
        eval_names.sort()

    # Organize natural indices by stratum
    stratum_indices: Dict[str, np.ndarray] = defaultdict(list)
    for idx, st in enumerate(nat_strata):
        stratum_indices[st].append(idx)
    stratum_indices = {k: np.array(v, dtype=int) for k, v in stratum_indices.items()}

    rng = np.random.RandomState(args.seed)
    lines: List[str] = []
    p = lines.append

    p("=" * 100)
    p("ESM-2 LINEAR PROBE: DE-CONFOUNDED SYNTHETIC vs NATURAL & LEAVE-ONE-MODEL-OUT STUDY")
    p("=" * 100)
    p(f"\nModel: {args.model_name} ({emb_dim}-dim embeddings)")
    p(f"Classifier: Logistic Regression (L2, C=1.0, 5-fold stratified CV, strictly disjoint train/test)")
    p(f"Natural Pool: {len(nat_seqs)} quality-filtered sequences ({dict(strata_counts)})")
    p(f"Symmetric N/C Trimming: strips first {args.trim_nterm} N-term and last {args.trim_cterm} C-term residues on BOTH Natural & Synthetic (trim_mode={args.trim_mode})")
    p(f"Residualized Mode: projects out [20-AA composition + length + log_length + L2_norm] inside each CV fold")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 1: PER-MODEL BINARY CLASSIFICATION (Full vs N/C-Trimmed vs Residualized)
    # ──────────────────────────────────────────────────────────────────────────
    p(f"\n{'─' * 100}")
    p("1. PER-MODEL BINARY (5-fold CV vs Pooled Stratified Natural Pool)")
    p(f"{'─' * 100}")
    p(f"{'Model':<15} {'N':>5} | {'Full (1..L) AUROC':>18} | {'Trimmed (N-' + str(args.trim_nterm) + ',C-' + str(args.trim_cterm) + ') AUROC':>22} | {'Trim + AA/Norm-Residualized':>27}")
    p("-" * 100)

    per_model_trim_res = {}
    for name in model_names:
        n_each = min(len(model_seqs[name]), len(nat_seqs))
        syn_idx = rng.choice(len(model_seqs[name]), n_each, replace=False)
        nat_idx = rng.choice(len(nat_seqs), n_each, replace=False)
        y = np.concatenate([np.ones(n_each), np.zeros(n_each)])

        # (a) Full 1..L
        X_f = np.vstack([model_embs_full[name][syn_idx], nat_embs_full[nat_idx]])
        res_f = run_cv(X_f, y, seed=args.seed)

        # (b) Symmetric N/C Trimmed
        X_t = np.vstack([model_embs_trim[name][syn_idx], nat_embs_trim[nat_idx]])
        res_t = run_cv(X_t, y, seed=args.seed)
        per_model_trim_res[name] = res_t

        # (c) Symmetric N/C Trimmed + AA Composition & L2-Norm Residualized
        Z_t = np.vstack([model_Z_trim[name][syn_idx], nat_Z_trim[nat_idx]])
        res_r = run_cv(X_t, y, Z=Z_t, seed=args.seed)

        p(
            f"{name:<15} {len(model_seqs[name]):>5} | "
            f"{res_f['auroc'][0]:.3f}±{res_f['auroc'][1]:.3f} ({res_f['acc'][0]:.2f}) | "
            f"{res_t['auroc'][0]:.3f}±{res_t['auroc'][1]:.3f} ({res_t['acc'][0]:.2f})     | "
            f"{res_r['auroc'][0]:.3f}±{res_r['auroc'][1]:.3f} (Acc {res_r['acc'][0]:.3f})"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 2: NATURAL STRATIFICATION (In-Dist Pre-2021 vs Temporal Holdout vs Dark Matter)
    # ──────────────────────────────────────────────────────────────────────────
    if len(stratum_indices) > 1:
        p(f"\n{'─' * 100}")
        p("2. NATURAL STRATUM ABLATION (Trimmed N-10/C-5 Embeddings: Per-Model AUROC vs Each Natural Stratum)")
        p("   - Pre2021_InDist        : Swiss-Prot <30% ID, disjoint from all synthetic conditioning templates")
        p("   - Post2021_Temporal     : Created >=2021-06 (post-ESM-2 training cutoff), <25% ID to Pre-2021 Swiss-Prot")
        p("   - DarkMatter_Metagenomic: Post-2023 uncultured/MAG unannotated proteins, <25% ID to Swiss-Prot")
        p(f"{'─' * 100}")
        s_names = [
            s
            for s in ["Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic", "Excised_Domains"]
            if s in stratum_indices
        ]
        hdr = f"{'Model':<15} | " + " | ".join(f"{sn:<24}" for sn in s_names)
        p(hdr)
        p("-" * len(hdr))
        for name in model_names:
            row_parts = []
            for sn in s_names:
                s_idx_pool = stratum_indices[sn]
                n_each = min(len(model_embs_trim[name]), len(s_idx_pool))
                syn_i = rng.choice(len(model_embs_trim[name]), n_each, replace=False)
                nat_i = rng.choice(s_idx_pool, n_each, replace=False)
                X_s = np.vstack([model_embs_trim[name][syn_i], nat_embs_trim[nat_i]])
                y_s = np.concatenate([np.ones(n_each), np.zeros(n_each)])
                r_s = run_cv(X_s, y_s, seed=args.seed)
                row_parts.append(f"{r_s['auroc'][0]:.3f}±{r_s['auroc'][1]:.3f} (Acc {r_s['acc'][0]:.2f})")
            p(f"{name:<15} | " + " | ".join(f"{rp:<24}" for rp in row_parts))

        # Cross-stratum generalization test: Train ONLY on Pre2021_InDist vs Synthetic, evaluate on unseen Temporal & DarkMatter
        if "Pre2021_InDist" in stratum_indices:
            p(f"\n{'─' * 100}")
            p("2b. ESM-2 PRETRAINING MEMORIZATION TEST (Train Probe on Pre2021_InDist ONLY -> Test on Unseen Natural Strata)")
            p("    Asks: Does a probe trained against Pre-2021 Swiss-Prot falsely flag unseen Post-2021 or Dark-Matter naturals as synthetic?")
            p(f"{'─' * 100}")
            indist_idx = stratum_indices["Pre2021_InDist"]
            other_strata = [s for s in s_names if s != "Pre2021_InDist"]
            p(f"{'Model':<15} | {'InDist Test AUROC':>18} | " + " | ".join(f"{osn + ' AUROC (Spec.)':>28}" for osn in other_strata))
            p("-" * 100)
            for name in model_names:
                X_syn = model_embs_trim[name]
                # Balance 80/20 split to min(len(X_syn), len(indist_idx)) so te_syn_i is never empty when N_syn=200!
                n_avail = min(len(X_syn), len(indist_idx))
                n_tr = int(0.8 * n_avail)
                perm = rng.permutation(len(indist_idx))
                tr_nat_i = indist_idx[perm[:n_tr]]
                te_nat_ind = indist_idx[perm[n_tr:n_avail]]

                syn_perm = rng.permutation(len(X_syn))
                tr_syn_i = syn_perm[:n_tr]
                te_syn_i = syn_perm[n_tr:n_avail]

                X_tr = np.vstack([X_syn[tr_syn_i], nat_embs_trim[tr_nat_i]])
                y_tr = np.concatenate([np.ones(len(tr_syn_i)), np.zeros(len(tr_nat_i))])
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=args.seed)
                clf.fit(X_tr_s, y_tr)

                # Evaluate on held-out Pre2021_InDist
                X_te_ind = np.vstack([X_syn[te_syn_i], nat_embs_trim[te_nat_ind]])
                y_te_ind = np.concatenate([np.ones(len(te_syn_i)), np.zeros(len(te_nat_ind))])
                probs_ind = clf.predict_proba(scaler.transform(X_te_ind))[:, 1]
                auc_ind = roc_auc_score(y_te_ind, probs_ind)

                extra_cols = []
                for osn in other_strata:
                    os_idx = stratum_indices[osn]
                    X_te_os = np.vstack([X_syn[te_syn_i], nat_embs_trim[os_idx]])
                    y_te_os = np.concatenate([np.ones(len(te_syn_i)), np.zeros(len(os_idx))])
                    X_te_os_s = scaler.transform(X_te_os)
                    probs_os = clf.predict_proba(X_te_os_s)[:, 1]
                    preds_os = clf.predict(X_te_os_s)
                    auc_os = roc_auc_score(y_te_os, probs_os)
                    # Specificity on the unseen natural stratum (fraction correctly called Natural=0)
                    nat_spec = float(np.mean(preds_os[len(te_syn_i) :] == 0))
                    extra_cols.append(f"{auc_os:.3f} (Nat Spec {nat_spec*100:4.1f}%)")
                p(f"{name:<15} | {auc_ind:>18.3f} | " + " | ".join(f"{ec:>28}" for ec in extra_cols))

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 3: POOLED BINARY (Balanced across all models vs Stratified Natural)
    # ──────────────────────────────────────────────────────────────────────────
    p(f"\n{'─' * 100}")
    p("3. POOLED BINARY: All Synthetic Models (equally weighted) vs Stratified Natural (5-fold CV)")
    p(f"{'─' * 100}")
    n_per_m = max(1, len(nat_seqs) // len(model_names))
    pooled_syn_full, pooled_syn_trim, pooled_Z_trim = [], [], []
    for name in model_names:
        take = min(n_per_m, len(model_embs_trim[name]))
        idx = rng.choice(len(model_embs_trim[name]), take, replace=False)
        pooled_syn_full.append(model_embs_full[name][idx])
        pooled_syn_trim.append(model_embs_trim[name][idx])
        pooled_Z_trim.append(model_Z_trim[name][idx])

    X_pf = np.vstack(pooled_syn_full)
    X_pt = np.vstack(pooled_syn_trim)
    Z_pt = np.vstack(pooled_Z_trim)
    nat_sub = rng.choice(len(nat_seqs), min(len(X_pt), len(nat_seqs)), replace=False)
    X_pf = X_pf[: len(nat_sub)]
    X_pt = X_pt[: len(nat_sub)]
    Z_pt = Z_pt[: len(nat_sub)]
    y_pool = np.concatenate([np.ones(len(X_pt)), np.zeros(len(X_pt))])

    res_pf = run_cv(np.vstack([X_pf, nat_embs_full[nat_sub]]), y_pool, seed=args.seed)
    res_pt = run_cv(np.vstack([X_pt, nat_embs_trim[nat_sub]]), y_pool, seed=args.seed)
    res_pr = run_cv(np.vstack([X_pt, nat_embs_trim[nat_sub]]), y_pool, Z=np.vstack([Z_pt, nat_Z_trim[nat_sub]]), seed=args.seed)

    p(f"  Full Embeddings (1..L)                 : AUROC {res_pf['auroc'][0]:.3f}±{res_pf['auroc'][1]:.3f}  Acc {res_pf['acc'][0]:.3f}±{res_pf['acc'][1]:.3f}")
    p(f"  Symmetric N/C-Trimmed (N-{args.trim_nterm}, C-{args.trim_cterm})        : AUROC {res_pt['auroc'][0]:.3f}±{res_pt['auroc'][1]:.3f}  Acc {res_pt['acc'][0]:.3f}±{res_pt['acc'][1]:.3f}")
    p(f"  Trimmed + AA/Length/Norm Residualized  : AUROC {res_pr['auroc'][0]:.3f}±{res_pr['auroc'][1]:.3f}  Acc {res_pr['acc'][0]:.3f}±{res_pr['acc'][1]:.3f}")

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 4: DE-CONFOUNDED LEAVE-ONE-MODEL-OUT (LOMO) GENERALISATION
    # ──────────────────────────────────────────────────────────────────────────
    p(f"\n{'─' * 100}")
    p("4. DE-CONFOUNDED LEAVE-ONE-MODEL-OUT (5-fold CV over disjoint natural splits, 50:50 balanced train & test)")
    p(f"{'─' * 100}")
    p(f"{'Held-out model':<15} | {'Full (1..L) LOMO':>18} | {'Trimmed (N-' + str(args.trim_nterm) + ',C-' + str(args.trim_cterm) + ') LOMO':>22} | {'Trim + AA/Norm-Residualized LOMO':>32}")
    p("-" * 100)

    for held_out in model_names:
        lomo_f = run_lomo_cv(
            held_out, model_names, model_embs_full, model_Z_full, nat_embs_full, nat_Z_full,
            residualize=False, seed=args.seed,
        )
        lomo_t = run_lomo_cv(
            held_out, model_names, model_embs_trim, model_Z_trim, nat_embs_trim, nat_Z_trim,
            residualize=False, seed=args.seed,
        )
        lomo_r = run_lomo_cv(
            held_out, model_names, model_embs_trim, model_Z_trim, nat_embs_trim, nat_Z_trim,
            residualize=True, seed=args.seed,
        )
        p(
            f"{held_out:<15} | "
            f"{lomo_f['auroc'][0]:.3f}±{lomo_f['auroc'][1]:.3f} ({lomo_f['acc'][0]:.2f}) | "
            f"{lomo_t['auroc'][0]:.3f}±{lomo_t['auroc'][1]:.3f} ({lomo_t['acc'][0]:.2f})     | "
            f"{lomo_r['auroc'][0]:.3f}±{lomo_r['auroc'][1]:.3f} (Acc {lomo_r['acc'][0]:.3f})"
        )

    # ──────────────────────────────────────────────────────────────────────────
    # SECTION 5: CROSS-DATASET TRANSFER (Train on --synthetic-dir -> Test on --eval-dir)
    # ──────────────────────────────────────────────────────────────────────────
    if eval_names:
        p(f"\n{'─' * 100}")
        p(f"5. CROSS-DATASET TRANSFER: Train on {syn_dir.name} ({len(model_names)} models) -> Test on Held-Out {Path(args.eval_dir).name}")
        p(f"{'─' * 100}")
        p(f"{'Eval Cell':<22} {'N':>4} | {'Full Transfer AUROC':>21} | {'Trimmed Transfer AUROC (TPR)':>30} | {'Residualized Transfer AUROC (TPR)':>33}")
        p("-" * 118)
        for ename in eval_names:
            tr_f = run_cross_transfer_cv(
                ename, eval_embs_full, eval_Z_full,
                model_names, model_embs_full, model_Z_full,
                nat_embs_full, nat_Z_full, residualize=False, seed=args.seed,
            )
            tr_t = run_cross_transfer_cv(
                ename, eval_embs_trim, eval_Z_trim,
                model_names, model_embs_trim, model_Z_trim,
                nat_embs_trim, nat_Z_trim, residualize=False, seed=args.seed,
            )
            tr_r = run_cross_transfer_cv(
                ename, eval_embs_trim, eval_Z_trim,
                model_names, model_embs_trim, model_Z_trim,
                nat_embs_trim, nat_Z_trim, residualize=True, seed=args.seed,
            )
            p(
                f"{ename:<22} {len(eval_embs_trim[ename]):>4} | "
                f"{tr_f['auroc'][0]:.3f}±{tr_f['auroc'][1]:.3f} ({tr_f['acc'][0]:.2f})  | "
                f"{tr_t['auroc'][0]:.3f}±{tr_t['auroc'][1]:.3f} (TPR {tr_t['tpr'][0]*100:4.1f}%)   | "
                f"{tr_r['auroc'][0]:.3f}±{tr_r['auroc'][1]:.3f} (TPR {tr_r['tpr'][0]*100:4.1f}%)"
            )

    # Overall ranking by de-confounded (Symmetric N/C-trimmed) AUROC
    p(f"\n{'=' * 100}")
    p("RANKING: most natural-like -> most distinguishable (De-confounded Symmetric N/C-Trimmed ESM-2 AUROC)")
    p(f"{'=' * 100}")
    ranked = sorted(per_model_trim_res.items(), key=lambda x: x[1]["auroc"][0])
    for i, (name, res) in enumerate(ranked, 1):
        auroc = res["auroc"][0]
        verdict = (
            "indistinguishable" if auroc < 0.55 else
            "near-indistinguishable" if auroc < 0.62 else
            "weakly distinguishable" if auroc < 0.72 else
            "moderately distinguishable" if auroc < 0.82 else
            "strongly distinguishable" if auroc < 0.95 else
            "trivially distinguishable"
        )
        p(f"  {i}. {name:<16s}  AUROC {auroc:.3f}±{res['auroc'][1]:.3f}  ->  {verdict}")

    report = "\n".join(lines) + "\n"
    print("\n" + report)

    out_path = Path(args.out) if args.out else Path(args.synthetic_dir) / "esm2_probe_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
