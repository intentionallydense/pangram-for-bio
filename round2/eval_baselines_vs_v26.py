#!/usr/bin/env python3
"""Apples-to-apples evaluation of PerTokenDetector v2.6 against:
  1. Classical statistical / sequence-composition / k-mer baselines (zero PLM):
     - Length + Shannon entropy + homopolymer run (`stat_len_ent`)
     - Round-2 Gaussian Naive Bayes on 27-d [20-AA + 7 scalars] (`stat_nb27`)
     - Round-2 Dipeptide Nearest-Centroid Cosine on 400-d (`stat_dipep_nc`)
     - LogisticRegression on 27-d [20-AA + 7 scalars] (`stat_logreg27`)
     - HistGradientBoosting on 27-d (`stat_hgb27` on Fold-0 Part-B; `stat_hgb27_v26` on full v2.6 pool)
     - LogisticRegression on 427-d [20-AA + 400-dipeptides + 7 scalars] (`stat_logreg427`)
     - HistGradientBoosting on 427-d (`stat_hgb427_v26` on full v2.6 pool)
  2. "Untrained ESM-2" under all three scientific definitions:
     - (A) Random-weights (unpretrained) ESM-2 Transformer (`esm2_rand_init_t6`):
           fair-esm ESM2 RoPE Transformer with random unpretrained weights + LogisticRegression probe.
     - (B) Zero-shot pretrained ESM-2 (zero synthetic labels; natural-only anomaly):
           `esm2_zeroshot_off33` (Layer-33 off-manifold residual fit strictly on Fold-0 Pre2021_InDist naturals)
           and `esm2_zeroshot_mahal` (L24+L33 natural-only PCA64 Mahalanobis + off-manifold residual).
     - (C) Frozen pretrained ESM-2 (backbone un-finetuned; supervised probe / MLP head):
           `trim` (L33 linear probe), `L6_12_24_33` (4-layer frozen probe), `v21_fused`, `v26_head16_frozen`.
  3. Fine-tuned v2.6 LoRA ESM-2 (`lora_r32_qkv_wise`, `lora_r32_qkv_ffn_bestep`).

All modes are evaluated on the exact Fold-0 Part-B test split (2,400 naturals across 4 strata +
3,064 synthetics across 31 cells) and the unseen Wave-5.5 hard-evader holdout (2,682 synthetics
across 13 cells, <25% sequence identity to training synthetics and 12k naturals), using the exact
`pre_esm` interior (`N-10/C-5` after `ConstructNormalizer`) sequence views from `train_lora_detector_v2_6.py`.
"""
from __future__ import annotations

import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import esm
import numpy as np
import torch
from esm.model.esm2 import ESM2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import train_pertoken_detector as base
import train_lora_detector_v2_6 as v26

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(CANONICAL_AA)}
SEED = base.SEED


def extract_stat_features_427(seqs: Sequence[str]) -> np.ndarray:
    """Extract [20-AA (0..19), 7 scalars (20..26), 400 dipeptides (27..426)] on interior sequences.
    7 scalars match `natural_vs_synthetic.py --drop-m-start-feature`:
      [length, log_length, shannon_entropy, max_homopolymer, cysteine_frac, charge_balance, alphabet_coverage].
    """
    N = len(seqs)
    out = np.zeros((N, 427), dtype=np.float32)
    for idx, s in enumerate(seqs):
        n = len(s)
        if n == 0:
            continue
        inv_n = 1.0 / n
        cnt = Counter(s)
        ent = 0.0
        for aa, c in cnt.items():
            p = c * inv_n
            if p > 0.0:
                ent -= p * math.log2(p)
            j = AA_INDEX.get(aa)
            if j is not None:
                out[idx, j] = p

        best_run = cur_run = 1
        inv_dp = 1.0 / max(1, n - 1)
        prev_i = AA_INDEX.get(s[0], -1)
        for k in range(1, n):
            ch = s[k]
            if ch == s[k - 1]:
                cur_run += 1
                if cur_run > best_run:
                    best_run = cur_run
            else:
                cur_run = 1
            cur_i = AA_INDEX.get(ch, -1)
            if prev_i >= 0 and cur_i >= 0:
                out[idx, 27 + prev_i * 20 + cur_i] += inv_dp
            prev_i = cur_i

        pos = cnt.get("K", 0) + cnt.get("R", 0)
        neg = cnt.get("D", 0) + cnt.get("E", 0)
        out[idx, 20] = float(n)
        out[idx, 21] = math.log(n)
        out[idx, 22] = ent
        out[idx, 23] = float(best_run)
        out[idx, 24] = cnt.get("C", 0) * inv_n
        out[idx, 25] = (pos - neg) * inv_n
        out[idx, 26] = len(cnt) / 20.0
    return out


def nearest_centroid_cosine_scores(X_tr: np.ndarray, y_tr: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    """Match `natural_vs_synthetic.py` dipeptide nearest-centroid cosine score:
    score = cos_sim(x, mu_syn) - cos_sim(x, mu_nat).
    """
    mu_syn = X_tr[y_tr == 1].mean(axis=0, dtype=np.float64)
    mu_nat = X_tr[y_tr == 0].mean(axis=0, dtype=np.float64)
    mu_syn /= max(1e-12, float(np.linalg.norm(mu_syn)))
    mu_nat /= max(1e-12, float(np.linalg.norm(mu_nat)))
    norms = np.maximum(1e-12, np.linalg.norm(X_eval.astype(np.float64), axis=1))
    sim_syn = (X_eval @ mu_syn) / norms
    sim_nat = (X_eval @ mu_nat) / norms
    return (sim_syn - sim_nat).astype(np.float32)


@torch.no_grad()
def extract_random_init_esm2_embeddings(
    view_specs_sub: Sequence[Tuple[str, str, int]],
    seed: int = 42,
    num_layers: int = 6,
    embed_dim: int = 320,
    attention_heads: int = 20,
    batch_size: int = 64,
) -> np.ndarray:
    """Run fair-esm ESM2 (RoPE + MHSA + FFN + LayerNorm) with RANDOM UNPRETRAINED weights
    and exact `pre_esm` interior pooling (`pad_left` trim matching `esm2_probe.py`).
    """
    torch.manual_seed(seed)
    alphabet = esm.Alphabet.from_architecture("ESM-1b")
    batch_converter = alphabet.get_batch_converter()
    model = ESM2(
        num_layers=num_layers,
        embed_dim=embed_dim,
        attention_heads=attention_heads,
        alphabet=alphabet,
        token_dropout=False,
    ).eval().to(torch.bfloat16)

    N = len(view_specs_sub)
    out_mean = np.zeros((N, embed_dim), dtype=np.float32)
    out_std = np.zeros((N, embed_dim), dtype=np.float32)

    order = np.argsort([len(vs[0]) for vs in view_specs_sub])[::-1]
    t0 = time.time()
    for start in range(0, N, batch_size):
        batch_idx = order[start : start + batch_size]
        data = [(str(i), view_specs_sub[int(i)][0][:510]) for i in batch_idx]
        _, _, toks = batch_converter(data)
        res = model(toks, repr_layers=[num_layers], return_contacts=False)
        reps = res["representations"][num_layers].float()  # [B, T, D]
        for b_pos, orig_i in enumerate(batch_idx):
            esm_in, s_int, pad_left = view_specs_sub[int(orig_i)]
            eff_len = min(len(esm_in), 510)
            st_tok = 1 + min(pad_left, max(0, eff_len - 1))
            en_tok = min(1 + eff_len, st_tok + max(1, len(s_int)))
            if en_tok <= st_tok:
                st_tok, en_tok = 1, 1 + max(1, eff_len)
            seg = reps[b_pos, st_tok:en_tok]
            out_mean[int(orig_i)] = seg.mean(dim=0).numpy()
            out_std[int(orig_i)] = seg.std(dim=0, unbiased=False).numpy()
        if (start // batch_size) % 30 == 0 or start + batch_size >= N:
            done = min(N, start + batch_size)
            print(f"  [Random-Init ESM2 t{num_layers}] {done}/{N} seqs ({time.time() - t0:.1f}s)", flush=True)
    return np.hstack([out_mean, out_std])


def load_tsv_logits(oof_path: Path, w55_path: Path, mode: str, n_rows: int, n_locked: int) -> np.ndarray:
    arr = np.full(n_rows, np.nan, dtype=np.float32)
    with open(oof_path, encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        col = hdr.index(f"logit_{mode}")
        gi_col = hdr.index("global_idx")
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            gi = int(parts[gi_col])
            arr[gi] = float(parts[col])
    with open(w55_path, encoding="utf-8") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        col = hdr.index(f"ens_logit_{mode}")
        for idx, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            arr[n_locked + idx] = float(parts[col])
    return arr


def main() -> None:
    t_all = time.time()
    print("[1/5] Loading exact v2.6 sequences, Fold-0 split, and pre_esm interior views...", flush=True)
    nat_fasta = base.resolve_default_natural_fasta(None)
    wave5_dir = REPO_ROOT / "sequences_wave5_filtered"
    wave55_dir = REPO_ROOT / "sequences_wave55_filtered"
    aux_nat_path = v26.resolve_aux_natural_fasta(None)
    wave6_dir = v26.resolve_wave6_dir(None)
    caps_by_stratum, fallback_cap = v26.parse_aux_nat_caps(v26.DEFAULT_V26_AUX_NAT_CAPS_STR, 1800)

    cells, nat = base.load_pertoken_benchmark_sequences(nat_fasta, wave5_dir=wave5_dir)
    clean_names = list(cells.keys())
    base.filter_wave3_near_nat_90(cells)

    seen_locked = set(nat.seqs)
    for cd in cells.values():
        seen_locked.update(cd.seqs)

    w55_pools = base.load_wave55_auxiliary_pool(wave55_dir, cells, holdout_frac=0.15, extra_seen=seen_locked)
    w55_cell_names = [c for _, c, _ in base.WAVE55_AUX_SPECS if c in w55_pools]

    seen_plus_w55 = set(seen_locked)
    for wp in w55_pools.values():
        seen_plus_w55.update(wp.mine_seqs)
        seen_plus_w55.update(wp.eval_seqs)

    aux_nat_pools = v26.load_aux_natural_mining_pool_v26(
        aux_nat_path, caps_by_stratum=caps_by_stratum, fallback_cap=fallback_cap, extra_seen=seen_plus_w55
    )
    seen_plus_aux = set(seen_plus_w55)
    for ap in aux_nat_pools.values():
        seen_plus_aux.update(ap.seqs)

    wave6_pools = v26.load_wave6_training_pool(wave6_dir, cells=cells, cap_per_cell=0, extra_seen=seen_plus_aux)

    all_seqs: List[str] = list(nat.seqs)
    nat_global_idx = np.arange(len(nat.seqs), dtype=np.int64)
    cell_global_offsets: Dict[str, np.ndarray] = {}
    cur = len(all_seqs)
    for name in clean_names:
        s_list = cells[name].seqs
        cell_global_offsets[name] = np.arange(cur, cur + len(s_list), dtype=np.int64)
        all_seqs.extend(s_list)
        cur += len(s_list)
    n_locked_benchmark = cur

    w55_mine_offsets: Dict[str, np.ndarray] = {}
    w55_eval_offsets: Dict[str, np.ndarray] = {}
    for cname in w55_cell_names:
        wp = w55_pools[cname]
        w55_mine_offsets[cname] = np.arange(cur, cur + len(wp.mine_seqs), dtype=np.int64)
        all_seqs.extend(wp.mine_seqs)
        cur += len(wp.mine_seqs)
        w55_eval_offsets[cname] = np.arange(cur, cur + len(wp.eval_seqs), dtype=np.int64)
        all_seqs.extend(wp.eval_seqs)
        cur += len(wp.eval_seqs)
    w55_all_eval_global = np.concatenate([w55_eval_offsets[c] for c in w55_cell_names if len(w55_eval_offsets[c]) > 0])

    aux_nat_offsets: Dict[str, np.ndarray] = {}
    for st_n, ap in aux_nat_pools.items():
        aux_nat_offsets[st_n] = np.arange(cur, cur + len(ap.seqs), dtype=np.int64)
        all_seqs.extend(ap.seqs)
        cur += len(ap.seqs)

    wave6_offsets: Dict[str, np.ndarray] = {}
    for cname, w6p in wave6_pools.items():
        wave6_offsets[cname] = np.arange(cur, cur + len(w6p.mine_seqs), dtype=np.int64)
        all_seqs.extend(w6p.mine_seqs)
        cur += len(w6p.mine_seqs)

    view_specs, _ = base.plan_two_view_inputs(
        all_seqs, trim_mode="pre_esm", crop_jitter_prob=0.35, seed=SEED, strip_tags=True
    )

    # Load midlayer activation artifact (29,980 benchmark + W5.5 stress rows)
    act_pt = torch.load(
        SCRIPT_DIR / "checkpoints" / "v2_6_eval_L6_L12_activations.pt", map_location="cpu", weights_only=False
    )
    target_globals = act_pt["global_idx"]
    if isinstance(target_globals, torch.Tensor):
        target_globals = target_globals.numpy()
    N_rows = len(target_globals)
    assert N_rows == n_locked_benchmark + len(w55_all_eval_global)

    nat_folds = base.get_nat_folds(nat, n_folds=5, seed=SEED)
    syn_folds = base.per_cell_folds(cells, clean_names, n_folds=5, seed=SEED)
    nat_tr0, nat_te0 = nat_folds[0]

    # Exact Fold-0 tiered Part-B training anchor (matching `train_lora_detector_v2_6.py` line 3425)
    rng_f0 = np.random.RandomState(SEED)
    tr_sub0 = {n: syn_folds[n][0][0] for n in clean_names}
    syn_tr0_tiered = base.sample_weighted_cell_indices(
        clean_names, cells, cell_global_offsets, 0, rng_f0,
        subset_indices=tr_sub0, sampling_mode="tiered", n_folds=5,
    )
    syn_tr0_all = np.concatenate([cell_global_offsets[n][syn_folds[n][0][0]] for n in clean_names])
    nat_tr0_global = nat_global_idx[nat_tr0]
    nat_te0_global = nat_global_idx[nat_te0]

    # Full expanded v2.6 Fold-0 candidate training pool (Fold-0 Part-B + W5.5 mine + W6 mine + AuxV26 nat)
    v26_syn_tr_global = np.concatenate(
        [syn_tr0_all]
        + [w55_mine_offsets[c] for c in w55_cell_names]
        + [wave6_offsets[c] for c in wave6_offsets]
    )
    v26_nat_tr_global = np.concatenate([nat_tr0_global] + [aux_nat_offsets[s] for s in aux_nat_offsets])

    # Verify strict zero overlap between v26_syn_tr_global / v26_nat_tr_global and all Fold-0 eval rows
    eval_syn_pb_rows = {c: cell_global_offsets[c][syn_folds[c][0][1]] for c in clean_names}
    eval_w55_rows: Dict[str, np.ndarray] = {}
    cur_wr = n_locked_benchmark
    for cname in w55_cell_names:
        kw = len(w55_eval_offsets[cname])
        if kw > 0:
            eval_w55_rows[cname] = np.arange(cur_wr, cur_wr + kw, dtype=np.int64)
            cur_wr += kw

    forb_eval_globals = set(nat_te0_global.tolist()) | set(w55_all_eval_global.tolist())
    for r_arr in eval_syn_pb_rows.values():
        forb_eval_globals.update(r_arr.tolist())
    assert forb_eval_globals.isdisjoint(set(v26_syn_tr_global.tolist()))
    assert forb_eval_globals.isdisjoint(set(v26_nat_tr_global.tolist()))

    # [2/5] Extract 427-d classical statistical features on interior s_int
    print("[2/5] Extracting 427-d statistical & dipeptide features...", flush=True)
    eval_s_ints = [view_specs[int(g)][1] for g in target_globals]
    X427_eval = extract_stat_features_427(eval_s_ints)

    tr_pb_globals = np.concatenate([syn_tr0_tiered, nat_tr0_global])
    y_tr_pb = np.r_[np.ones(len(syn_tr0_tiered), dtype=np.int32), np.zeros(len(nat_tr0_global), dtype=np.int32)]
    # Balance sample weights 50:50 on Fold-0 Part-B
    w_tr_pb = np.r_[
        np.full(len(syn_tr0_tiered), 0.5 / len(syn_tr0_tiered), dtype=np.float64),
        np.full(len(nat_tr0_global), 0.5 / len(nat_tr0_global), dtype=np.float64),
    ] * len(y_tr_pb)
    X427_tr_pb = extract_stat_features_427([view_specs[int(g)][1] for g in tr_pb_globals])

    tr_v26_globals = np.concatenate([v26_syn_tr_global, v26_nat_tr_global])
    y_tr_v26 = np.r_[np.ones(len(v26_syn_tr_global), dtype=np.int32), np.zeros(len(v26_nat_tr_global), dtype=np.int32)]
    w_tr_v26 = np.r_[
        np.full(len(v26_syn_tr_global), 0.5 / len(v26_syn_tr_global), dtype=np.float64),
        np.full(len(v26_nat_tr_global), 0.5 / len(v26_nat_tr_global), dtype=np.float64),
    ] * len(y_tr_v26)
    X427_tr_v26 = extract_stat_features_427([view_specs[int(g)][1] for g in tr_v26_globals])

    scores: Dict[str, np.ndarray] = {}

    # 1a. Length + Entropy + Homopolymer (cols 20..23)
    sc_le = StandardScaler().fit(X427_tr_pb[:, 20:24])
    clf_le = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(
        sc_le.transform(X427_tr_pb[:, 20:24]), y_tr_pb, sample_weight=w_tr_pb
    )
    scores["stat_len_ent"] = clf_le.decision_function(sc_le.transform(X427_eval[:, 20:24])).astype(np.float32)

    # 1b. Round-2 Gaussian Naive Bayes on 27-d [20-AA + 7 scalars]
    gnb = GaussianNB(var_smoothing=1e-6).fit(X427_tr_pb[:, :27], y_tr_pb, sample_weight=w_tr_pb)
    scores["stat_nb27"] = gnb.predict_proba(X427_eval[:, :27])[:, 1].astype(np.float32)

    # 1c. Round-2 Dipeptide Nearest-Centroid Cosine (400-d, cols 27..427)
    scores["stat_dipep_nc"] = nearest_centroid_cosine_scores(X427_tr_pb[:, 27:], y_tr_pb, X427_eval[:, 27:])

    # 1d. LogisticRegression on 27-d
    sc_27 = StandardScaler().fit(X427_tr_pb[:, :27])
    clf_lr27 = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(
        sc_27.transform(X427_tr_pb[:, :27]), y_tr_pb, sample_weight=w_tr_pb
    )
    scores["stat_logreg27"] = clf_lr27.decision_function(sc_27.transform(X427_eval[:, :27])).astype(np.float32)

    # 1e. HistGB on 27-d (Fold-0 Part-B vs Full v2.6 Pool)
    hgb27_pb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, random_state=SEED
    ).fit(X427_tr_pb[:, :27], y_tr_pb, sample_weight=w_tr_pb)
    scores["stat_hgb27_pb"] = hgb27_pb.decision_function(X427_eval[:, :27]).astype(np.float32)

    hgb27_v26 = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0, random_state=SEED
    ).fit(X427_tr_v26[:, :27], y_tr_v26, sample_weight=w_tr_v26)
    scores["stat_hgb27_v26"] = hgb27_v26.decision_function(X427_eval[:, :27]).astype(np.float32)

    # 1f. LogisticRegression & HistGB on 427-d [20-AA + 400-dipeptides + 7 scalars]
    sc_427 = StandardScaler().fit(X427_tr_v26)
    clf_lr427 = LogisticRegression(C=0.20, max_iter=1000, random_state=SEED).fit(
        sc_427.transform(X427_tr_v26), y_tr_v26, sample_weight=w_tr_v26
    )
    scores["stat_logreg427_v26"] = clf_lr427.decision_function(sc_427.transform(X427_eval)).astype(np.float32)

    hgb427_v26 = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=2.0, random_state=SEED
    ).fit(X427_tr_v26, y_tr_v26, sample_weight=w_tr_v26)
    scores["stat_hgb427_v26"] = hgb427_v26.decision_function(X427_eval).astype(np.float32)

    # [3/5] Untrained ESM-2 Interpretation A: Random-weights (unpretrained) ESM-2 Transformer
    print("[3/5] Evaluating Random-Init (Unpretrained) ESM-2 Transformer (`esm2_rand_init`)...", flush=True)
    # Stratified Fold-0 train subset (2,400 syn + 2,400 nat = 4,800) + all 8,146 Fold-0 eval rows = 12,946 seqs
    rng_ri = np.random.RandomState(SEED + 17)
    ri_syn_tr = rng_ri.choice(syn_tr0_tiered, size=min(2400, len(syn_tr0_tiered)), replace=False)
    ri_nat_tr = rng_ri.choice(nat_tr0_global, size=min(2400, len(nat_tr0_global)), replace=False)
    eval_only_rows = np.concatenate(
        [nat_te0_global]
        + [eval_syn_pb_rows[c] for c in clean_names]
        + [eval_w55_rows[c] for c in w55_cell_names if c in eval_w55_rows]
    )
    ri_all_rows_global = np.concatenate([ri_syn_tr, ri_nat_tr, target_globals[eval_only_rows]])
    ri_cache_path = SCRIPT_DIR / "checkpoints" / "random_init_esm2_t3_cache.npz"
    if ri_cache_path.exists():
        X_ri = np.load(ri_cache_path)["X_ri"]
    else:
        ri_vspecs = [view_specs[int(g)] for g in ri_all_rows_global]
        X_ri = extract_random_init_esm2_embeddings(ri_vspecs, seed=SEED, num_layers=3, embed_dim=320, attention_heads=20)
        np.savez_compressed(ri_cache_path, X_ri=X_ri, rows_global=ri_all_rows_global)
    n_ri_tr = len(ri_syn_tr) + len(ri_nat_tr)
    y_ri_tr = np.r_[np.ones(len(ri_syn_tr), dtype=np.int32), np.zeros(len(ri_nat_tr), dtype=np.int32)]
    sc_ri = StandardScaler().fit(X_ri[:n_ri_tr])
    clf_ri = LogisticRegression(C=0.20, max_iter=1000, random_state=SEED).fit(
        sc_ri.transform(X_ri[:n_ri_tr]), y_ri_tr
    )
    ri_eval_preds = clf_ri.decision_function(sc_ri.transform(X_ri[n_ri_tr:])).astype(np.float32)
    scores_ri_full = np.full(N_rows, np.nan, dtype=np.float32)
    scores_ri_full[eval_only_rows] = ri_eval_preds
    scores["esm2_rand_init_t6"] = scores_ri_full

    # [4/5] Untrained ESM-2 Interpretation B: Zero-Shot Pretrained ESM-2 (ZERO synthetic training labels!)
    print("[4/5] Computing Zero-Shot Pretrained ESM-2 natural-manifold anomaly scores...", flush=True)
    tok_scalars = act_pt["token_manifold_scalars"].float().numpy()
    scalar_names = list(act_pt["token_manifold_feature_names"])
    idx_off33_mean = scalar_names.index("off33_mean")
    idx_off24_mean = scalar_names.index("off24_mean")
    idx_off33_q90 = scalar_names.index("off33_q90")

    # Note: `fold0_indist_manifold` in `v2_6_eval_L6_L12_activations.pt` was fit strictly on 1,200 Fold-0
    # `Pre2021_InDist` natural sequences (`fit_rows` in `collect_and_analyze_v26_midlayer_activations`) —
    # ZERO synthetic sequences were ever used!
    scores["esm2_0shot_off33"] = tok_scalars[:, idx_off33_mean].astype(np.float32)

    # Natural-only 1-class standardized anomaly score on Fold-0 Pre2021_InDist train naturals:
    # combines PCA64 Mahalanobis norm (standardized on Fold-0 InDist naturals) + off24/off33 residuals
    indist_tr0_mask = np.zeros(N_rows, dtype=bool)
    for li in nat_tr0:
        if nat.strata[int(li)] == "Pre2021_InDist":
            indist_tr0_mask[int(nat_global_idx[int(li)])] = True
    pca33 = act_pt["pca64_mean"]["L33"].float().numpy()
    pca24 = act_pt["pca64_mean"]["L24"].float().numpy()
    mu33 = pca33[indist_tr0_mask].mean(axis=0)
    sd33 = np.maximum(1e-4, pca33[indist_tr0_mask].std(axis=0))
    mahal33 = np.sqrt(np.mean(((pca33 - mu33) / sd33) ** 2, axis=1))
    mu24 = pca24[indist_tr0_mask].mean(axis=0)
    sd24 = np.maximum(1e-4, pca24[indist_tr0_mask].std(axis=0))
    mahal24 = np.sqrt(np.mean(((pca24 - mu24) / sd24) ** 2, axis=1))

    z_feats = np.column_stack([tok_scalars[:, idx_off33_mean], tok_scalars[:, idx_off33_q90], tok_scalars[:, idx_off24_mean], mahal33, mahal24])
    z_mu = z_feats[indist_tr0_mask].mean(axis=0)
    z_sd = np.maximum(1e-5, z_feats[indist_tr0_mask].std(axis=0))
    scores["esm2_0shot_manifold"] = np.mean((z_feats - z_mu) / z_sd, axis=1).astype(np.float32)

    # Also replicate frozen 4-layer probe (`L6_12_24_33`) from `v2_6_eval_L6_L12_activations.pt`
    def _layer_blk(lt: str, li_idx: int) -> np.ndarray:
        return np.hstack(
            [
                act_pt["pca64_mean"][lt].float().numpy(),
                act_pt["pca64_q90"][lt].float().numpy(),
                tok_scalars[:, 4 * li_idx : 4 * li_idx + 4],
                tok_scalars[:, 16 + 2 * li_idx : 16 + 2 * li_idx + 2],
            ]
        ).astype(np.float32)

    X_4L = np.hstack([_layer_blk("L6", 0), _layer_blk("L12", 1), _layer_blk("L24", 2), _layer_blk("L33", 3), tok_scalars[:, 24:32]])
    f0_is_tr = act_pt["fold0_is_train"]
    if isinstance(f0_is_tr, torch.Tensor):
        f0_is_tr = f0_is_tr.numpy()
    f0_tr_rows = np.where(np.asarray(f0_is_tr, dtype=bool))[0]
    y_f0_tr = np.array([0 if act_pt["split_role"][r] == "partb_natural" else 1 for r in f0_tr_rows], dtype=np.int32)
    sc_4L = StandardScaler().fit(X_4L[f0_tr_rows])
    clf_4L = LogisticRegression(C=0.20, max_iter=400, solver="lbfgs", random_state=SEED).fit(
        np.nan_to_num(sc_4L.transform(X_4L[f0_tr_rows])), y_f0_tr
    )
    scores["esm2_frz_L6_12_24_33"] = clf_4L.decision_function(np.nan_to_num(sc_4L.transform(X_4L))).astype(np.float32)

    # Load frozen & LoRA checkpoints' exact OOF + W5.5 predictions
    oof_p = SCRIPT_DIR / "oof_predictions_v2_6.tsv"
    w55_p = SCRIPT_DIR / "wave55_stress_predictions_v2_6.tsv"
    for m_tsv in ("trim", "v21_fused", "v26_head16_frozen", "lora_r32_qkv_wise", "lora_r32_qkv_ffn_bestep"):
        scores[m_tsv] = load_tsv_logits(oof_p, w55_p, m_tsv, N_rows, n_locked_benchmark)

    # [5/5] Compute exact Fold-0 Part-B (31 cells, 4 strata) + Wave-5.5 Stress (13 cells) + Cond/Arch breakdowns
    print("[5/5] Computing cell-balanced operating points and breakdowns...", flush=True)
    te_strata = np.array([nat.strata[int(li)] for li in nat_te0])

    mode_order = [
        ("stat_len_ent", "Stat: Len+Ent+Run (LogReg)"),
        ("stat_nb27", "Stat: 27d AA+Scalars (NaiveBayes)"),
        ("stat_dipep_nc", "Stat: 400d Dipeptide (Cosine NC)"),
        ("stat_logreg27", "Stat: 27d AA+Scalars (LogReg)"),
        ("stat_hgb27_pb", "Stat: 27d AA+Scalars (HistGB PB)"),
        ("stat_hgb27_v26", "Stat: 27d AA+Scalars (HistGB v2.6)"),
        ("stat_logreg427_v26", "Stat: 427d AA+Dipep (LogReg v2.6)"),
        ("stat_hgb427_v26", "Stat: 427d AA+Dipep (HistGB v2.6)"),
        ("esm2_rand_init_t6", "Untrained ESM-2: Random-Init (t3)"),
        ("esm2_0shot_off33", "Zero-Shot ESM-2: OffManifold L33"),
        ("esm2_0shot_manifold", "Zero-Shot ESM-2: Nat-1Class L24+33"),
        ("trim", "Frozen ESM-2: L33 Linear (`trim`)"),
        ("esm2_frz_L6_12_24_33", "Frozen ESM-2: 4-Layer L6..L33 Probe"),
        ("v21_fused", "Frozen ESM-2: PerToken MLP (v2.1)"),
        ("v26_head16_frozen", "Frozen ESM-2: Head16 MLP (v2.6)"),
        ("lora_r32_qkv_wise", "LoRA ESM-2: r32 QKV WiSE (v2.6)"),
        ("lora_r32_qkv_ffn_bestep", "LoRA ESM-2: r32 QKV+FFN* (v2.6 Win)"),
    ]

    lines: List[str] = []
    lines.append("=" * 158)
    lines.append("APPLES-TO-APPLES BENCHMARK: STATISTICAL BASELINES vs. UNTRAINED / ZERO-SHOT / FROZEN ESM-2 vs. v2.6 LoRA (FOLD 0)")
    lines.append("=" * 158)
    lines.append(
        f"Eval Split: Fold-0 Part-B ({len(nat_te0_global)} unseen naturals across 4 strata + "
        f"{sum(len(v) for v in eval_syn_pb_rows.values())} unseen synthetics across 31 cells) + "
        f"Wave-5.5 Stress ({len(w55_all_eval_global)} unseen hard evaders across 13 cells, <25% ID)"
    )
    lines.append("")
    lines.append("1. HEADLINE FOLD-0 PART-B (31 CELLS) & WAVE-5.5 STRESS-TEST (13 CELLS):")
    hdr1 = (
        f"  {'Model / Baseline':<36} | {'CB AUROC':>8} | {'pAUC@2%':>7} | {'CB@1%Pool':>9} | "
        f"{'CB@1%InD':>8} | {'CB@1%Dark':>9} | {'CB@1%Dom':>8} | {'Dk@InD1%':>8} | "
        f"{'W55 AUC':>7} | {'W55@1%P':>7} | {'W55@1%I':>7}"
    )
    lines.append(hdr1)
    lines.append("  " + "-" * (len(hdr1) - 2))

    per_cell_tpr_pool: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}
    per_w55_tpr_pool: Dict[str, Dict[str, float]] = {m: {} for m, _ in mode_order}

    for m_key, m_lbl in mode_order:
        s_all = scores[m_key]
        nat_s = s_all[nat_te0_global]
        syn_pb_all = np.concatenate([s_all[eval_syn_pb_rows[c]] for c in clean_names])

        thr_pool = float(np.quantile(nat_s, 0.99))
        thr_ind = float(np.quantile(nat_s[te_strata == "Pre2021_InDist"], 0.99))
        thr_dark = float(np.quantile(nat_s[te_strata == "DarkMatter_Metagenomic"], 0.99))
        thr_dom = float(np.quantile(nat_s[te_strata == "Excised_Domains"], 0.99))
        dk_fpr_ind1 = float(np.mean(nat_s[te_strata == "DarkMatter_Metagenomic"] > thr_ind))
        pauc2 = float(
            roc_auc_score(np.r_[np.ones(len(syn_pb_all)), np.zeros(len(nat_s))], np.r_[syn_pb_all, nat_s], max_fpr=0.02)
        )

        c_aucs, c_p, c_i, c_dk, c_dm = [], [], [], [], []
        for c in clean_names:
            sc = s_all[eval_syn_pb_rows[c]]
            c_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sc)), np.zeros(len(nat_s))], np.r_[sc, nat_s])))
            tp = float(np.mean(sc > thr_pool))
            per_cell_tpr_pool[m_key][c] = tp
            c_p.append(tp)
            c_i.append(float(np.mean(sc > thr_ind)))
            c_dk.append(float(np.mean(sc > thr_dark)))
            c_dm.append(float(np.mean(sc > thr_dom)))

        w_aucs, w_p, w_i = [], [], []
        for c in w55_cell_names:
            if c not in eval_w55_rows:
                continue
            sw = s_all[eval_w55_rows[c]]
            w_aucs.append(float(roc_auc_score(np.r_[np.ones(len(sw)), np.zeros(len(nat_s))], np.r_[sw, nat_s])))
            tpw = float(np.mean(sw > thr_pool))
            per_w55_tpr_pool[m_key][c] = tpw
            w_p.append(tpw)
            w_i.append(float(np.mean(sw > thr_ind)))

        lines.append(
            f"  {m_lbl:<36} | {np.mean(c_aucs):8.3f} | {pauc2:7.4f} | {np.mean(c_p)*100:8.2f}% | "
            f"{np.mean(c_i)*100:7.2f}% | {np.mean(c_dk)*100:8.1f}% | {np.mean(c_dm)*100:7.1f}% | "
            f"{dk_fpr_ind1*100:7.2f}% | {np.mean(w_aucs):7.3f} | {np.mean(w_p)*100:6.2f}% | {np.mean(w_i)*100:6.2f}%"
        )

    # Section 2: Conditioning-group TPR@1%Pool across key representative tiers
    rep_modes = [
        ("stat_nb27", "NB-27d"),
        ("stat_hgb27_v26", "HGB-27d(v26)"),
        ("stat_hgb427_v26", "HGB-427d(v26)"),
        ("esm2_rand_init_t6", "RandESM2-t3"),
        ("esm2_0shot_manifold", "0Shot-ESM2"),
        ("trim", "Frz-L33(trim)"),
        ("v26_head16_frozen", "Frz-Head16"),
        ("lora_r32_qkv_ffn_bestep", "v2.6-LoRA*"),
    ]
    lines.append("")
    lines.append("2. CONDITIONING-PROTOCOL & ARCHITECTURE-FAMILY TPR @ 1% POOL FPR (FOLD-0 PART-B):")
    hdr2 = f"  {'Group / Architecture':<26} | {'#Cells':>6} | " + " | ".join(f"{lbl:>13}" for _, lbl in rep_modes)
    lines.append(hdr2)
    lines.append("  " + "-" * (len(hdr2) - 2))

    for cg in ("homolog", "structure", "uncond", "ec_tag"):
        sub = [c for c in clean_names if cells[c].spec.conditioning == cg]
        vals = [f"{np.mean([per_cell_tpr_pool[mk][c] for c in sub])*100:12.1f}%" for mk, _ in rep_modes]
        lines.append(f"  {'[Cond] ' + cg:<26} | {len(sub):6d} | " + " | ".join(vals))
    lines.append("  " + "-" * (len(hdr2) - 2))

    archs_sorted = sorted({cells[c].spec.arch for c in clean_names})
    for arch in archs_sorted:
        sub = [c for c in clean_names if cells[c].spec.arch == arch]
        vals = [f"{np.mean([per_cell_tpr_pool[mk][c] for c in sub])*100:12.1f}%" for mk, _ in rep_modes]
        lines.append(f"  {arch:<26} | {len(sub):6d} | " + " | ".join(vals))

    lines.append("")
    lines.append("3. UNSEEN WAVE-5.5 HARD-EVADER CONDITIONING GROUPS — TPR @ 1% POOL FPR:")
    for cg in ("homolog", "structure", "uncond", "ec_tag"):
        sub = [c for c in w55_cell_names if c in eval_w55_rows and w55_pools[c].conditioning == cg]
        if not sub:
            continue
        vals = [f"{np.mean([per_w55_tpr_pool[mk][c] for c in sub])*100:12.1f}%" for mk, _ in rep_modes]
        lines.append(f"  {'[W5.5] ' + cg:<26} | {len(sub):6d} | " + " | ".join(vals))

    lines.append("")
    lines.append(f"Completed in {time.time() - t_all:.1f}s.")
    report_txt = "\n".join(lines) + "\n"
    out_file = SCRIPT_DIR / "eval_baselines_vs_v26_report.txt"
    out_file.write_text(report_txt, encoding="utf-8")
    print("\n" + report_txt, flush=True)
    print(f"[saved] {out_file}", flush=True)


if __name__ == "__main__":
    main()
