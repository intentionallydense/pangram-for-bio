#!/usr/bin/env python3
"""Pre-registered full-model evaluator for ProteinLens v4.4 Option-3 Lockbox.

Scores ALL held-out natural controls (`nat_inrange_50_500`, `nat_long_501_1000`) and ALL
3 held-out synthetic tracks (Track 1: 19 clean pilot cells; Track 2: 10 fresh held-out
decoding/conditioning regimes; Track 3: 6 fresh >500 aa length-extrapolation cells)
using our exact shipped `releases/proteinlens-*-v44` inference code across:
  - 5-Way SOTA arms (all 5 folds each):
      `esm2_3b_fr`, `esm2_3b_lora4`, `esmc_600m_fr`, `esmc_600m_lora8`, `progen3_3b_fr`
  - Legacy 650M baselines (all 5 folds each):
      `esm2_650m_fr`, `esm2_650m_lora`
  - Pre-registered frozen ensembles:
      `sota_5way_z` (20/25/15/20/20) and `old_5way_z` (20/25/15/20/20)

Evaluates the >500 aa Track 3 slice (`nat_long_501_1000` + 6 `long_*` cells) under BOTH:
  - `MAX_LEN=512` (shipped default N-terminal 512 aa cap)
  - `MAX_LEN=1022` (un-truncated full-length RoPE pass)

Resumable per-backbone caching under `<out_dir>/scores_cache/`.
Can also run `--report-only` on CPU from cached `.npz` files!
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROUND2_DIR.parent
sys.path.insert(0, str(ROUND2_DIR))
from construct_normalizer import normalize_construct_seq  # noqa: E402

CANONICAL_AA_STR = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(CANONICAL_AA_STR)}

TRACK2_DECODING_CELLS = [
    "progen3_762m_lowT",
    "progen3_762m_highT",
    "progen2_large_lowT",
    "progen2_large_highT",
    "rita_xl_lowT",
    "dplm_650m_fewsteps",
    "mpnn_fresh_t01",
    "esm_if1_fresh_t02",
]
TRACK2_HYBRID_CELLS = [
    "progen3_762m_prefix50",
    "mpnn_fresh_partial50",
]
TRACK3_LONG_CELLS = [
    "long_progen3_762m",
    "long_progen2_large",
    "long_protgpt2",
    "long_dplm_650m",
    "long_mpnn_struct",
    "long_esm_if1_struct",
]

ARM_ORDER = [
    "esm2_650m_fr",
    "esm2_650m_lora",
    "progen3_3b_fr",
    "esmc_600m_fr",
    "esmc_600m_lora8",
    "esm2_3b_fr",
    "esm2_3b_lora4",
    "old_5way",
    "sota_5way",
]

ARM_TO_SPEC_KEY = {
    "esm2_650m_fr": "esm2_650m_fr_z",
    "esm2_650m_lora": "esm2_650m_lora_z",
    "progen3_3b_fr": "progen3_3b_fr_z",
    "esmc_600m_fr": "esmc_600m_fr_z",
    "esmc_600m_lora8": "esmc_600m_lora8_z",
    "esm2_3b_fr": "esm2_3b_fr_z",
    "esm2_3b_lora4": "esm2_3b_lora4_z",
    "old_5way": "old_5way_z",
    "sota_5way": "sota_5way_z",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fasta_full(path: Path) -> List[Tuple[str, str]]:
    recs: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    buf: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    recs.append((hdr, "".join(buf).upper()))
                hdr = line[1:]
                buf = []
            else:
                buf.append(line)
        if hdr is not None:
            recs.append((hdr, "".join(buf).upper()))
    return recs


def sanitize_aa(seq: str) -> str:
    return "".join(ch if ch in AA_TO_ID else "A" for ch in seq.upper() if ch.isalpha())


def prepare_plm_input(seq: str, max_len: int = 512, strip_tags: bool = True) -> Tuple[str, str, int]:
    """Exact pre_esm / pre_progen3 input preprocessing with configurable max_len (512 or 1022)."""
    trim_n, trim_c, rope_n, rope_c = 10, 5, 2, 2
    l_max_trim = max_len - trim_n - trim_c
    s_clean = sanitize_aa(seq)
    s_norm = normalize_construct_seq(s_clean, sanitize=False) if strip_tags else s_clean
    s_cap = s_norm[:max_len]
    L = len(s_cap)
    if L >= trim_n + trim_c + 30:
        st, en = trim_n, L - trim_c
    elif L >= 15:
        st = min(trim_n, max(0, (L - 10) // 3))
        en = max(st + 10, L - min(trim_c, max(0, (L - 10) // 6)))
        en = min(L, en)
    else:
        st, en = 0, L
    s_int = s_cap[st:en][:l_max_trim]
    en = st + len(s_int)
    esm_st = max(0, st - rope_n)
    esm_en = min(L, en + rope_c)
    s_esm = s_cap[esm_st:esm_en]
    tok_offset = 1 + (st - esm_st)
    return s_esm, s_int, tok_offset


def _load_module(name: str, py_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(py_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    # Ensure release dir is on sys.path for construct_normalizer import
    rdir = str(py_path.parent)
    if rdir not in sys.path:
        sys.path.insert(0, rdir)
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. Exact Per-Fold & 5-Fold Scoring Wrappers (Reusing Shipped Release Modules)
# =============================================================================

def _manifest_sha256(records: Sequence[Tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for sid, seq in records:
        h.update(sid.encode("utf-8"))
        h.update(b"\t")
        h.update(seq.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def score_esm_or_esmc_backbone(
    backbone_tag: str,
    release_dir: Path,
    script_name: str,
    cls_name: str,
    lora_rank: int,
    lora_state: str,
    arm_fr_name: str,
    arm_lo_name: str,
    records: Sequence[Tuple[str, str]],
    max_len: int,
    batch_size: int,
    device: str,
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    msha = _manifest_sha256(records)
    if cache_path.is_file():
        d = dict(np.load(cache_path, allow_pickle=False))
        cached_sha = str(d["manifest_sha256"].item()) if "manifest_sha256" in d else ""
        if d[f"{arm_fr_name}_z"].shape == (5, len(records)) and cached_sha == msha:
            print(f"  [cache hit] {backbone_tag} max_len={max_len} ({len(records):,} seqs)", flush=True)
            return d

    import torch

    t0 = time.time()
    print(f"[eval] Loading {backbone_tag} (max_len={max_len}, N={len(records):,}, bs={batch_size})...", flush=True)
    mod = _load_module(f"mod_{backbone_tag}", release_dir / script_name)
    cls = getattr(mod, cls_name)
    kwargs: Dict[str, Any] = dict(
        model_dir=release_dir,
        mode="blend",
        folds=(0, 1, 2, 3, 4),
        lora_rank=lora_rank,
        device=device,
    )
    if backbone_tag in ("esm2_3b", "esmc_600m"):
        kwargs["lora_state"] = lora_state
    det = cls(**kwargs)

    specs = [prepare_plm_input(seq, max_len=max_len, strip_tags=True) for _, seq in records]
    fr_by_fold = det._score_frozen_all_folds(specs, batch_size=batch_size)
    lo_by_fold = det._score_lora_all_folds(specs, batch_size=max(2, batch_size // 2 if max_len > 512 else batch_size))

    n = len(records)
    fr_raw = np.zeros((5, n), dtype=np.float32)
    fr_z = np.zeros((5, n), dtype=np.float32)
    lo_raw = np.zeros((5, n), dtype=np.float32)
    lo_z = np.zeros((5, n), dtype=np.float32)

    for fi in range(5):
        fr_r = np.asarray(fr_by_fold[fi], dtype=np.float64)
        cal_f = det.frozen_ckpts[fi]["oob_calibration"]
        fr_raw[fi] = fr_r.astype(np.float32)
        fr_z[fi] = ((fr_r - float(cal_f["oob_nat_mean"])) / (float(cal_f["oob_nat_std"]) + 1e-8)).astype(np.float32)

        lo_r = np.asarray(lo_by_fold[fi], dtype=np.float64)
        cal_l = det._get_lora_cal(det.lora_ckpts[fi]) if hasattr(det, "_get_lora_cal") else det.lora_ckpts[fi]["oob_calibration"]
        lo_raw[fi] = lo_r.astype(np.float32)
        lo_z[fi] = ((lo_r - float(cal_l["oob_nat_mean"])) / (float(cal_l["oob_nat_std"]) + 1e-8)).astype(np.float32)

    out = {
        "manifest_sha256": np.array(msha),
        f"{arm_fr_name}_raw": fr_raw,
        f"{arm_fr_name}_z": fr_z,
        f"{arm_lo_name}_raw": lo_raw,
        f"{arm_lo_name}_z": lo_z,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[eval] Saved {backbone_tag} max_len={max_len} in {time.time() - t0:.1f}s -> {cache_path}", flush=True)

    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def score_progen3_backbone(
    release_dir: Path,
    records: Sequence[Tuple[str, str]],
    max_len: int,
    batch_size: int,
    device: str,
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    msha = _manifest_sha256(records)
    if cache_path.is_file():
        d = dict(np.load(cache_path, allow_pickle=False))
        cached_sha = str(d["manifest_sha256"].item()) if "manifest_sha256" in d else ""
        if d["progen3_3b_fr_z"].shape == (5, len(records)) and cached_sha == msha:
            print(f"  [cache hit] progen3_3b max_len={max_len} ({len(records):,} seqs)", flush=True)
            return d

    import torch

    t0 = time.time()
    print(f"[eval] Loading progen3_3b (max_len={max_len}, N={len(records):,}, bs={batch_size})...", flush=True)
    mod = _load_module("mod_progen3_3b", release_dir / "infer_proteinlens_progen3.py")
    det = mod.ProteinLensProGen3(model_dir=release_dir, folds=(0, 1, 2, 3, 4), device=device)

    specs = [prepare_plm_input(seq, max_len=max_len, strip_tags=True) for _, seq in records]
    n = len(records)
    fr_raw = np.zeros((5, n), dtype=np.float32)
    fr_z = np.zeros((5, n), dtype=np.float32)
    first_verified = False

    with torch.no_grad():
        for st in range(0, n, batch_size):
            en = min(n, st + batch_size)
            b_specs = specs[st:en]
            reps_b, lp20_b, aa_b = mod._progen3_forward_aligned(
                model=det.backbone,
                bp=det.bp,
                batch_specs=b_specs,
                layers=det.layers,
                aa20_idx_t=det.aa20_idx_t,
                device=det.device,
                direction_mode=det.direction_mode,
                verify_alignment=not first_verified,
            )
            first_verified = True
            bs = en - st
            max_l = max(int(a.numel()) for a in aa_b)
            for fi in range(5):
                pre = det.fold_preprocs[fi]
                d_in = int(pre["mu_f_tok_selected"].shape[1])
                x_pad = torch.zeros((bs, max_l, d_in), device=det.device, dtype=torch.float32)
                m_pad = torch.zeros((bs, max_l), device=det.device, dtype=torch.bool)
                for k in range(bs):
                    l_k = int(aa_b[k].numel())
                    reps_k = {l: reps_b[l][k] for l in det.layers}
                    feat_k = mod.build_frozen_head_features(
                        reps_by_layer=reps_k,
                        lp20=lp20_b[k],
                        aa_ids=aa_b[k],
                        preproc=pre,
                        stats_mode=det.stats_mode,
                    )
                    x_pad[k, :l_k] = feat_k
                    m_pad[k, :l_k] = True
                seed_preds = [head(x_pad, m_pad).detach().cpu().numpy() for head in det.fold_heads[fi]]
                raw_b = np.mean(seed_preds, axis=0)
                c = det.fold_cals[fi]
                fr_raw[fi, st:en] = raw_b.astype(np.float32)
                fr_z[fi, st:en] = ((raw_b - float(c["oob_nat_mean"])) / max(float(c["oob_nat_std"]), 1e-8)).astype(np.float32)

    out = {"manifest_sha256": np.array(msha), "progen3_3b_fr_raw": fr_raw, "progen3_3b_fr_z": fr_z}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[eval] Saved progen3_3b max_len={max_len} in {time.time() - t0:.1f}s -> {cache_path}", flush=True)

    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# =============================================================================
# 2. Exact Weighted pAUC@2% & Calibration Metrics
# =============================================================================

def weighted_pauc_and_tpr(
    neg_scores: np.ndarray,
    neg_weights: np.ndarray,
    pos_scores: np.ndarray,
    max_fpr: float = 0.02,
    tpr_fpr: float = 0.01,
) -> Tuple[float, float, float]:
    """Compute normalized weighted pAUC@[0, max_fpr] (McClish [0.5..1.0]), TPR@tpr_fpr, and neg threshold."""
    nw = np.asarray(neg_weights, dtype=np.float64)
    nw = nw / nw.sum()
    ns = np.asarray(neg_scores, dtype=np.float64)
    ps = np.asarray(pos_scores, dtype=np.float64)

    # Sort descending
    scores = np.concatenate([ns, ps])
    labels = np.concatenate([np.zeros(len(ns), dtype=np.int8), np.ones(len(ps), dtype=np.int8)])
    weights = np.concatenate([nw, np.full(len(ps), 1.0 / max(1, len(ps)), dtype=np.float64)])

    order = np.argsort(-scores, kind="mergesort")
    s_ord = scores[order]
    l_ord = labels[order]
    w_ord = weights[order]

    # Collapse ties
    distinct = np.r_[np.where(np.diff(s_ord) != 0)[0], len(s_ord) - 1]
    tp_cum = np.cumsum(w_ord * l_ord)[distinct]
    fp_cum = np.cumsum(w_ord * (1 - l_ord))[distinct]

    fpr = np.r_[0.0, fp_cum]
    tpr = np.r_[0.0, tp_cum]

    # Exact integral up to max_fpr
    if fpr[-1] < max_fpr:
        fpr_c = np.r_[fpr, max_fpr]
        tpr_c = np.r_[tpr, tpr[-1]]
    else:
        idx = int(np.searchsorted(fpr, max_fpr, side="right"))
        if idx < len(fpr) and fpr[idx - 1] < max_fpr:
            f0, f1 = fpr[idx - 1], fpr[idx]
            t0, t1 = tpr[idx - 1], tpr[idx]
            t_at = t0 + (t1 - t0) * ((max_fpr - f0) / max(f1 - f0, 1e-12))
            fpr_c = np.r_[fpr[:idx], max_fpr]
            tpr_c = np.r_[tpr[:idx], t_at]
        else:
            fpr_c = fpr[:idx]
            tpr_c = tpr[:idx]

    raw_area = float(np.trapezoid(tpr_c, fpr_c)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_c, fpr_c))
    min_area = 0.5 * (max_fpr ** 2)
    max_area = max_fpr
    mcclish = 0.5 * (1.0 + (raw_area - min_area) / (max_area - min_area))

    # Threshold at tpr_fpr on negatives
    n_ord = np.argsort(ns)
    n_cdf = np.cumsum(nw[n_ord])
    thr = float(np.interp(1.0 - tpr_fpr, n_cdf, ns[n_ord]))
    tpr_at = float((ps >= thr).mean())
    return float(mcclish), tpr_at, thr


def build_balanced_neg_weights(strata: Sequence[str]) -> np.ndarray:
    uniq = sorted(set(strata))
    w = np.zeros(len(strata), dtype=np.float64)
    for u in uniq:
        m = np.array([s == u for s in strata])
        w[m] = 1.0 / (len(uniq) * m.sum())
    return w


def combine_ensembles(arm_z: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Add sota_5way and old_5way arrays (both (5, N) per-fold and mean)."""
    out = dict(arm_z)
    out["sota_5way"] = (
        0.20 * out["esm2_3b_fr"]
        + 0.25 * out["esm2_3b_lora4"]
        + 0.15 * out["progen3_3b_fr"]
        + 0.20 * out["esmc_600m_fr"]
        + 0.20 * out["esmc_600m_lora8"]
    )
    out["old_5way"] = (
        0.20 * out["esm2_650m_fr"]
        + 0.25 * out["esm2_650m_lora"]
        + 0.15 * out["progen3_3b_fr"]
        + 0.20 * out["esmc_600m_fr"]
        + 0.20 * out["esmc_600m_lora8"]
    )
    return out


# =============================================================================
# 3. Manifest Assembly & Report Generation
# =============================================================================

def assemble_manifest(lockbox_dir: Path, include_inrange: bool = True) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    def add_fa(path: Path, track: str, role: str, cell_override: Optional[str] = None):
        if not path.is_file():
            return
        for idx, (hdr, seq) in enumerate(parse_fasta_full(path)):
            tok0 = hdr.split()[0]
            sid = f"{track}__{tok0}"
            if sid in seen_ids:
                sid = f"{sid}_{idx}"
            seen_ids.add(sid)
            # Parse cell= or stratum= or orig_cell= from header (prefer stratum > orig_cell > cell)
            cell = cell_override
            if cell is None:
                kv = {}
                for tok in hdr.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        kv.setdefault(k, v)
                cell = kv.get("stratum") or kv.get("orig_cell") or kv.get("cell") or path.stem
            rows.append({
                "seq_id": sid,
                "track": track,
                "role": role,
                "cell_or_stratum": cell,
                "seq_len": len(seq),
                "seq": seq,
            })

    if include_inrange:
        add_fa(lockbox_dir / "nat_inrange_50_500.fasta", "nat_inrange", "nat")
        add_fa(lockbox_dir / "pilot_clean_lt25.fasta", "track1_pilot", "syn")
        clean_dir = lockbox_dir / "generated_clean"
        for cell in TRACK2_DECODING_CELLS:
            add_fa(clean_dir / f"{cell}.fasta", "track2_decoding", "syn", cell_override=cell)
        for cell in TRACK2_HYBRID_CELLS:
            add_fa(clean_dir / f"{cell}.fasta", "track2_hybrid", "syn", cell_override=cell)

    add_fa(lockbox_dir / "nat_long_501_1000.fasta", "nat_long", "nat")
    clean_dir = lockbox_dir / "generated_clean"
    for cell in TRACK3_LONG_CELLS:
        add_fa(clean_dir / f"{cell}.fasta", "track3_long", "syn", cell_override=cell)

    return rows


def evaluate_slice(
    rows: Sequence[Dict[str, Any]],
    arm_z_5fold: Dict[str, np.ndarray],
    spec: Dict[str, Any],
    nat_track: str,
    syn_tracks: Sequence[str],
) -> Dict[str, Any]:
    nat_idx = np.array([i for i, r in enumerate(rows) if r["track"] == nat_track], dtype=np.int64)
    nat_strata = [rows[i]["cell_or_stratum"] for i in nat_idx]
    nat_w = build_balanced_neg_weights(nat_strata)
    uniq_strata = sorted(set(nat_strata))

    syn_by_track_cell: Dict[str, Dict[str, np.ndarray]] = collections.defaultdict(dict)
    for tr in syn_tracks:
        cells = sorted({r["cell_or_stratum"] for r in rows if r["track"] == tr})
        for c in cells:
            syn_by_track_cell[tr][c] = np.array(
                [i for i, r in enumerate(rows) if r["track"] == tr and r["cell_or_stratum"] == c], dtype=np.int64
            )

    res: Dict[str, Any] = {
        "nat_track": nat_track,
        "n_nat": int(len(nat_idx)),
        "nat_strata_counts": {u: int(sum(1 for s in nat_strata if s == u)) for u in uniq_strata},
        "calibration": {},
        "tracks": {},
    }

    frozen_thrs = spec["frozen_v44_oof_thresholds"]

    for arm in ARM_ORDER:
        z_5f = arm_z_5fold[arm]  # (5, N)
        z_mean = z_5f.mean(axis=0)  # 5-fold ensemble average
        thr_q99 = float(frozen_thrs[ARM_TO_SPEC_KEY[arm]]["v44_oof_bal_q99"])
        thr_q98 = float(frozen_thrs[ARM_TO_SPEC_KEY[arm]]["v44_oof_bal_q98"])

        # Calibration audit on naturals (both 5-fold averaged and per-fold mean)
        fpr_ens_by_st = {}
        fpr_1f_by_st = {}
        for u in uniq_strata:
            m = np.array([s == u for s in nat_strata])
            idx_u = nat_idx[m]
            fpr_ens_by_st[u] = float((z_mean[idx_u] >= thr_q99).mean())
            fpr_1f_by_st[u] = float(np.mean([(z_5f[fi, idx_u] >= thr_q99).mean() for fi in range(5)]))

        res["calibration"][arm] = {
            "frozen_v44_q99": thr_q99,
            "frozen_v44_q98": thr_q98,
            "fpr_ens5_bal_at_q99": float(np.mean(list(fpr_ens_by_st.values()))),
            "fpr_1fold_mean_bal_at_q99": float(np.mean(list(fpr_1f_by_st.values()))),
            "fpr_ens5_bal_at_q98": float(np.mean([(z_mean[nat_idx[np.array([s == u for s in nat_strata])]] >= thr_q98).mean() for u in uniq_strata])),
            "fpr_ens5_by_stratum": fpr_ens_by_st,
            "fpr_1fold_by_stratum": fpr_1f_by_st,
            "nat_mean_z_ens5": float(np.sum(nat_w * z_mean[nat_idx])),
            "nat_std_z_ens5": float(np.sqrt(np.sum(nat_w * (z_mean[nat_idx] - np.sum(nat_w * z_mean[nat_idx])) ** 2))),
        }

        for tr in syn_tracks:
            res["tracks"].setdefault(tr, {})
            cell_metrics = {}
            paucs, tprs_1, tprs_q99, paucs_1f = [], [], [], []
            for cell, idx_c in syn_by_track_cell[tr].items():
                if len(idx_c) == 0:
                    continue
                pa, t1, _ = weighted_pauc_and_tpr(z_mean[nat_idx], nat_w, z_mean[idx_c])
                tq99 = float((z_mean[idx_c] >= thr_q99).mean())
                # Single-fold mean pAUC@2%
                pa_f = [weighted_pauc_and_tpr(z_5f[fi, nat_idx], nat_w, z_5f[fi, idx_c])[0] for fi in range(5)]
                cell_metrics[cell] = {
                    "n": int(len(idx_c)),
                    "pauc2_ens5": round(pa, 6),
                    "tpr1_lockbox_ens5": round(t1, 6),
                    "tpr_at_v44_q99_ens5": round(tq99, 6),
                    "pauc2_1fold_mean": round(float(np.mean(pa_f)), 6),
                    "pauc2_1fold_std": round(float(np.std(pa_f)), 6),
                }
                paucs.append(pa)
                tprs_1.append(t1)
                tprs_q99.append(tq99)
                paucs_1f.append(float(np.mean(pa_f)))
            res["tracks"][tr][arm] = {
                "n_cells": len(cell_metrics),
                "macro_pauc2_ens5": round(float(np.mean(paucs)), 6) if paucs else None,
                "macro_tpr1_lockbox_ens5": round(float(np.mean(tprs_1)), 6) if tprs_1 else None,
                "macro_tpr_at_v44_q99_ens5": round(float(np.mean(tprs_q99)), 6) if tprs_q99 else None,
                "macro_pauc2_1fold_mean": round(float(np.mean(paucs_1f)), 6) if paucs_1f else None,
                "per_cell": cell_metrics,
            }
    return res


def format_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("=" * 124)
    lines.append(f"PROTEINLENS v4.4 OPTION-3 HELD-OUT REGIMES & LENGTH-EXTRAPOLATION LOCKBOX REPORT ({summary['created_utc']})")
    lines.append(f"v4.4 split_sha256: {summary['v44_split_sha256']}  |  spec: {summary['spec_version']}")
    lines.append("=" * 124)

    def add_cal_block(title: str, ev: Dict[str, Any]):
        lines.append(f"\n{title} (N_nat={ev['n_nat']:,}, strata={ev['nat_strata_counts']}):")
        strata = sorted(ev["nat_strata_counts"].keys())
        hdr = f"  {'Arm':18s} | {'v44 q99':>7s} | {'FPR@q99(5F)':>11s} | {'FPR@q99(1F)':>11s} | " + " | ".join(f"{s[:12]:>12s}" for s in strata)
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for arm in ARM_ORDER:
            c = ev["calibration"][arm]
            st_str = " | ".join(f"{100*c['fpr_ens5_by_stratum'][s]:11.2f}%" for s in strata)
            lines.append(
                f"  {arm:18s} | {c['frozen_v44_q99']:+7.3f} | {100*c['fpr_ens5_bal_at_q99']:10.2f}% | "
                f"{100*c['fpr_1fold_mean_bal_at_q99']:10.2f}% | {st_str}"
            )

    def add_track_summary(title: str, ev: Dict[str, Any], tr: str):
        if tr not in ev["tracks"]:
            return
        lines.append(f"\n{title}:")
        lines.append(f"  {'Arm':18s} | {'Macro pA2(5F)':>13s} | {'Macro pA2(1F)':>13s} | {'TPR@1%(LB)':>10s} | {'TPR@v44q99':>10s}")
        lines.append("  " + "-" * 76)
        for arm in ARM_ORDER:
            m = ev["tracks"][tr][arm]
            if m["macro_pauc2_ens5"] is None:
                lines.append(f"  {arm:18s} | {'N/A':>13s} | {'N/A':>13s} | {'N/A':>10s} | {'N/A':>10s}")
                continue
            lines.append(
                f"  {arm:18s} | {m['macro_pauc2_ens5']:13.4f} | {m['macro_pauc2_1fold_mean']:13.4f} | "
                f"{100*m['macro_tpr1_lockbox_ens5']:9.2f}% | {100*m['macro_tpr_at_v44_q99_ens5']:9.2f}%"
            )
        # Per-cell breakdown for flagship arms + 5-Way SOTA
        cols = ["esm2_3b_fr", "esm2_3b_lora4", "esmc_600m_fr", "esmc_600m_lora8", "progen3_3b_fr", "old_5way", "sota_5way"]
        cells = sorted(ev["tracks"][tr]["sota_5way"]["per_cell"].keys())
        lines.append(f"\n  Per-Cell Breakdown (5-Fold Ensemble pAUC@2% / TPR@1% Lockbox):")
        chdr = f"  {'Cell':24s} {'N':>4s} | " + " | ".join(f"{c:>13s}" for c in cols)
        lines.append(chdr)
        lines.append("  " + "-" * (len(chdr) - 2))
        for cell in cells:
            n_c = ev["tracks"][tr]["sota_5way"]["per_cell"][cell]["n"]
            vals = []
            for c in cols:
                cm = ev["tracks"][tr][c]["per_cell"][cell]
                vals.append(f"{cm['pauc2_ens5']:.4f}({100*cm['tpr1_lockbox_ens5']:4.1f}%)")
            lines.append(f"  {cell:24s} {n_c:4d} | " + " | ".join(f"{v:>13s}" for v in vals))

    ev512_in = summary["eval_len512_inrange"]
    add_cal_block("1. NATURAL CALIBRATION AUDIT — IN-RANGE [50..500 aa] (MAX_LEN=512)", ev512_in)
    add_track_summary("2. TRACK 2 — FRESH HELD-OUT DECODING REGIMES (8 cells, [50..500 aa])", ev512_in, "track2_decoding")
    add_track_summary("3. TRACK 2b — FRESH 50% HYBRID / PARTIAL REDESIGN (2 cells, [50..500 aa])", ev512_in, "track2_hybrid")
    add_track_summary("4. TRACK 1 — UNTOUCHED sequences_pilot/ CLEAN <25%-ID (19 cells)", ev512_in, "track1_pilot")

    if "eval_len512_long" in summary:
        ev512_l = summary["eval_len512_long"]
        add_cal_block("5a. NATURAL CALIBRATION AUDIT — LONG [501..1000 aa] (SHIPPED MAX_LEN=512 TRUNCATED)", ev512_l)
        add_track_summary("5b. TRACK 3 — >500 AA LENGTH EXTRAPOLATION (6 cells, SHIPPED MAX_LEN=512)", ev512_l, "track3_long")

    if "eval_len1022_long" in summary:
        ev1022_l = summary["eval_len1022_long"]
        add_cal_block("6a. NATURAL CALIBRATION AUDIT — LONG [501..1000 aa] (UN-TRUNCATED MAX_LEN=1022)", ev1022_l)
        add_track_summary("6b. TRACK 3 — >500 AA LENGTH EXTRAPOLATION (6 cells, UN-TRUNCATED MAX_LEN=1022)", ev1022_l, "track3_long")

    return "\n".join(lines) + "\n"


def write_scores_tsv(path: Path, rows: Sequence[Dict[str, Any]], arm_z_5fold: Dict[str, np.ndarray]) -> None:
    cols = ["seq_id", "track", "role", "cell_or_stratum", "seq_len"] + [f"{a}_z_ens5" for a in ARM_ORDER] + [
        f"sota_5way_z_f{fi}" for fi in range(5)
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for i, r in enumerate(rows):
            vals = [r["seq_id"], r["track"], r["role"], r["cell_or_stratum"], str(r["seq_len"])]
            for a in ARM_ORDER:
                vals.append(f"{float(arm_z_5fold[a][:, i].mean()):.6f}")
            for fi in range(5):
                vals.append(f"{float(arm_z_5fold['sota_5way'][fi, i]):.6f}")
            f.write("\t".join(vals) + "\n")


def run_scoring_pass(
    rows: Sequence[Dict[str, Any]],
    releases_dir: Path,
    cache_dir: Path,
    max_len: int,
    device: str,
    report_only: bool = False,
) -> Dict[str, np.ndarray]:
    records = [(r["seq_id"], r["seq"]) for r in rows]
    tag = f"len{max_len}"

    backbones = [
        ("esm2_3b", releases_dir / "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B", 4, "bestep", "esm2_3b_fr", "esm2_3b_lora4", 16 if max_len <= 512 else 6),
        ("esmc_600m", releases_dir / "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC", 8, "bestep", "esmc_600m_fr", "esmc_600m_lora8", 32 if max_len <= 512 else 12),
        ("esm2_650m", releases_dir / "proteinlens-esm2-650m-v44", "infer_proteinlens.py", "ProteinLensESM2", 8, "bestep", "esm2_650m_fr", "esm2_650m_lora", 32 if max_len <= 512 else 12),
    ]

    arm_z: Dict[str, np.ndarray] = {}
    for btag, rdir, sname, cname, lrank, lstate, afr, alo, bs in backbones:
        cpath = cache_dir / f"{btag}_{tag}.npz"
        if report_only:
            d = dict(np.load(cpath))
        else:
            d = score_esm_or_esmc_backbone(btag, rdir, sname, cname, lrank, lstate, afr, alo, records, max_len, bs, device, cpath)
        arm_z[afr] = d[f"{afr}_z"]
        arm_z[alo] = d[f"{alo}_z"]

    p3_cache = cache_dir / f"progen3_3b_{tag}.npz"
    if report_only:
        d_p3 = dict(np.load(p3_cache))
    else:
        d_p3 = score_progen3_backbone(
            releases_dir / "proteinlens-progen3-3b-v44",
            records,
            max_len,
            16 if max_len <= 512 else 6,
            device,
            p3_cache,
        )
    arm_z["progen3_3b_fr"] = d_p3["progen3_3b_fr_z"]
    return combine_ensembles(arm_z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lockbox-dir", type=Path, required=True)
    ap.add_argument("--releases-dir", type=Path, default=PROJECT_DIR / "releases")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--skip-len1022", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or args.lockbox_dir
    cache_dir = out_dir / "scores_cache"
    spec = json.loads((args.lockbox_dir / "preregistered_spec.json").read_text())

    # Verify input SHA-256 provenance before scoring
    for fname, expected_sha in spec["input_sha256"].items():
        fpath = args.lockbox_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing pre-registered input: {fpath}")
        got = sha256_file(fpath)
        if got != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch on {fname}: expected {expected_sha}, got {got}")
    print(f"[eval] Pre-registered spec SHA-256 provenance VERIFIED ({spec['spec_version']})", flush=True)

    rows_512 = assemble_manifest(args.lockbox_dir, include_inrange=True)
    print(f"[eval] Assembled MAX_LEN=512 manifest: {len(rows_512):,} sequences", flush=True)
    arm_z_512 = run_scoring_pass(rows_512, args.releases_dir, cache_dir, 512, args.device, args.report_only)
    write_scores_tsv(out_dir / "lockbox_scores_len512.tsv", rows_512, arm_z_512)

    summary: Dict[str, Any] = {
        "spec_version": spec["spec_version"],
        "v44_split_sha256": spec["v44_split_sha256"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_len512_inrange": evaluate_slice(
            rows_512, arm_z_512, spec, nat_track="nat_inrange",
            syn_tracks=["track2_decoding", "track2_hybrid", "track1_pilot"],
        ),
        "eval_len512_long": evaluate_slice(
            rows_512, arm_z_512, spec, nat_track="nat_long", syn_tracks=["track3_long"],
        ),
    }

    if not args.skip_len1022:
        rows_1022 = assemble_manifest(args.lockbox_dir, include_inrange=False)
        print(f"[eval] Assembled MAX_LEN=1022 long manifest: {len(rows_1022):,} sequences", flush=True)
        arm_z_1022 = run_scoring_pass(rows_1022, args.releases_dir, cache_dir, 1022, args.device, args.report_only)
        write_scores_tsv(out_dir / "lockbox_scores_len1022.tsv", rows_1022, arm_z_1022)
        summary["eval_len1022_long"] = evaluate_slice(
            rows_1022, arm_z_1022, spec, nat_track="nat_long", syn_tracks=["track3_long"],
        )

    (out_dir / "lockbox_summary.json").write_text(json.dumps(summary, indent=2))
    report = format_report(summary)
    (out_dir / "lockbox_report.txt").write_text(report)
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
