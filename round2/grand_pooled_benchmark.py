#!/usr/bin/env python3
"""Grand Pooled Benchmark & Cross-Family / Cross-Architecture Generalization Study (Option 1).

CPU-only evaluation over cached ESM-2 (esm2_t33_650M_UR50D) embeddings (*_raw.npz) across:
  - sequences_round2/          (6 baseline models, 889-1000 seqs each)
  - round2/sequences_pilot/    (20 protocol cells, 200 seqs each)
  - sequences_wave3/           (11 clean Q(L)-matched cells; protmamba_base quarantined 2026-11-17, length-bugged)
  - sequences_wave4_filtered/  (10 de-novo-filtered cells, near_nat_id < 0.90)
  - round2/natural_strata_combined.fasta (3000 seqs: Pre2021_InDist, Post2021_Temporal, DarkMatter_Metagenomic)

Follows the exact de-confounding methodology of round2/esm2_probe.py:
  - Identical sequence quality filtering (common.is_valid_synthetic_seq)
  - Symmetric N-10 / C-5 interior token pooling (embs_trimmed) vs full 1..L (embs_full)
  - Within-fold Ridge residualization of [20-AA comp, len, log(len), L2 norm]
  - Strictly disjoint 5-fold stratified CV over the 3000 natural sequences (stratified by stratum)
  - Balanced 50:50 train and test priors

Never triggers a GPU ESM-2 forward pass; fails loudly if any required .npz cache is missing or hash-mismatched.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA_STR, is_valid_synthetic_seq, parse_fasta

MODEL_NAME = "esm2_t33_650M_UR50D"
TRIM_N = 10
TRIM_C = 5
SEED = 42
N_FOLDS = 5
MAX_WORKERS = min(6, max(1, os.cpu_count() or 1))


@dataclass(frozen=True)
class CellSpec:
    name: str
    wave: str            # "R2", "Pilot", "W3", "W4", "W3_superseded"
    dir_rel: str         # relative to REPO_ROOT
    arch: str            # 15 distinct base architectures
    family: str          # inductive-bias family
    conditioning: str    # "uncond", "structure", "homolog", "ec_tag", "partial", "primed", "scaffold"
    in_clean_pool: bool


CELL_SPECS: List[CellSpec] = [
    # --- Round 2 (6 cells, 6 base architectures) ---
    CellSpec("ESM-3_Open", "R2", "sequences_round2", "ESM-3", "Masked/Multimodal Tf", "structure", True),
    CellSpec("ESM-IF1", "R2", "sequences_round2", "ESM-IF1", "Structure/InvFold", "structure", True),
    CellSpec("EvoDiff", "R2", "sequences_round2", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", True),
    CellSpec("ProtGPT2", "R2", "sequences_round2", "ProtGPT2", "Dense AR Tf", "uncond", True),
    CellSpec("ProteinMPNN", "R2", "sequences_round2", "ProteinMPNN", "Structure/InvFold", "structure", True),
    CellSpec("Saprot", "R2", "sequences_round2", "Saprot", "Structure/InvFold", "structure", True),

    # --- Wave 3 clean (11 cells; 4 new base architectures + EvoDiff scale/qlfix) ---
    CellSpec("dplm_150m_base", "W3", "sequences_wave3", "DPLM", "Discrete Diffusion (Tf)", "uncond", True),
    CellSpec("dplm_650m_base", "W3", "sequences_wave3", "DPLM", "Discrete Diffusion (Tf)", "uncond", True),
    CellSpec("evo_38m_base", "W3", "sequences_wave3", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", True),
    CellSpec("evo_640m_qlfix", "W3", "sequences_wave3", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", True),
    CellSpec("progen2_large_fulldist", "W3", "sequences_wave3", "ProGen2", "Dense AR Tf", "uncond", True),
    CellSpec("progen2_xlarge_base", "W3", "sequences_wave3", "ProGen2", "Dense AR Tf", "uncond", True),
    CellSpec("rita_m_base", "W3", "sequences_wave3", "RITA", "Dense AR Tf", "uncond", True),
    CellSpec("rita_xl_base", "W3", "sequences_wave3", "RITA", "Dense AR Tf", "uncond", True),
    CellSpec("rita_xl_fulldist", "W3", "sequences_wave3", "RITA", "Dense AR Tf", "uncond", True),
    CellSpec("zymctrl_base", "W3", "sequences_wave3", "ZymCTRL", "Dense AR Tf", "ec_tag", True),
    CellSpec("zymctrl_fulldist", "W3", "sequences_wave3", "ZymCTRL", "Dense AR Tf", "ec_tag", True),

    # --- Wave 4 filtered (10 cells; 5 new base architectures incl. ProtMamba qlfix) ---
    CellSpec("dayhoff_170m_uncond", "W4", "sequences_wave4_filtered", "Dayhoff", "SSM/Hybrid", "uncond", True),
    CellSpec("dayhoff_3b_homolog", "W4", "sequences_wave4_filtered", "Dayhoff", "SSM/Hybrid", "homolog", True),
    CellSpec("dplm2_650m_invfold", "W4", "sequences_wave4_filtered", "DPLM-2", "Multimodal Diffusion", "structure", True),
    CellSpec("dplm2_650m_uncond", "W4", "sequences_wave4_filtered", "DPLM-2", "Multimodal Diffusion", "uncond", True),
    CellSpec("poet2_homolog", "W4", "sequences_wave4_filtered", "PoET-2", "Retrieval AR Tf", "homolog", True),
    CellSpec("poet2_struct", "W4", "sequences_wave4_filtered", "PoET-2", "Retrieval AR Tf", "structure", True),
    CellSpec("poet2_uncond", "W4", "sequences_wave4_filtered", "PoET-2", "Retrieval AR Tf", "uncond", True),
    CellSpec("progen3_762m_fulldist", "W4", "sequences_wave4_filtered", "ProGen3", "Sparse-MoE AR Tf", "uncond", True),
    CellSpec("progen3_762m_uncond", "W4", "sequences_wave4_filtered", "ProGen3", "Sparse-MoE AR Tf", "uncond", True),
    CellSpec("protmamba_qlfix", "W4", "sequences_wave4_filtered", "ProtMamba", "SSM/Mamba", "homolog", True),

    # --- Pilot (20 protocol cells across the 6 Round-2 base architectures) ---
    CellSpec("esm3_condtrack", "Pilot", "round2/sequences_pilot", "ESM-3", "Masked/Multimodal Tf", "structure", False),
    CellSpec("esm3_fewsteps", "Pilot", "round2/sequences_pilot", "ESM-3", "Masked/Multimodal Tf", "structure", False),
    CellSpec("esm3_t710", "Pilot", "round2/sequences_pilot", "ESM-3", "Masked/Multimodal Tf", "structure", False),
    CellSpec("evo_base", "Pilot", "round2/sequences_pilot", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", False),
    CellSpec("evo_order_entropy", "Pilot", "round2/sequences_pilot", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", False),
    CellSpec("evo_scaffold", "Pilot", "round2/sequences_pilot", "EvoDiff", "Discrete Diffusion (CNN)", "scaffold", False),
    CellSpec("evo_temp08", "Pilot", "round2/sequences_pilot", "EvoDiff", "Discrete Diffusion (CNN)", "uncond", False),
    CellSpec("if1_partial", "Pilot", "round2/sequences_pilot", "ESM-IF1", "Structure/InvFold", "partial", False),
    CellSpec("if1_t68", "Pilot", "round2/sequences_pilot", "ESM-IF1", "Structure/InvFold", "structure", False),
    CellSpec("mpnn_bbnoise", "Pilot", "round2/sequences_pilot", "ProteinMPNN", "Structure/InvFold", "structure", False),
    CellSpec("mpnn_partial", "Pilot", "round2/sequences_pilot", "ProteinMPNN", "Structure/InvFold", "partial", False),
    CellSpec("mpnn_t35", "Pilot", "round2/sequences_pilot", "ProteinMPNN", "Structure/InvFold", "structure", False),
    CellSpec("mpnn_v002", "Pilot", "round2/sequences_pilot", "ProteinMPNN", "Structure/InvFold", "structure", False),
    CellSpec("mpnn_v030", "Pilot", "round2/sequences_pilot", "ProteinMPNN", "Structure/InvFold", "structure", False),
    CellSpec("pg2_base", "Pilot", "round2/sequences_pilot", "ProtGPT2", "Dense AR Tf", "uncond", False),
    CellSpec("pg2_fulldist", "Pilot", "round2/sequences_pilot", "ProtGPT2", "Dense AR Tf", "uncond", False),
    CellSpec("pg2_primed", "Pilot", "round2/sequences_pilot", "ProtGPT2", "Dense AR Tf", "primed", False),
    CellSpec("pg2_reppen_off", "Pilot", "round2/sequences_pilot", "ProtGPT2", "Dense AR Tf", "uncond", False),
    CellSpec("sap_iter", "Pilot", "round2/sequences_pilot", "Saprot", "Structure/InvFold", "structure", False),
    CellSpec("sap_t68", "Pilot", "round2/sequences_pilot", "Saprot", "Structure/InvFold", "structure", False),

    # --- Superseded Wave 3 cell (length-bugged; Q(L) skew) ---
    # QUARANTINED 2026-11-17: data+cache moved to round2/quarantine_length_bug/.
    # Dropped from the grid entirely (was already excluded from all pooled/LOCO/LOAO
    # averages via the W3_superseded filter; only appeared as a standalone reference
    # row). Superseded by protmamba_qlfix. Do not re-add without the quarantined cache.
    # CellSpec("protmamba_base", "W3_superseded", "sequences_wave3", "ProtMamba", "SSM/Mamba", "homolog", False),
]


@dataclass
class CellData:
    spec: CellSpec
    seqs: List[str]
    embs_full: np.ndarray
    embs_trim: np.ndarray
    Z_full: np.ndarray
    Z_trim: np.ndarray


@dataclass
class NaturalData:
    seqs: List[str]
    strata: List[str]
    embs_full: np.ndarray
    embs_trim: np.ndarray
    Z_full: np.ndarray
    Z_trim: np.ndarray
    stratum_indices: Dict[str, np.ndarray]


# Globals populated in main() prior to fork() so worker processes inherit read-only via COW
_G_CELLS: Dict[str, CellData] = {}
_G_NAT: Optional[NaturalData] = None
_G_NAT_FOLDS: List[Tuple[np.ndarray, np.ndarray]] = []


def extract_stratum(header: str) -> str:
    m = re.search(r"stratum=([^\s]+)", header)
    return m.group(1) if m else "Natural_All"


def slice_seq(seq: str, trim_n: int = TRIM_N, trim_c: int = TRIM_C) -> str:
    end = len(seq) - trim_c if trim_c > 0 else len(seq)
    if end - trim_n >= 30:
        return seq[trim_n:end]
    return seq


def aa_comp_and_norm_features(seqs: Sequence[str], embs: np.ndarray) -> np.ndarray:
    """Compute [20-dim AA composition, length, log(length), embedding L2 norm]."""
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


def load_cached_npz(cache_path: Path, seqs: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly load cached ESM-2 embeddings; raise if missing or mismatched."""
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing required embedding cache: {cache_path}")
    seq_hash = hashlib.sha256("\n".join(seqs).encode("utf-8")).hexdigest()[:16]
    data = np.load(cache_path)
    got_hash = str(data.get("seq_hash", ""))
    got_n = int(data.get("trim_nterm", -1))
    got_c = int(data.get("trim_cterm", -1))
    if got_hash != seq_hash or got_n != TRIM_N or got_c != TRIM_C:
        raise ValueError(
            f"Cache mismatch for {cache_path}: hash {got_hash}!={seq_hash}, trim ({got_n},{got_c})!=({TRIM_N},{TRIM_C})"
        )
    return data["embs_full"].astype(np.float32), data["embs_trimmed"].astype(np.float32)


def load_all_data() -> Tuple[Dict[str, CellData], NaturalData]:
    cells: Dict[str, CellData] = {}
    for spec in CELL_SPECS:
        cdir = REPO_ROOT / spec.dir_rel
        fasta_path = cdir / f"{spec.name}.fasta"
        recs = parse_fasta(fasta_path)
        seqs = [s for _, s in recs if is_valid_synthetic_seq(s)]
        cache_path = cdir / ".emb_cache" / f"{spec.name}_{MODEL_NAME}_raw.npz"
        ef, et = load_cached_npz(cache_path, seqs)
        seqs_trim = [slice_seq(s) for s in seqs]
        zf = aa_comp_and_norm_features(seqs, ef)
        zt = aa_comp_and_norm_features(seqs_trim, et)
        cells[spec.name] = CellData(spec=spec, seqs=seqs, embs_full=ef, embs_trim=et, Z_full=zf, Z_trim=zt)

    nat_fasta = REPO_ROOT / "round2" / "natural_strata_combined.fasta"
    nat_recs = [(extract_stratum(h), s) for h, s in parse_fasta(nat_fasta) if is_valid_synthetic_seq(s)]
    nat_strata = [st for st, _ in nat_recs]
    nat_seqs = [s for _, s in nat_recs]
    nat_cache = REPO_ROOT / "sequences_round2" / ".emb_cache" / f"Natural_natural_strata_combined_{MODEL_NAME}_raw.npz"
    nef, net = load_cached_npz(nat_cache, nat_seqs)
    nat_seqs_trim = [slice_seq(s) for s in nat_seqs]
    nzf = aa_comp_and_norm_features(nat_seqs, nef)
    nzt = aa_comp_and_norm_features(nat_seqs_trim, net)

    stratum_indices: Dict[str, List[int]] = defaultdict(list)
    for i, st in enumerate(nat_strata):
        stratum_indices[st].append(i)
    stratum_map = {k: np.array(v, dtype=int) for k, v in stratum_indices.items()}

    return cells, NaturalData(
        seqs=nat_seqs,
        strata=nat_strata,
        embs_full=nef,
        embs_trim=net,
        Z_full=nzf,
        Z_trim=nzt,
        stratum_indices=stratum_map,
    )


def get_nat_folds(nat: NaturalData, n_folds: int = N_FOLDS, seed: int = SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(nat.embs_trim, nat.strata))


def sample_weighted_cells(
    cell_names: Sequence[str],
    cells: Dict[str, CellData],
    total_target: int,
    rng: np.random.RandomState,
    mode: str,
    subset_indices: Optional[Dict[str, np.ndarray]] = None,
    weight_by: str = "cell",
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample up to `total_target` synthetic embeddings balanced equally per cell or per base architecture."""
    embs_list: List[np.ndarray] = []
    Z_list: List[np.ndarray] = []

    if weight_by == "cell":
        n_per = max(1, total_target // len(cell_names))
        for cname in cell_names:
            cd = cells[cname]
            X = cd.embs_full if mode == "full" else cd.embs_trim
            Z = cd.Z_full if mode == "full" else cd.Z_trim
            pool = subset_indices[cname] if subset_indices is not None else np.arange(len(X))
            take = min(n_per, len(pool))
            pick = rng.choice(pool, take, replace=False)
            embs_list.append(X[pick])
            Z_list.append(Z[pick])
    elif weight_by == "arch":
        by_arch: Dict[str, List[str]] = defaultdict(list)
        for cname in cell_names:
            by_arch[cells[cname].spec.arch].append(cname)
        arches = sorted(by_arch.keys())
        n_per_arch = max(1, total_target // len(arches))
        for arch in arches:
            cnames = sorted(by_arch[arch])
            base_q, rem = divmod(n_per_arch, len(cnames))
            for idx_c, cname in enumerate(cnames):
                want = base_q + (1 if idx_c < rem else 0)
                if want == 0:
                    continue
                cd = cells[cname]
                X = cd.embs_full if mode == "full" else cd.embs_trim
                Z = cd.Z_full if mode == "full" else cd.Z_trim
                pool = subset_indices[cname] if subset_indices is not None else np.arange(len(X))
                take = min(want, len(pool))
                pick = rng.choice(pool, take, replace=False)
                embs_list.append(X[pick])
                Z_list.append(Z[pick])
    else:
        raise ValueError(f"Unknown weight_by={weight_by}")

    return np.vstack(embs_list), np.vstack(Z_list)


def fit_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: Optional[np.ndarray] = None,
    seed: int = SEED,
) -> Tuple[Optional[StandardScaler], Optional[Ridge], StandardScaler, LogisticRegression]:
    if Z_tr is not None:
        z_scaler = StandardScaler()
        Z_tr_s = z_scaler.fit_transform(Z_tr)
        reg = Ridge(alpha=1.0).fit(Z_tr_s, X_tr)
        X_tr_use = X_tr - reg.predict(Z_tr_s)
    else:
        z_scaler, reg = None, None
        X_tr_use = X_tr
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_use)
    clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed)
    clf.fit(X_tr_s, y_tr)
    return z_scaler, reg, scaler, clf


def score_probe(
    probe: Tuple[Optional[StandardScaler], Optional[Ridge], StandardScaler, LogisticRegression],
    X_te: np.ndarray,
    y_te: np.ndarray,
    Z_te: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    z_scaler, reg, scaler, clf = probe
    if reg is not None and z_scaler is not None and Z_te is not None:
        X_te_use = X_te - reg.predict(z_scaler.transform(Z_te))
    else:
        X_te_use = X_te
    X_te_s = scaler.transform(X_te_use)
    probs = clf.predict_proba(X_te_s)[:, 1]
    preds = (probs >= 0.5).astype(int)
    pos_mask = y_te == 1
    auroc = float(roc_auc_score(y_te, probs))
    acc = float(accuracy_score(y_te, preds))
    tpr = float(np.mean(preds[pos_mask] == 1)) if np.any(pos_mask) else float("nan")
    return auroc, acc, tpr


def summarize_metrics(vals: List[Tuple[float, float, float]]) -> Dict[str, Tuple[float, float]]:
    return {
        "auroc": (float(np.mean([v[0] for v in vals])), float(np.std([v[0] for v in vals]))),
        "acc": (float(np.mean([v[1] for v in vals])), float(np.std([v[1] for v in vals]))),
        "tpr": (float(np.mean([v[2] for v in vals])), float(np.std([v[2] for v in vals]))),
    }


def eval_multi_transfer_5fold(
    train_cells: Sequence[str],
    eval_groups: Dict[str, List[str]],
    cells: Dict[str, CellData],
    nat: NaturalData,
    nat_folds: List[Tuple[np.ndarray, np.ndarray]],
    train_weight_by: str = "cell",
    seed: int = SEED,
) -> Dict[str, Dict[str, Dict[str, Tuple[float, float]]]]:
    """Fit probe ONCE per fold & mode on train_cells vs 80% naturals; evaluate on each group in eval_groups."""
    tr_set = set(train_cells)
    for gname, gcells in eval_groups.items():
        assert tr_set.isdisjoint(set(gcells)), f"Leakage in group {gname}: {tr_set & set(gcells)}"

    accum: Dict[str, Dict[str, List[Tuple[float, float, float]]]] = {
        gname: {"full": [], "trim": [], "resid": []} for gname in eval_groups
    }

    for fold_i, (nat_tr_idx, nat_te_idx) in enumerate(nat_folds):
        f_rng = np.random.RandomState(seed + 100 * fold_i)
        for mode_key, emb_mode, do_res in [("full", "full", False), ("trim", "trim", False), ("resid", "trim", True)]:
            X_syn_tr, Z_syn_tr = sample_weighted_cells(
                train_cells, cells, len(nat_tr_idx), f_rng, mode=emb_mode, weight_by=train_weight_by
            )
            n_tr_bal = min(len(X_syn_tr), len(nat_tr_idx))
            nat_tr_sub = f_rng.choice(nat_tr_idx, n_tr_bal, replace=False)

            X_nat_all = nat.embs_full if emb_mode == "full" else nat.embs_trim
            Z_nat_all = nat.Z_full if emb_mode == "full" else nat.Z_trim

            X_tr = np.vstack([X_syn_tr[:n_tr_bal], X_nat_all[nat_tr_sub]])
            Z_tr = np.vstack([Z_syn_tr[:n_tr_bal], Z_nat_all[nat_tr_sub]])
            y_tr = np.concatenate([np.ones(n_tr_bal), np.zeros(n_tr_bal)])

            probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=seed)

            for gidx, (gname, gcells) in enumerate(sorted(eval_groups.items())):
                te_rng = np.random.RandomState(seed + 100 * fold_i + 1000 + gidx)
                if len(gcells) == 1:
                    cd = cells[gcells[0]]
                    X_pool = cd.embs_full if emb_mode == "full" else cd.embs_trim
                    Z_pool = cd.Z_full if emb_mode == "full" else cd.Z_trim
                    n_te_each = min(len(X_pool), len(nat_te_idx))
                    pick_s = te_rng.choice(len(X_pool), n_te_each, replace=False)
                    X_syn_te, Z_syn_te = X_pool[pick_s], Z_pool[pick_s]
                else:
                    X_syn_te, Z_syn_te = sample_weighted_cells(
                        gcells, cells, len(nat_te_idx), te_rng, mode=emb_mode, weight_by="cell"
                    )
                    n_te_each = min(len(X_syn_te), len(nat_te_idx))
                    X_syn_te, Z_syn_te = X_syn_te[:n_te_each], Z_syn_te[:n_te_each]

                nat_te_sub = te_rng.choice(nat_te_idx, n_te_each, replace=False)
                X_te = np.vstack([X_syn_te, X_nat_all[nat_te_sub]])
                Z_te = np.vstack([Z_syn_te, Z_nat_all[nat_te_sub]])
                y_te = np.concatenate([np.ones(n_te_each), np.zeros(n_te_each)])
                accum[gname][mode_key].append(score_probe(probe, X_te, y_te, Z_te=Z_te if do_res else None))

    return {
        gname: {m: summarize_metrics(vals) for m, vals in m_dict.items()}
        for gname, m_dict in accum.items()
    }


def _worker_multi_transfer(job: Tuple[str, List[str], Dict[str, List[str]], str]) -> Tuple[str, Dict]:
    job_id, train_cells, eval_groups, weight_by = job
    assert _G_NAT is not None
    res = eval_multi_transfer_5fold(train_cells, eval_groups, _G_CELLS, _G_NAT, _G_NAT_FOLDS, weight_by, SEED)
    return job_id, res


def eval_within_cell_cv(cell_name: str, cells: Dict[str, CellData], nat: NaturalData, seed: int = SEED) -> Dict:
    cd = cells[cell_name]
    rng = np.random.RandomState(seed)
    n_each = min(len(cd.seqs), len(nat.seqs))
    syn_idx = rng.choice(len(cd.seqs), n_each, replace=False)
    if n_each < len(nat.seqs):
        skf_sub = StratifiedKFold(n_splits=max(2, len(nat.seqs) // n_each), shuffle=True, random_state=seed)
        _, pick_nat = next(skf_sub.split(nat.embs_trim, nat.strata))
        nat_idx = rng.choice(pick_nat, n_each, replace=False) if len(pick_nat) > n_each else rng.choice(len(nat.seqs), n_each, replace=False)
    else:
        nat_idx = np.arange(len(nat.seqs))

    y = np.concatenate([np.ones(n_each), np.zeros(n_each)])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    res: Dict[str, List[Tuple[float, float, float]]] = {"full": [], "trim": [], "resid": []}

    for tr_i, te_i in skf.split(np.zeros(2 * n_each), y):
        for mode_key, X_syn, X_nat, Z_syn, Z_nat, do_res in [
            ("full", cd.embs_full[syn_idx], nat.embs_full[nat_idx], cd.Z_full[syn_idx], nat.Z_full[nat_idx], False),
            ("trim", cd.embs_trim[syn_idx], nat.embs_trim[nat_idx], cd.Z_trim[syn_idx], nat.Z_trim[nat_idx], False),
            ("resid", cd.embs_trim[syn_idx], nat.embs_trim[nat_idx], cd.Z_trim[syn_idx], nat.Z_trim[nat_idx], True),
        ]:
            X_all = np.vstack([X_syn, X_nat])
            Z_all = np.vstack([Z_syn, Z_nat])
            probe = fit_probe(X_all[tr_i], y[tr_i], Z_tr=Z_all[tr_i] if do_res else None, seed=seed)
            res[mode_key].append(score_probe(probe, X_all[te_i], y[te_i], Z_te=Z_all[te_i] if do_res else None))

    return {k: summarize_metrics(v) for k, v in res.items()}


def eval_stratum_specificity_cell(cell_name: str, cells: Dict[str, CellData], nat: NaturalData, seed: int = SEED) -> Dict:
    cd = cells[cell_name]
    indist_idx = nat.stratum_indices["Pre2021_InDist"]
    temp_idx = nat.stratum_indices["Post2021_Temporal"]
    dark_idx = nat.stratum_indices["DarkMatter_Metagenomic"]

    rng = np.random.RandomState(seed)
    n_avail = min(len(cd.seqs), len(indist_idx))
    syn_pick = rng.choice(len(cd.seqs), n_avail, replace=False)
    nat_pick = rng.choice(indist_idx, n_avail, replace=False)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    dummy = np.zeros(n_avail, dtype=int)

    ind_aucs, temp_aucs, temp_specs, dark_aucs, dark_specs = [], [], [], [], []
    for (s_tr, s_te), (n_tr, n_te) in zip(skf.split(np.zeros(n_avail), dummy), skf.split(np.zeros(n_avail), dummy)):
        X_tr = np.vstack([cd.embs_trim[syn_pick[s_tr]], nat.embs_trim[nat_pick[n_tr]]])
        y_tr = np.concatenate([np.ones(len(s_tr)), np.zeros(len(n_tr))])
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=seed).fit(X_tr_s, y_tr)

        X_syn_te = cd.embs_trim[syn_pick[s_te]]
        X_ind = np.vstack([X_syn_te, nat.embs_trim[nat_pick[n_te]]])
        y_ind = np.concatenate([np.ones(len(s_te)), np.zeros(len(n_te))])
        ind_aucs.append(roc_auc_score(y_ind, clf.predict_proba(scaler.transform(X_ind))[:, 1]))

        X_tmp = np.vstack([X_syn_te, nat.embs_trim[temp_idx]])
        y_tmp = np.concatenate([np.ones(len(s_te)), np.zeros(len(temp_idx))])
        X_tmp_s = scaler.transform(X_tmp)
        temp_aucs.append(roc_auc_score(y_tmp, clf.predict_proba(X_tmp_s)[:, 1]))
        temp_specs.append(float(np.mean(clf.predict(X_tmp_s)[len(s_te):] == 0)))

        X_drk = np.vstack([X_syn_te, nat.embs_trim[dark_idx]])
        y_drk = np.concatenate([np.ones(len(s_te)), np.zeros(len(dark_idx))])
        X_drk_s = scaler.transform(X_drk)
        dark_aucs.append(roc_auc_score(y_drk, clf.predict_proba(X_drk_s)[:, 1]))
        dark_specs.append(float(np.mean(clf.predict(X_drk_s)[len(s_te):] == 0)))

    return {
        "indist_auroc": (float(np.mean(ind_aucs)), float(np.std(ind_aucs))),
        "temp_auroc": (float(np.mean(temp_aucs)), float(np.std(temp_aucs))),
        "temp_spec": (float(np.mean(temp_specs)), float(np.std(temp_specs))),
        "dark_auroc": (float(np.mean(dark_aucs)), float(np.std(dark_aucs))),
        "dark_spec": (float(np.mean(dark_specs)), float(np.std(dark_specs))),
    }


def _worker_cell_diag(cname: str) -> Tuple[str, Dict, Dict]:
    assert _G_NAT is not None
    return cname, eval_within_cell_cv(cname, _G_CELLS, _G_NAT, SEED), eval_stratum_specificity_cell(cname, _G_CELLS, _G_NAT, SEED)


def main() -> None:
    global _G_CELLS, _G_NAT, _G_NAT_FOLDS
    t0 = time.time()
    print(f"Loading cached ESM-2 embeddings (CPU-only, workers={MAX_WORKERS})...")
    cells, nat = load_all_data()
    nat_folds = get_nat_folds(nat, n_folds=N_FOLDS, seed=SEED)
    _G_CELLS = cells
    _G_NAT = nat
    _G_NAT_FOLDS = nat_folds

    clean_pool_names = [s.name for s in CELL_SPECS if s.in_clean_pool]
    pilot_names = [s.name for s in CELL_SPECS if s.wave == "Pilot"]
    all_47_names = [s.name for s in CELL_SPECS if s.wave != "W3_superseded"]
    clean_arches = sorted({cells[n].spec.arch for n in clean_pool_names})

    assert len(clean_pool_names) == 27
    assert len(clean_arches) == 15
    assert len(all_47_names) == 47

    ctx = mp.get_context("fork")
    lines: List[str] = []
    p = lines.append

    p("=" * 116)
    p("GRAND POOLED BENCHMARK & CROSS-FAMILY / CROSS-ARCHITECTURE GENERALIZATION STUDY (OPTION 1)")
    p("=" * 116)
    p(f"Embeddings      : {MODEL_NAME} (1280-dim, cached *_raw.npz, CPU-only)")
    p(f"Classifier      : LogisticRegression(L2, C=1.0, max_iter=2000), 5-fold stratified CV over 3,000 naturals")
    p(f"Natural Pool    : {len(nat.seqs)} seqs (Pre2021_InDist=1000, Post2021_Temporal=1000, DarkMatter_Metagenomic=1000)")
    p(f"Clean Pool      : {len(clean_pool_names)} Q(L)-matched cells across {len(clean_arches)} base architectures (6 R2 + 11 W3 + 10 W4_filtered)")
    p(f"Total Cell Grid : {len(all_47_names)} clean cells (6 R2 + 20 Pilot + 11 W3 + 10 W4_filtered); protmamba_base quarantined 2026-11-17 (length-bugged)")
    p(f"De-confounding  : Symmetric N-{TRIM_N}/C-{TRIM_C} interior pooling + within-fold Ridge residualization [20-AA, len, log(len), L2_norm]")

    # ==============================================================================================
    # SECTION 1: UNIFIED CLEAN BENCHMARK POOL (27 cells across 15 base architectures)
    # ==============================================================================================
    t1 = time.time()
    print("Running Section 1: Unified Clean Benchmark Pool (27 cells / 15 architectures)...")
    p(f"\n{'=' * 116}")
    p("1. UNIFIED CLEAN BENCHMARK POOL (27 clean Q(L)-matched cells across 15 base architectures)")
    p(f"{'=' * 116}")

    rng_s1 = np.random.RandomState(SEED)
    cell_folds_200: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    cell_folds_all: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for cname in clean_pool_names:
        n_c = len(cells[cname].seqs)
        skf_all = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cell_folds_all[cname] = list(skf_all.split(np.zeros(n_c), np.zeros(n_c, dtype=int)))

        cap = min(200, n_c)
        sub_idx = rng_s1.choice(n_c, cap, replace=False) if n_c > 200 else np.arange(n_c)
        skf_200 = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        cell_folds_200[cname] = [
            (sub_idx[tr], sub_idx[te]) for tr, te in skf_200.split(np.zeros(cap), np.zeros(cap, dtype=int))
        ]

    def run_pooled_cv(weight_by: str, cap_200: bool) -> Dict[str, Dict[str, Tuple[float, float]]]:
        folds_map = cell_folds_200 if cap_200 else cell_folds_all
        res: Dict[str, List[Tuple[float, float, float]]] = {"full": [], "trim": [], "resid": []}
        for fold_i, (nat_tr_idx, nat_te_idx) in enumerate(nat_folds):
            f_rng = np.random.RandomState(SEED + 100 * fold_i)
            tr_sub = {c: folds_map[c][fold_i][0] for c in clean_pool_names}
            te_sub = {c: folds_map[c][fold_i][1] for c in clean_pool_names}
            tr_target = 2376 if weight_by == "cell" else 2325
            te_target = 594 if weight_by == "cell" else 525

            for mode_key, emb_mode, do_res in [("full", "full", False), ("trim", "trim", False), ("resid", "trim", True)]:
                X_syn_tr, Z_syn_tr = sample_weighted_cells(
                    clean_pool_names, cells, tr_target, f_rng, mode=emb_mode, subset_indices=tr_sub, weight_by=weight_by
                )
                X_syn_te, Z_syn_te = sample_weighted_cells(
                    clean_pool_names, cells, te_target, f_rng, mode=emb_mode, subset_indices=te_sub, weight_by=weight_by
                )
                nat_tr_pick = f_rng.choice(nat_tr_idx, len(X_syn_tr), replace=False)
                nat_te_pick = f_rng.choice(nat_te_idx, len(X_syn_te), replace=False)

                X_nat_all = nat.embs_full if emb_mode == "full" else nat.embs_trim
                Z_nat_all = nat.Z_full if emb_mode == "full" else nat.Z_trim

                X_tr = np.vstack([X_syn_tr, X_nat_all[nat_tr_pick]])
                Z_tr = np.vstack([Z_syn_tr, Z_nat_all[nat_tr_pick]])
                y_tr = np.concatenate([np.ones(len(X_syn_tr)), np.zeros(len(nat_tr_pick))])

                X_te = np.vstack([X_syn_te, X_nat_all[nat_te_pick]])
                Z_te = np.vstack([Z_syn_te, Z_nat_all[nat_te_pick]])
                y_te = np.concatenate([np.ones(len(X_syn_te)), np.zeros(len(nat_te_pick))])

                probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=SEED)
                res[mode_key].append(score_probe(probe, X_te, y_te, Z_te=Z_te if do_res else None))
        return {k: summarize_metrics(v) for k, v in res.items()}

    pool_cell_200 = run_pooled_cv("cell", cap_200=True)
    pool_arch_200 = run_pooled_cv("arch", cap_200=True)
    pool_arch_all = run_pooled_cv("arch", cap_200=False)

    p("\n1a. Pooled 5-Fold Stratified CV (50:50 balanced train & test, zero natural or synthetic fold overlap):")
    p(f"  {'Weighting Scheme':<44} | {'Full (1..L)':<24} | {'Trimmed (N-10,C-5)':<24} | {'Trim + Residualized':<24}")
    p("  " + "-" * 112)
    for label, res_d in [
        ("Per-Cell Equal (27 cells, R2=200/cell)", pool_cell_200),
        ("Per-Arch Equal (15 archs, R2=200/cell)", pool_arch_200),
        ("Per-Arch Equal (15 archs, R2 full pool)", pool_arch_all),
    ]:
        p(
            f"  {label:<44} | "
            f"{res_d['full']['auroc'][0]:.3f}±{res_d['full']['auroc'][1]:.3f} (Acc {res_d['full']['acc'][0]:.3f}) | "
            f"{res_d['trim']['auroc'][0]:.3f}±{res_d['trim']['auroc'][1]:.3f} (Acc {res_d['trim']['acc'][0]:.3f}) | "
            f"{res_d['resid']['auroc'][0]:.3f}±{res_d['resid']['auroc'][1]:.3f} (Acc {res_d['resid']['acc'][0]:.3f})"
        )

    p("\n1b. Pooled Natural-Stratum Specificity (Train on Pre2021_InDist ONLY vs 27-cell Pool -> Unseen Natural Strata):")
    indist_idx = nat.stratum_indices["Pre2021_InDist"]
    temp_idx = nat.stratum_indices["Post2021_Temporal"]
    dark_idx = nat.stratum_indices["DarkMatter_Metagenomic"]
    skf_ind = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    ind_folds = list(skf_ind.split(np.zeros(len(indist_idx)), np.zeros(len(indist_idx), dtype=int)))

    for weight_by, wlabel in [("cell", "Per-Cell Equal (27 cells)"), ("arch", "Per-Arch Equal (15 archs)")]:
        p(f"  [{wlabel}]")
        p(f"  {'Mode':<22} | {'InDist Test AUROC (Spec)':<27} | {'Post2021_Temporal AUROC (Spec)':<32} | {'DarkMatter_Metagenomic AUROC (Spec)':<34}")
        p("  " + "-" * 112)
        for mode_key, mname, emb_mode, do_res in [
            ("full", "Full (1..L)", "full", False),
            ("trim", "Trimmed (N-10,C-5)", "trim", False),
            ("resid", "Trim + Residualized", "trim", True),
        ]:
            ind_a, ind_s, tmp_a, tmp_s, drk_a, drk_s = [], [], [], [], [], []
            for fold_i, (itr, ite) in enumerate(ind_folds):
                f_rng = np.random.RandomState(SEED + 200 * fold_i)
                tr_sub = {c: cell_folds_200[c][fold_i][0] for c in clean_pool_names}
                te_sub = {c: cell_folds_200[c][fold_i][1] for c in clean_pool_names}
                tr_target = (len(itr) // 27) * 27 if weight_by == "cell" else (len(itr) // 15) * 15
                te_target = (len(ite) // 27) * 27 if weight_by == "cell" else (len(ite) // 15) * 15

                X_syn_tr, Z_syn_tr = sample_weighted_cells(
                    clean_pool_names, cells, tr_target, f_rng, mode=emb_mode, subset_indices=tr_sub, weight_by=weight_by
                )
                X_syn_te, Z_syn_te = sample_weighted_cells(
                    clean_pool_names, cells, te_target, f_rng, mode=emb_mode, subset_indices=te_sub, weight_by=weight_by
                )
                X_nat_all = nat.embs_full if emb_mode == "full" else nat.embs_trim
                Z_nat_all = nat.Z_full if emb_mode == "full" else nat.Z_trim

                nat_tr_global = indist_idx[itr[: len(X_syn_tr)]]
                nat_te_global = indist_idx[ite]

                X_tr = np.vstack([X_syn_tr, X_nat_all[nat_tr_global]])
                Z_tr = np.vstack([Z_syn_tr, Z_nat_all[nat_tr_global]])
                y_tr = np.concatenate([np.ones(len(X_syn_tr)), np.zeros(len(nat_tr_global))])

                probe = fit_probe(X_tr, y_tr, Z_tr=Z_tr if do_res else None, seed=SEED)
                z_scaler, reg, scaler, clf = probe

                for nat_eval_idx, a_list, s_list in [
                    (nat_te_global, ind_a, ind_s),
                    (temp_idx, tmp_a, tmp_s),
                    (dark_idx, drk_a, drk_s),
                ]:
                    X_te_raw = np.vstack([X_syn_te, X_nat_all[nat_eval_idx]])
                    Z_te_raw = np.vstack([Z_syn_te, Z_nat_all[nat_eval_idx]])
                    y_te = np.concatenate([np.ones(len(X_syn_te)), np.zeros(len(nat_eval_idx))])
                    if reg is not None and z_scaler is not None:
                        X_te_use = X_te_raw - reg.predict(z_scaler.transform(Z_te_raw))
                    else:
                        X_te_use = X_te_raw
                    X_te_s = scaler.transform(X_te_use)
                    probs = clf.predict_proba(X_te_s)[:, 1]
                    preds = (probs >= 0.5).astype(int)
                    a_list.append(roc_auc_score(y_te, probs))
                    s_list.append(float(np.mean(preds[len(X_syn_te):] == 0)))

            p(
                f"  {mname:<22} | "
                f"{np.mean(ind_a):.3f}±{np.std(ind_a):.3f} (Spec {np.mean(ind_s)*100:4.1f}%) | "
                f"{np.mean(tmp_a):.3f}±{np.std(tmp_a):.3f} (Spec {np.mean(tmp_s)*100:4.1f}%)      | "
                f"{np.mean(drk_a):.3f}±{np.std(drk_a):.3f} (Spec {np.mean(drk_s)*100:4.1f}%)"
            )
    print(f"  Section 1 done in {time.time() - t1:.1f}s")

    # ==============================================================================================
    # SECTION 2: LEAVE-ONE-CELL-OUT (LOCO) & LEAVE-ONE-ARCHITECTURE-OUT (LOAO)
    # ==============================================================================================
    t2 = time.time()
    print("Running Section 2: LOCO (27 cells) & LOAO (15 architectures + DPLM/DPLM-2)...")
    p(f"\n{'=' * 116}")
    p("2. LEAVE-ONE-CELL-OUT (LOCO) & LEAVE-ONE-ARCHITECTURE-OUT (LOAO) OVER THE 27-CELL CLEAN POOL")
    p(f"{'=' * 116}")

    loco_jobs = [
        (f"loco:{cname}", [c for c in clean_pool_names if c != cname], {cname: [cname]}, "cell")
        for cname in clean_pool_names
    ]
    loao_jobs = []
    for arch in clean_arches:
        held_cells = [c for c in clean_pool_names if cells[c].spec.arch == arch]
        train_pool = [c for c in clean_pool_names if cells[c].spec.arch != arch]
        eval_groups = {"_ARCH_POOLED_": held_cells}
        for hc in held_cells:
            eval_groups[hc] = [hc]
        # Attach pilot cells of this arch to the exact same LOAO probe (saves 20 redundant fits in Section 4!)
        for pname in pilot_names:
            if cells[pname].spec.arch == arch:
                eval_groups[pname] = [pname]
        loao_jobs.append((f"loao:{arch}", train_pool, eval_groups, "arch"))

    dplm_all = [c for c in clean_pool_names if cells[c].spec.arch in ("DPLM", "DPLM-2")]
    dplm_train = [c for c in clean_pool_names if c not in dplm_all]
    loao_jobs.append(("loao_sf:DPLM+DPLM-2", dplm_train, {"_SF_POOLED_": dplm_all}, "arch"))

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        sec2_out = dict(ex.map(_worker_multi_transfer, loco_jobs + loao_jobs))

    loco_results = {cname: sec2_out[f"loco:{cname}"][cname] for cname in clean_pool_names}
    loao_arch_results: Dict[str, Dict] = {}
    loao_cell_results: Dict[str, Dict] = {}
    for arch in clean_arches:
        gmap = sec2_out[f"loao:{arch}"]
        loao_arch_results[arch] = gmap["_ARCH_POOLED_"]
        for k, v in gmap.items():
            if k != "_ARCH_POOLED_":
                loao_cell_results[k] = v
    r_dplm_sf = sec2_out["loao_sf:DPLM+DPLM-2"]["_SF_POOLED_"]

    p("\n2a. Leave-One-Cell-Out (LOCO: train on 26 other clean cells, per-cell equal weight -> test held-out cell):")
    p(f"  {'Held-out Cell':<24} {'Wave':<4} {'Arch':<12} {'N':>4} | {'Full AUROC (TPR@50%)':<22} | {'Trim AUROC (TPR@50%)':<22} | {'Resid AUROC (TPR@50%)':<22}")
    p("  " + "-" * 114)
    for cname in clean_pool_names:
        r = loco_results[cname]
        sp = cells[cname].spec
        p(
            f"  {cname:<24} {sp.wave:<4} {sp.arch:<12} {len(cells[cname].seqs):>4} | "
            f"{r['full']['auroc'][0]:.3f}±{r['full']['auroc'][1]:.3f} ({r['full']['tpr'][0]*100:4.1f}%) | "
            f"{r['trim']['auroc'][0]:.3f}±{r['trim']['auroc'][1]:.3f} ({r['trim']['tpr'][0]*100:4.1f}%) | "
            f"{r['resid']['auroc'][0]:.3f}±{r['resid']['auroc'][1]:.3f} ({r['resid']['tpr'][0]*100:4.1f}%)"
        )

    p("\n2b. Leave-One-Architecture-Out (LOAO: hold out ALL cells/scales/protocols of a base architecture):")
    p("    Training pool uses per-architecture equal weighting across the 14 remaining base architectures.")
    p(f"  {'Held-out Architecture':<22} {'#Cells':>6} | {'Full AUROC (TPR@50%)':<22} | {'Trim AUROC (TPR@50%)':<22} | {'Resid AUROC (TPR@50%)':<22}")
    p("  " + "-" * 106)
    for arch in clean_arches:
        held_cells = [c for c in clean_pool_names if cells[c].spec.arch == arch]
        r_arch = loao_arch_results[arch]
        p(
            f"  {arch:<22} {len(held_cells):>6} | "
            f"{r_arch['full']['auroc'][0]:.3f}±{r_arch['full']['auroc'][1]:.3f} ({r_arch['full']['tpr'][0]*100:4.1f}%) | "
            f"{r_arch['trim']['auroc'][0]:.3f}±{r_arch['trim']['auroc'][1]:.3f} ({r_arch['trim']['tpr'][0]*100:4.1f}%) | "
            f"{r_arch['resid']['auroc'][0]:.3f}±{r_arch['resid']['auroc'][1]:.3f} ({r_arch['resid']['tpr'][0]*100:4.1f}%)"
        )
    p("  " + "-" * 106)
    p(
        f"  {'[SuperFam] DPLM+DPLM-2':<22} {len(dplm_all):>6} | "
        f"{r_dplm_sf['full']['auroc'][0]:.3f}±{r_dplm_sf['full']['auroc'][1]:.3f} ({r_dplm_sf['full']['tpr'][0]*100:4.1f}%) | "
        f"{r_dplm_sf['trim']['auroc'][0]:.3f}±{r_dplm_sf['trim']['auroc'][1]:.3f} ({r_dplm_sf['trim']['tpr'][0]*100:4.1f}%) | "
        f"{r_dplm_sf['resid']['auroc'][0]:.3f}±{r_dplm_sf['resid']['auroc'][1]:.3f} ({r_dplm_sf['resid']['tpr'][0]*100:4.1f}%)"
    )

    p("\n2c. Per-Cell Breakdown Under Architecture-Level Holdout (LOAO per cell across all 27 clean cells):")
    p(f"  {'Held-out Cell':<24} {'Held-out Arch':<14} | {'Full AUROC (TPR@50%)':<22} | {'Trim AUROC (TPR@50%)':<22} | {'Resid AUROC (TPR@50%)':<22}")
    p("  " + "-" * 112)
    for cname in clean_pool_names:
        r = loao_cell_results[cname]
        p(
            f"  {cname:<24} {cells[cname].spec.arch:<14} | "
            f"{r['full']['auroc'][0]:.3f}±{r['full']['auroc'][1]:.3f} ({r['full']['tpr'][0]*100:4.1f}%) | "
            f"{r['trim']['auroc'][0]:.3f}±{r['trim']['auroc'][1]:.3f} ({r['trim']['tpr'][0]*100:4.1f}%) | "
            f"{r['resid']['auroc'][0]:.3f}±{r['resid']['auroc'][1]:.3f} ({r['resid']['tpr'][0]*100:4.1f}%)"
        )
    print(f"  Section 2 done in {time.time() - t2:.1f}s")

    # ==============================================================================================
    # SECTION 3: TARGETED HOMOLOG-CONDITIONING & SSM RESCUE ABLATION
    # ==============================================================================================
    t3 = time.time()
    print("Running Section 3: Homolog-Conditioning & SSM Rescue Ablation...")
    p(f"\n{'=' * 116}")
    p("3. TARGETED HOMOLOG-CONDITIONING & SSM RESCUE ABLATION (The Key Scientific Question)")
    p(f"{'=' * 116}")

    r2_pool = [s.name for s in CELL_SPECS if s.wave == "R2"]
    homolog_cells = {"poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix"}
    ssm_cells = {"dayhoff_170m_uncond", "dayhoff_3b_homolog", "protmamba_qlfix"}
    uncond_struct_24 = [c for c in clean_pool_names if c not in homolog_cells]
    no_ssm_24 = [c for c in clean_pool_names if c not in ssm_cells]
    target_eval_cells = ["poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix", "dayhoff_170m_uncond"]

    def get_ablation_configs(target: str) -> List[Tuple[str, str, List[str]]]:
        t_arch = cells[target].spec.arch
        configs: List[Tuple[str, str, List[str]]] = [
            ("a", "(a) Round-2 only (6 models)", r2_pool),
            ("b", "(b) Uncond+Struct excl. all 3 homologs", [c for c in uncond_struct_24 if c != target]),
            ("b_arch", "(b') Uncond+Struct excl. target arch & homologs", [c for c in uncond_struct_24 if cells[c].spec.arch != t_arch]),
            ("c", "(c) Leave-1-Homolog-Model-Out (26 cells, +2 homologs)", [c for c in clean_pool_names if c != target]),
            ("c_arch", "(c-arch) Leave-1-Homolog-Arch-Out (+2 homologs, no same arch)", [c for c in clean_pool_names if cells[c].spec.arch != t_arch]),
            (
                "d1",
                "(d1) No-SSM Pool (non-SSM cells; excl. poet2_homolog when target)"
                if target == "poet2_homolog"
                else "(d1) No-SSM Pool (24 non-SSM cells, incl. poet2_homolog)",
                [c for c in no_ssm_24 if c != target],
            ),
            ("d2", "(d2) Leave-1-SSM-Out (26 cells: other SSMs + all others)", [c for c in clean_pool_names if c != target]),
        ]
        if target in ("dayhoff_170m_uncond", "dayhoff_3b_homolog"):
            configs.append((
                "d3",
                "(d3) Cross-SSM only (no Dayhoff in train; protmamba_qlfix is only SSM)",
                [c for c in clean_pool_names if cells[c].spec.arch != "Dayhoff"],
            ))
        if target == "dayhoff_170m_uncond":
            configs.append((
                "d4",
                "(d4) Uncond+Struct + Dayhoff_3b + ProtMamba (no poet2_homolog)",
                [c for c in clean_pool_names if c not in ("dayhoff_170m_uncond", "poet2_homolog")],
            ))
        if target == "protmamba_qlfix":
            configs.append((
                "d3",
                "(d3) Dayhoff SSMs + Uncond/Struct (excl. poet2_homolog)",
                [c for c in clean_pool_names if c not in ("protmamba_qlfix", "poet2_homolog")],
            ))
        return configs

    # Deduplicate by (sorted train_cells) so identical training pools fit once!
    pool_to_targets: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for target in target_eval_cells:
        for _, _, tr_list in get_ablation_configs(target):
            key = tuple(sorted(tr_list))
            if target not in pool_to_targets[key]:
                pool_to_targets[key].append(target)

    sec3_jobs = [
        (f"s3:{idx}", list(tr_key), {t: [t] for t in tgts}, "cell")
        for idx, (tr_key, tgts) in enumerate(pool_to_targets.items())
    ]
    key_to_jobid = {tr_key: f"s3:{idx}" for idx, tr_key in enumerate(pool_to_targets.keys())}

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        sec3_raw = dict(ex.map(_worker_multi_transfer, sec3_jobs))

    ablation_cache: Dict[Tuple[str, str], Dict] = {}
    for target in target_eval_cells:
        p(f"\n  >>> Target Held-Out Cell: {target}  (Arch: {cells[target].spec.arch}, Family: {cells[target].spec.family}, Cond: {cells[target].spec.conditioning}, N={len(cells[target].seqs)})")
        p(f"  {'Training Pool Configuration':<68} {'#Tr':>3} | {'Full AUROC (TPR)':<20} | {'Trim AUROC (TPR)':<20} | {'Resid AUROC (TPR)':<20}")
        p("  " + "-" * 140)
        for code, cfg_name, tr_list in get_ablation_configs(target):
            tr_key = tuple(sorted(tr_list))
            r = sec3_raw[key_to_jobid[tr_key]][target]
            ablation_cache[(target, code)] = r
            p(
                f"  {cfg_name:<68} {len(tr_list):>3} | "
                f"{r['full']['auroc'][0]:.3f} ({r['full']['tpr'][0]*100:4.1f}%)     | "
                f"{r['trim']['auroc'][0]:.3f} ({r['trim']['tpr'][0]*100:4.1f}%)     | "
                f"{r['resid']['auroc'][0]:.3f} ({r['resid']['tpr'][0]*100:4.1f}%)"
            )

    p(f"\n  --- Summary Matrix: Trimmed AUROC / Residualized AUROC (Trimmed TPR@50%) ---")
    p(f"  {'Target Cell':<20} | {'(a) R2-Only':<18} | {'(b) Uncond+Struct':<18} | {'(c) LOMO-Homolog':<18} | {'(c-arch) LOAO-Hom':<18} | {'(d1) No-SSM':<18}")
    p("  " + "-" * 120)
    for target in target_eval_cells:
        def fmt(code: str) -> str:
            r = ablation_cache[(target, code)]
            return f"{r['trim']['auroc'][0]:.3f}/{r['resid']['auroc'][0]:.3f}({r['trim']['tpr'][0]*100:2.0f}%)"
        p(f"  {target:<20} | {fmt('a'):<18} | {fmt('b'):<18} | {fmt('c'):<18} | {fmt('c_arch'):<18} | {fmt('d1'):<18}")
    print(f"  Section 3 done in {time.time() - t3:.1f}s")

    # ==============================================================================================
    # SECTION 4: PROTOCOL RECOMMENDATIONS TABLE (ALL 47 CLEAN CELLS + 1 SUPERSEDED W3 REFERENCE)
    # ==============================================================================================
    t4 = time.time()
    print("Running Section 4: Protocol Recommendations Table across all 47 cells...")
    p(f"\n{'=' * 116}")
    p("4. PROTOCOL RECOMMENDATIONS TABLE (ALL 47 CLEAN CELLS: ROUND 2 + PILOT 20 + WAVE 3 + WAVE 4)")
    p("   - Within-Cell: 5-fold CV vs balanced stratified Natural Pool (Full / Trimmed / Resid)")
    p("   - LOAO: Trained on 27-cell clean pool EXCLUDING all cells of target's base architecture (arch-weighted)")
    p("   - Natural-Stratum Spec: Probe trained on Pre2021_InDist ONLY -> specificity on Post2021_Temporal & DarkMatter")
    p(f"{'=' * 116}")

    # protmamba_base (length-bugged) removed 2026-11-17; see round2/quarantine_length_bug/
    eval_48 = all_47_names
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as ex:
        sec4_diag = {cn: (w, sp) for cn, w, sp in ex.map(_worker_cell_diag, eval_48)}

    def recommend_cell(sp: CellSpec) -> str:
        if sp.wave == "W3_superseded":
            return "DROP (length-bugged; use protmamba_qlfix)"
        if sp.conditioning in ("partial", "primed", "scaffold"):
            return "AUX/STRESS ONLY (donor-hybrid / high near-nat ID)"
        if sp.name in ("poet2_homolog", "dayhoff_3b_homolog", "protmamba_qlfix"):
            return "MUST-INCLUDE (critical homolog/SSM blind-spot coverage)"
        if sp.name == "dayhoff_170m_uncond":
            return "KEEP (unconditional SSM anchor)"
        if sp.wave == "Pilot":
            if sp.name == "pg2_fulldist":
                return "KEEP-DIAL (top-k=0 reduces comp tell vs R2 ProtGPT2)"
            if sp.name in ("evo_temp08", "mpnn_v002"):
                return "OPT-DIAL (clean temp/noise ablation)"
            return "DROP-REDUNDANT (covered by R2/W3/W4 canonical cell)"
        if sp.wave == "R2":
            return "KEEP (R2 baseline anchor; subsample to 200)"
        if sp.wave == "W3":
            if sp.name in ("evo_38m_base", "evo_640m_qlfix"):
                return "KEEP (EvoDiff Q(L)-clean scale pair)"
            return "KEEP (clean W3 scale/protocol anchor)"
        if sp.wave == "W4":
            return "KEEP (clean W4 de-novo-filtered anchor)"
        return "KEEP"

    hdr4 = (
        f"  {'Cell':<24} {'Wave':<5} {'Arch':<12} {'Cond':<9} {'N':>4} | "
        f"{'Within Full/Trim/Res':<20} | {'LOAO Trim (TPR)':<16} | {'LOAO Res (TPR)':<15} | "
        f"{'InDist':>6} {'TempSp':>6} {'DarkSp':>6} | {'Recommendation'}"
    )
    p("\n" + hdr4)
    p("  " + "-" * 165)

    for cname in eval_48:
        cd = cells[cname]
        sp = cd.spec
        w_res, sp_res = sec4_diag[cname]
        l_res = loao_cell_results[cname]

        wf = w_res["full"]["auroc"][0]
        wt = w_res["trim"]["auroc"][0]
        wr = w_res["resid"]["auroc"][0]
        lt = l_res["trim"]["auroc"][0]
        lt_tpr = l_res["trim"]["tpr"][0] * 100
        lr = l_res["resid"]["auroc"][0]
        lr_tpr = l_res["resid"]["tpr"][0] * 100
        ind_a = sp_res["indist_auroc"][0]
        tmp_sp = sp_res["temp_spec"][0] * 100
        drk_sp = sp_res["dark_spec"][0] * 100
        rec = recommend_cell(sp)

        p(
            f"  {cname:<24} {sp.wave:<5} {sp.arch:<12} {sp.conditioning:<9} {len(cd.seqs):>4} | "
            f"{wf:.3f} / {wt:.3f} / {wr:.3f} | "
            f"{lt:.3f} ({lt_tpr:4.1f}%)   | {lr:.3f} ({lr_tpr:4.1f}%)  | "
            f"{ind_a:>6.3f} {tmp_sp:>5.1f}% {drk_sp:>5.1f}% | {rec}"
        )

    print(f"  Section 4 done in {time.time() - t4:.1f}s")
    elapsed = time.time() - t0
    p(f"\nCompleted in {elapsed:.1f}s (CPU-only, zero GPU forward passes).")

    report = "\n".join(lines) + "\n"
    out_path = REPO_ROOT / "round2" / "grand_pooled_benchmark_report.txt"
    out_path.write_text(report, encoding="utf-8")
    print(f"Report written to {out_path} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
