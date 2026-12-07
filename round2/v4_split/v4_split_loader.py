#!/usr/bin/env python3
"""Single-source-of-truth loader for the unified `v4` jointly <25%-ID-clustered 5-fold split.

Every detector base (ESM-2, Tranception, ESM C, ProGen3, ...), every iso-compute architecture
(frozen LP, MLP, PerToken head, Attention-LoRA, QKV+FFN LoRA, full FT), and every classical
baseline imports `load_v4_dataset` and `build_v4_split` from this module so all experiments
train and evaluate on byte-for-byte identical rows, weights, OOB shards, and test shards.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROUND2_DIR = THIS_DIR.parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import train_lora_detector_v2_7 as v27  # noqa: E402
import train_pertoken_detector as base  # noqa: E402

NAT_STRATA_ORDER: Tuple[str, ...] = (
    "Pre2021_InDist",
    "Post2021_Temporal",
    "DarkMatter_Metagenomic",
    "Excised_Domains",
)
STRATUM_TO_ID: Dict[str, int] = {st: i for i, st in enumerate(NAT_STRATA_ORDER)}
SEED = 42


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_v4_split_provenance(
    split_dir: Path | str = THIS_DIR,
    version: Optional[str] = None,
) -> Dict[str, str]:
    """Compute canonical SHA-256 provenance hashes over `v4_sequences.tsv`, `v4_matched_pairs.tsv`,
    and `v4_viral_exclusions.tsv`, plus a single combined `split_sha256` stamp."""
    sdir = Path(split_dir)
    if version is None:
        meta_p = sdir / "v4_split_metadata.json"
        version = str(json.loads(meta_p.read_text(encoding="utf-8")).get("version", "v4")) if meta_p.is_file() else "v4"
    seq_sha = _file_sha256(sdir / "v4_sequences.tsv")
    pairs_p = sdir / "v4_matched_pairs.tsv"
    pairs_sha = _file_sha256(pairs_p) if pairs_p.is_file() else "none"
    viral_p = sdir / "v4_viral_exclusions.tsv"
    viral_sha = _file_sha256(viral_p) if viral_p.is_file() else "none"
    comb = hashlib.sha256(
        f"version={version}\nsequences={seq_sha}\npairs={pairs_sha}\nviral={viral_sha}\n".encode("utf-8")
    ).hexdigest()
    return {
        "version": str(version),
        "sequences_tsv_sha256": seq_sha,
        "matched_pairs_tsv_sha256": pairs_sha,
        "viral_exclusions_tsv_sha256": viral_sha,
        "split_sha256": comb,
    }


def verify_v4_split_provenance(
    split_dir: Path | str = THIS_DIR,
    metadata: Optional[Dict[str, Any]] = None,
    require_recorded: bool = False,
) -> Dict[str, str]:
    """Recompute TSV SHA-256s on disk and verify they match `metadata['provenance']` if recorded."""
    sdir = Path(split_dir)
    if metadata is None:
        metadata = json.loads((sdir / "v4_split_metadata.json").read_text(encoding="utf-8"))
    ver = str(metadata.get("version", "v4"))
    live = compute_v4_split_provenance(sdir, version=ver)
    rec = metadata.get("provenance")
    if rec is None:
        if require_recorded:
            raise RuntimeError(
                f"Split metadata at {sdir / 'v4_split_metadata.json'} is missing required `provenance` hash block!"
            )
        return live
    for k in ("sequences_tsv_sha256", "matched_pairs_tsv_sha256", "viral_exclusions_tsv_sha256", "split_sha256"):
        exp = str(rec.get(k, ""))
        got = str(live[k])
        if exp != got:
            raise RuntimeError(
                f"Split provenance hash mismatch in {sdir} for `{k}`: metadata expected {exp}, on-disk file has {got}!"
            )
    return live


@dataclass
class V4Dataset:
    split_dir: Path
    metadata: Dict[str, Any]
    all_seqs: List[str]
    seq_shas: List[str]
    labels: np.ndarray            # (N,) int8: 1=syn, 0=nat
    roles: List[str]              # (N,) "syn" | "bg_nat" | "mf_train_only"
    cells: List[str]              # (N,) cell name or ""
    archs: List[str]              # (N,) arch name or ""
    conditionings: List[str]      # (N,) conditioning or ""
    family_groups: List[str]      # (N,) esm_lineage | progen_lineage | neutral_other | ""
    waves: List[str]              # (N,) wave / natural pool name
    nat_strata: List[str]         # (N,) natural stratum or ""
    nat_strata_ids: np.ndarray    # (N,) int64: 0..3 or -1
    template_kinds: List[str]     # (N,)
    template_ids: List[str]       # (N,)
    component_ids: np.ndarray     # (N,) int64
    shards: np.ndarray            # (N,) int64: 0..9
    folds: np.ndarray             # (N,) int64: 0..4
    subfolds: np.ndarray          # (N,) int64: 0..1
    cell_names: List[str]
    cell_to_arch: Dict[str, str]
    cell_to_cond: Dict[str, str]
    cell_to_family: Dict[str, str]
    family_slices: Dict[str, List[str]]
    # Matched-family pairs: syn_v4_idx -> nat_v4_idx (guaranteed same component & shard!)
    syn_to_nat_idx: Dict[int, int]
    # Optional two-view crop inputs (populated when `prepare_views=True`)
    view_specs: Optional[List[Tuple[str, str, int]]] = None
    crop_view_of: Optional[np.ndarray] = None
    # Split version & cryptographic provenance stamp
    split_version: str = "v4"
    split_sha256: str = ""


@dataclass
class V4Split:
    test_fold: int
    protocol: str
    train_shards: Tuple[int, ...]
    oob_shards: Tuple[int, ...]
    test_shards: Tuple[int, ...]
    # Training canonical rows (aligned with `V3PangramSplit` field names for drop-in shootout use!)
    pos_canon_global: np.ndarray
    pos_cnames: List[str]
    neg_canon_global: np.ndarray
    neg_strata: np.ndarray
    canon_global: np.ndarray
    y_canon: np.ndarray
    w_canon: np.ndarray
    st_canon: np.ndarray
    pair_edges_canon: Optional[np.ndarray]
    pair_neg_weights_canon: Optional[np.ndarray]
    # Leak-free OOB validation shard(s)
    oob_val_nat_global: np.ndarray
    oob_val_nat_strata: np.ndarray
    oob_val_syn_global: np.ndarray
    oob_val_syn_cell_ids: np.ndarray
    oob_val_syn_is_hard: np.ndarray
    oob_val_cell_names: List[str]
    # Leak-free Test fold (2 shards = 20%)
    test_nat_global: np.ndarray
    test_nat_strata: np.ndarray
    test_syn_by_cell: Dict[str, np.ndarray]
    test_cells: List[str]
    # Metadata & audit counts
    n_matched_pairs: int
    n_matched_nat: int
    n_bg_nat_train: int
    n_mf_only_nat_train: int
    held_out_archs: Tuple[str, ...]
    held_out_cells: Tuple[str, ...]
    oob_id_filter_stats: Dict[str, Any] = field(default_factory=dict)
    split_version: str = "v4"
    split_sha256: str = ""


def load_v4_dataset(
    split_dir: Path | str = THIS_DIR,
    prepare_views: bool = False,
    crop_jitter_prob: float = 0.35,
    seed: int = SEED,
    verify_provenance: bool = True,
) -> V4Dataset:
    sdir = Path(split_dir)
    meta = json.loads((sdir / "v4_split_metadata.json").read_text(encoding="utf-8"))
    prov = (
        verify_v4_split_provenance(sdir, metadata=meta, require_recorded=False)
        if verify_provenance
        else compute_v4_split_provenance(sdir, version=str(meta.get("version", "v4")))
    )

    all_seqs: List[str] = []
    seq_shas: List[str] = []
    labels: List[int] = []
    roles: List[str] = []
    cells: List[str] = []
    archs: List[str] = []
    conditionings: List[str] = []
    family_groups: List[str] = []
    waves: List[str] = []
    nat_strata: List[str] = []
    nat_strata_ids: List[int] = []
    template_kinds: List[str] = []
    template_ids: List[str] = []
    component_ids: List[int] = []
    shards: List[int] = []
    folds: List[int] = []
    subfolds: List[int] = []

    cell_to_arch: Dict[str, str] = {}
    cell_to_cond: Dict[str, str] = {}
    cell_to_family: Dict[str, str] = {}

    with (sdir / "v4_sequences.tsv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            idx = int(row["v4_idx"])
            assert idx == len(all_seqs), f"Non-contiguous v4_idx: expected {len(all_seqs)}, got {idx}"
            all_seqs.append(row["seq"])
            seq_shas.append(row["seq_sha256"])
            labels.append(int(row["label"]))
            roles.append(row["role"])
            c = row["cell"]
            a = row["arch"]
            cd = row["conditioning"]
            fg = row["family_group"]
            cells.append(c)
            archs.append(a)
            conditionings.append(cd)
            family_groups.append(fg)
            waves.append(row["wave"])
            st = row["nat_stratum"]
            nat_strata.append(st)
            nat_strata_ids.append(STRATUM_TO_ID.get(st, -1))
            template_kinds.append(row["template_kind"])
            template_ids.append(row["template_id"])
            component_ids.append(int(row["component_id"]))
            shards.append(int(row["shard"]))
            folds.append(int(row["fold"]))
            subfolds.append(int(row["subfold"]))
            if c and c not in cell_to_arch:
                cell_to_arch[c] = a
                cell_to_cond[c] = cd
                cell_to_family[c] = fg

    syn_to_nat_idx: Dict[int, int] = {}
    pairs_p = sdir / "v4_matched_pairs.tsv"
    if pairs_p.is_file():
        with pairs_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                si = int(row["syn_v4_idx"])
                ni = int(row["nat_v4_idx"])
                if si in syn_to_nat_idx and syn_to_nat_idx[si] != ni:
                    raise ValueError(f"Duplicate conflicting syn_v4_idx={si} in {pairs_p}")
                syn_to_nat_idx[si] = ni

    view_specs = None
    crop_view_of = None
    if prepare_views:
        view_specs, crop_view_of = base.plan_two_view_inputs(
            all_seqs,
            trim_mode="pre_esm",
            crop_jitter_prob=float(crop_jitter_prob),
            seed=seed,
            syn_to_nat_idx=syn_to_nat_idx,
        )

    return V4Dataset(
        split_dir=sdir,
        metadata=meta,
        all_seqs=all_seqs,
        seq_shas=seq_shas,
        labels=np.array(labels, dtype=np.int8),
        roles=roles,
        cells=cells,
        archs=archs,
        conditionings=conditionings,
        family_groups=family_groups,
        waves=waves,
        nat_strata=nat_strata,
        nat_strata_ids=np.array(nat_strata_ids, dtype=np.int64),
        template_kinds=template_kinds,
        template_ids=template_ids,
        component_ids=np.array(component_ids, dtype=np.int64),
        shards=np.array(shards, dtype=np.int64),
        folds=np.array(folds, dtype=np.int64),
        subfolds=np.array(subfolds, dtype=np.int64),
        cell_names=list(meta["cell_names"]),
        cell_to_arch=cell_to_arch,
        cell_to_cond=cell_to_cond,
        cell_to_family=cell_to_family,
        family_slices=dict(meta["family_slices"]),
        syn_to_nat_idx=syn_to_nat_idx,
        view_specs=view_specs,
        crop_view_of=crop_view_of,
        split_version=str(prov["version"]),
        split_sha256=str(prov["split_sha256"]),
    )


def _resolve_protocol(
    ds: V4Dataset, protocol: str
) -> Tuple[Set[str], Set[str], Optional[Set[str]], Optional[Set[str]]]:
    """Return `(held_out_archs, held_out_cells, eval_cond_filter, eval_cells_filter)` for `protocol`."""
    if protocol == "full":
        return set(), set(), None, None
    if protocol.startswith("loao:"):
        arch = protocol.split(":", 1)[1].strip()
        ho_archs = {arch}
        ho_cells = {c for c in ds.cell_names if ds.cell_to_arch.get(c) == arch}
        if not ho_cells:
            raise ValueError(f"Unknown LOAO architecture: {arch!r}")
        return ho_archs, ho_cells, None, None

    protos = ds.metadata.get("generalization_protocols", {})
    if protocol not in protos:
        raise ValueError(f"Unknown v4 protocol {protocol!r}. Available: full, loao:<arch>, {sorted(protos.keys())}")
    spec = protos[protocol]
    ho_archs = set(spec.get("held_out_archs", []) or [])
    ho_cells = set(spec.get("held_out_cells", []) or [])
    for c in ds.cell_names:
        if ds.cell_to_arch.get(c) in ho_archs:
            ho_cells.add(c)
    cond_f_raw = spec.get("eval_conditioning_filter", None)
    cond_f = set(cond_f_raw) if cond_f_raw else None
    cells_f_raw = spec.get("eval_cells_filter", None)
    cells_f = set(cells_f_raw) if cells_f_raw else None
    return ho_archs, ho_cells, cond_f, cells_f


def _pick_best_oob_subfold(ds: V4Dataset, oob_fold: int, n_sub: int) -> int:
    """Pick the subfold of `oob_fold` with the highest effective family diversity (`min(bg_nat_neff, all_neff)`),
    preventing a single mega-component from dominating 1-shard OOB validation/calibration.
    Deterministic function of `(shards, roles, component_ids)` — independent of protocol & labels."""
    if n_sub <= 1:
        return 0
    best_s = 0
    best_score = (-1.0, -1.0)
    for s in range(n_sub):
        sh = oob_fold * n_sub + s
        idxs = np.flatnonzero(ds.shards == sh)
        if len(idxs) == 0:
            continue
        _, all_cnts = np.unique(ds.component_ids[idxs], return_counts=True)
        all_neff = float((all_cnts.sum() ** 2) / max(1.0, float(np.sum(all_cnts.astype(np.float64) ** 2))))
        bg_idxs = [int(i) for i in idxs.tolist() if ds.roles[int(i)] == "bg_nat"]
        if bg_idxs:
            _, bg_cnts = np.unique(ds.component_ids[bg_idxs], return_counts=True)
            bg_neff = float((bg_cnts.sum() ** 2) / max(1.0, float(np.sum(bg_cnts.astype(np.float64) ** 2))))
        else:
            bg_neff = 0.0
        score = (min(bg_neff, all_neff), bg_neff)
        if score > best_score:
            best_score = score
            best_s = s
    return best_s


def _waterfill_bg_weights(existing_mf: np.ndarray, alloc_total: float) -> np.ndarray:
    """Distribute `alloc_total` across `bg_nat` rows by raising them to a common weight floor `tau`,
    `w_bg[i] = max(0, tau - existing_mf[i])`, eliminating double-dipping on paired `bg_nat` rows."""
    n = len(existing_mf)
    if n == 0 or alloc_total <= 0.0:
        return np.zeros(n, dtype=np.float32)
    ex = np.asarray(existing_mf, dtype=np.float64)
    lo = 0.0
    hi = float(alloc_total / max(1, n) + float(np.max(ex)) + 1.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.maximum(0.0, mid - ex))) < alloc_total:
            lo = mid
        else:
            hi = mid
    return np.maximum(0.0, hi - ex).astype(np.float32)


def build_v4_split(
    ds: V4Dataset,
    test_fold: int = 0,
    protocol: str = "full",
    oob_shards_count: int = 1,
    bg_stratum_shares: Optional[Dict[int, float]] = None,
    min_bg_weight_frac: float = 0.25,
    min_stratum_bg_share: float = 0.08,
) -> V4Split:
    """Build a strictly zero-leakage train / OOB-val / test split from `V4Dataset`.

    - `test_fold ∈ {0..4}` uses the 2 shards `{2*test_fold, 2*test_fold+1}` (20% of corpus).
    - `oob_shards_count ∈ {1, 2}` takes 1 shard (the higher-`N_eff` subfold of `(test_fold + 1) % 5`)
      or 2 shards (20%, ~6.7k nat) from `(test_fold + 1) % 5`.
    - Training uses the remaining 7 shards (70%) or 6 shards (60%).
    - Every shard is a disjoint union of `<25%-ID` + exact-template + matched-pair connected components,
      so train/OOB/test have 0.00% cross-shard homology, template, or matched-pair leakage!
    - In LOAO/LOFO/LOCO protocols, `bg_nat` (`Nat12k + AuxV26`) suffers ZERO amputation!
    - Training negatives preserve exact `25/25/25/25` per-stratum totals while water-filling `w_bg`
      over `bg_nat` (eliminating paired `bg_nat` double-dipping) and enforcing a global `min_stratum_bg_share`
      safety floor (`0.08` default) so no stratum's unpaired background is starved in holdout protocols.
    """
    n_folds = int(ds.metadata["n_folds"])
    n_sub = int(ds.metadata["n_subfolds"])
    n_shards = n_folds * n_sub
    if not (0 <= test_fold < n_folds):
        raise ValueError(f"test_fold must be in [0, {n_folds - 1}], got {test_fold}")
    if oob_shards_count not in (1, 2):
        raise ValueError(f"oob_shards_count must be 1 or 2, got {oob_shards_count}")

    test_shard_set = {test_fold * n_sub + s for s in range(n_sub)}
    oob_fold = (test_fold + 1) % n_folds
    if oob_shards_count == 1:
        best_oob_sub = _pick_best_oob_subfold(ds, oob_fold, n_sub)
        oob_shard_set = {oob_fold * n_sub + best_oob_sub}
    else:
        oob_shard_set = {oob_fold * n_sub + s for s in range(oob_shards_count)}
    train_shard_set = set(range(n_shards)) - test_shard_set - oob_shard_set
    assert test_shard_set.isdisjoint(oob_shard_set)
    assert train_shard_set.isdisjoint(test_shard_set)
    assert train_shard_set.isdisjoint(oob_shard_set)

    ho_archs, ho_cells, eval_cond_filter, eval_cells_filter = _resolve_protocol(ds, protocol)

    # Partition indices strictly by shard + role + protocol
    pos_train_list: List[int] = []
    pos_train_cells: List[str] = []
    bg_nat_train_list: List[int] = []
    oob_nat_list: List[int] = []
    oob_syn_list: List[int] = []
    oob_syn_cells: List[str] = []
    test_nat_list: List[int] = []
    test_syn_by_cell_lists: Dict[str, List[int]] = defaultdict(list)

    for idx in range(len(ds.all_seqs)):
        sh = int(ds.shards[idx])
        if not (0 <= sh < n_shards):
            raise ValueError(f"Row {idx} shard={sh} out of range [0, {n_shards - 1}]")
        if int(ds.folds[idx]) != sh // n_sub or int(ds.subfolds[idx]) != sh % n_sub:
            raise ValueError(
                f"Row {idx} shard/fold/subfold mismatch: shard={sh}, fold={ds.folds[idx]}, subfold={ds.subfolds[idx]}"
            )
        role = ds.roles[idx]
        if role == "syn":
            c = ds.cells[idx]
            cd = ds.conditionings[idx]
            if sh in train_shard_set:
                if c not in ho_cells:
                    pos_train_list.append(idx)
                    pos_train_cells.append(c)
            elif sh in oob_shard_set:
                # Zero-shot integrity: OOB validation NEVER sees held-out archs/cells!
                if c not in ho_cells:
                    oob_syn_list.append(idx)
                    oob_syn_cells.append(c)
            elif sh in test_shard_set:
                if protocol == "full":
                    test_syn_by_cell_lists[c].append(idx)
                elif (
                    c in ho_cells
                    and (eval_cond_filter is None or cd in eval_cond_filter)
                    and (eval_cells_filter is None or c in eval_cells_filter)
                ):
                    test_syn_by_cell_lists[c].append(idx)
        elif role == "bg_nat":
            if int(ds.nat_strata_ids[idx]) < 0:
                raise ValueError(f"bg_nat row {idx} has invalid nat_stratum={ds.nat_strata[idx]!r}")
            if sh in train_shard_set:
                bg_nat_train_list.append(idx)
            elif sh in oob_shard_set:
                oob_nat_list.append(idx)
            elif sh in test_shard_set:
                test_nat_list.append(idx)
        elif role == "mf_train_only":
            if int(ds.nat_strata_ids[idx]) < 0:
                raise ValueError(f"mf_train_only row {idx} has invalid nat_stratum={ds.nat_strata[idx]!r}")
        else:
            raise ValueError(f"Row {idx} has unknown role={role!r}")

    pos_canon = np.array(pos_train_list, dtype=np.int64)
    w_pos = v27.compute_v27_pos_cell_weights(pos_train_cells, grad_budgets=v27.DEFAULT_V3_SYN_CELL_GRAD_BUDGETS)
    st_pos = np.full(len(pos_canon), -1, dtype=np.int64)

    neg_bg_canon = np.array(bg_nat_train_list, dtype=np.int64)
    st_neg_bg = ds.nat_strata_ids[neg_bg_canon].copy()
    neg_bg_g_to_idx: Dict[int, int] = {int(g): i for i, g in enumerate(neg_bg_canon.tolist())}

    # 1:1 matched-family pairs for surviving training positives (guaranteed in train_shard_set!)
    matched_nat_w_by_g: Dict[int, float] = defaultdict(float)
    paired_pos_to_nat_g: List[Tuple[int, int]] = []
    for i_p, g_syn in enumerate(pos_canon.tolist()):
        g_nat = ds.syn_to_nat_idx.get(g_syn)
        if g_nat is None:
            continue
        # Sanity invariant: matched pair MUST be in train_shard_set
        assert int(ds.shards[g_nat]) in train_shard_set, f"Matched pair {g_syn}->{g_nat} crossed shard boundary!"
        matched_nat_w_by_g[g_nat] += float(w_pos[i_p])
        paired_pos_to_nat_g.append((i_p, g_nat))

    matched_nat_sorted = sorted(matched_nat_w_by_g.keys())
    pair_edges_canon: Optional[np.ndarray] = None
    pair_neg_weights_canon: Optional[np.ndarray] = None
    n_mf_only_added = 0

    target_shares = bg_stratum_shares if bg_stratum_shares is not None else {i: 0.25 for i in range(len(NAT_STRATA_ORDER))}
    w_pos_tot = float(np.sum(w_pos))

    mf_scale = 1.0
    if matched_nat_sorted:
        bg_n = len(neg_bg_canon)
        extra_mf_g: List[int] = []
        extra_mf_st: List[int] = []
        nat_g_to_neg_idx: Dict[int, int] = {}
        for g in matched_nat_sorted:
            if g in neg_bg_g_to_idx:
                nat_g_to_neg_idx[g] = neg_bg_g_to_idx[g]
            else:
                nat_g_to_neg_idx[g] = bg_n + len(extra_mf_g)
                extra_mf_g.append(g)
                extra_mf_st.append(int(ds.nat_strata_ids[g]))
        n_mf_only_added = len(extra_mf_g)

        bg_strata_uniq = [int(sid) for sid in np.unique(st_neg_bg) if int(sid) >= 0]

        # Global safety floor (`min_stratum_bg_share`): if any stratum's matched-family mass would
        # leave less than `min_stratum_bg_share` (default 8%) for `bg_nat`, apply ONE uniform global
        # scale `mf_scale <= 1.0` to all matched pairs (never per-stratum, avoiding stratum-conditional
        # paired pos:neg logit bias) while preserving exact 25/25/25/25 total negative stratum mass.
        w_mf_by_st_raw: Dict[int, float] = defaultdict(float)
        for g, wm in matched_nat_w_by_g.items():
            sid_g = int(ds.nat_strata_ids[g])
            if sid_g >= 0:
                w_mf_by_st_raw[sid_g] += float(wm)
        if len(bg_strata_uniq) >= 2 and float(min_stratum_bg_share) > 0.0 and w_pos_tot > 0.0:
            des_by_st = {sid: float(target_shares.get(sid, 0.25)) for sid in bg_strata_uniq}
            sum_des = max(1e-6, sum(des_by_st.values()))
            max_ratio = 0.0
            for sid in bg_strata_uniq:
                sh_s = des_by_st[sid] / sum_des
                bg_floor_abs = min(float(min_stratum_bg_share), 0.5 * sh_s)
                max_mf_sh = max(1e-6, sh_s - bg_floor_abs)
                ratio_s = w_mf_by_st_raw.get(sid, 0.0) / (w_pos_tot * max_mf_sh)
                if ratio_s > max_ratio:
                    max_ratio = ratio_s
            if max_ratio > 1.0:
                mf_scale = 1.0 / max_ratio
                matched_nat_w_by_g = {g: float(wm * mf_scale) for g, wm in matched_nat_w_by_g.items()}

        w_mf_sum = float(sum(matched_nat_w_by_g.values()))
        target_bg_w = max(float(min_bg_weight_frac) * w_pos_tot, w_pos_tot - w_mf_sum)
        tot_neg_target = target_bg_w + w_mf_sum

        # Account for matched-family negative mass per stratum BEFORE allocating `w_bg`, so total
        # training negative mass (`w_bg + w_mf`) stays balanced (`25/25/25/25`) across all protocols,
        # and water-fill `w_bg` on `bg_nat` so paired `bg_nat` rows are not double-dipped!
        w_mf_by_st: Dict[int, float] = defaultdict(float)
        for g, wm in matched_nat_w_by_g.items():
            sid_g = int(ds.nat_strata_ids[g])
            if sid_g >= 0:
                w_mf_by_st[sid_g] += float(wm)

        w_mf_on_bg = np.array([matched_nat_w_by_g.get(int(g), 0.0) for g in neg_bg_canon.tolist()], dtype=np.float64)
        if len(bg_strata_uniq) >= 2:
            des_by_st = {sid: float(target_shares.get(sid, 0.25)) for sid in bg_strata_uniq}
            sum_des = max(1e-6, sum(des_by_st.values()))
            raw_rem: Dict[int, float] = {}
            for sid in bg_strata_uniq:
                sh_s = des_by_st[sid] / sum_des
                bg_floor_s = 0.05 * target_bg_w * sh_s
                raw_rem[sid] = max(bg_floor_s, tot_neg_target * sh_s - w_mf_by_st.get(sid, 0.0))
            sum_rem = max(1e-6, sum(raw_rem.values()))
            w_bg = np.zeros(len(neg_bg_canon), dtype=np.float32)
            for sid in bg_strata_uniq:
                m_s = st_neg_bg == sid
                alloc_s = target_bg_w * (raw_rem[sid] / sum_rem)
                w_bg[m_s] = _waterfill_bg_weights(w_mf_on_bg[m_s], float(alloc_s))
        else:
            w_bg = _waterfill_bg_weights(w_mf_on_bg, float(target_bg_w))

        if extra_mf_g:
            neg_canon = np.concatenate([neg_bg_canon, np.array(extra_mf_g, dtype=np.int64)])
            st_neg = np.concatenate([st_neg_bg, np.array(extra_mf_st, dtype=np.int64)])
            w_bg_on_neg = np.concatenate([w_bg, np.zeros(len(extra_mf_g), dtype=np.float32)])
        else:
            neg_canon = neg_bg_canon.copy()
            st_neg = st_neg_bg.copy()
            w_bg_on_neg = w_bg.copy()

        w_mf_on_neg = np.zeros(len(neg_canon), dtype=np.float32)
        for g in matched_nat_sorted:
            w_mf_on_neg[nat_g_to_neg_idx[g]] = float(matched_nat_w_by_g[g])
        w_neg = (w_bg_on_neg + w_mf_on_neg).astype(np.float32)

        # Canonical co-batching pair edges `(row_pos, row_neg)` conserving `w_mf_on_neg`
        n_pos_c = len(pos_canon)
        sum_wp_by_neg: Dict[int, float] = defaultdict(float)
        local_edges = [(i_p, nat_g_to_neg_idx[g_nat]) for i_p, g_nat in paired_pos_to_nat_g]
        for i_p, j_n in local_edges:
            sum_wp_by_neg[j_n] += float(w_pos[i_p])
        edge_rows = []
        edge_neg_w = []
        for i_p, j_n in local_edges:
            share = float(w_pos[i_p]) / max(1e-12, sum_wp_by_neg[j_n])
            edge_rows.append((int(i_p), n_pos_c + int(j_n)))
            edge_neg_w.append(share * float(w_mf_on_neg[j_n]))
        if edge_rows:
            pair_edges_canon = np.array(edge_rows, dtype=np.int64)
            pair_neg_weights_canon = np.array(edge_neg_w, dtype=np.float32)
    else:
        neg_canon = neg_bg_canon
        st_neg = st_neg_bg
        bg_strata_uniq = [int(sid) for sid in np.unique(st_neg_bg) if int(sid) >= 0]
        w_neg = np.ones(len(neg_canon), dtype=np.float32)
        if len(bg_strata_uniq) >= 2:
            des_by_st = {sid: float(target_shares.get(sid, 0.25)) for sid in bg_strata_uniq}
            sum_des = max(1e-6, sum(des_by_st.values()))
            for sid in bg_strata_uniq:
                m_s = st_neg == sid
                w_neg[m_s] = float((w_pos_tot * des_by_st[sid] / sum_des) / max(1, int(np.sum(m_s))))
        else:
            w_neg[:] = float(w_pos_tot / max(1, len(neg_canon)))

    canon_global = np.concatenate([pos_canon, neg_canon])
    y_canon = np.r_[np.ones(len(pos_canon), dtype=np.float32), np.zeros(len(neg_canon), dtype=np.float32)]
    w_canon = np.concatenate([w_pos, w_neg]).astype(np.float32)
    st_canon = np.concatenate([st_pos, st_neg]).astype(np.int64)

    # Assemble OOB validation arrays
    oob_val_nat_global = np.array(oob_nat_list, dtype=np.int64)
    oob_val_nat_strata = ds.nat_strata_ids[oob_val_nat_global].copy()
    oob_val_syn_global = np.array(oob_syn_list, dtype=np.int64)
    oob_cell_names = [c for c in ds.cell_names if c not in ho_cells]
    oob_cid_map = {c: i for i, c in enumerate(oob_cell_names)}
    oob_val_syn_cell_ids = np.array([oob_cid_map[c] for c in oob_syn_cells], dtype=np.int32)
    # Uniform OOB cell selection across all active cells (no heuristic `is_hard` bonus, which previously
    # upweighted easy surface-shortcut structure cells 2.52x over the hardest uncond generators).
    oob_val_syn_is_hard = np.zeros(len(oob_syn_cells), dtype=bool)

    # Assemble test arrays
    test_nat_global = np.array(test_nat_list, dtype=np.int64)
    test_nat_strata = ds.nat_strata_ids[test_nat_global].copy()
    test_cells = [c for c in ds.cell_names if len(test_syn_by_cell_lists.get(c, [])) > 0]
    test_syn_by_cell = {c: np.array(test_syn_by_cell_lists[c], dtype=np.int64) for c in test_cells}

    # Fast runtime zero-leakage invariant checks!
    tr_comps = set(ds.component_ids[canon_global].tolist())
    oob_all = np.concatenate([oob_val_nat_global, oob_val_syn_global])
    te_syn_all = np.concatenate(list(test_syn_by_cell.values())) if test_syn_by_cell else np.empty(0, dtype=np.int64)
    te_all = np.concatenate([test_nat_global, te_syn_all])
    oob_comps = set(ds.component_ids[oob_all].tolist())
    te_comps = set(ds.component_ids[te_all].tolist())
    assert tr_comps.isdisjoint(oob_comps), "Train/OOB component overlap!"
    assert tr_comps.isdisjoint(te_comps), "Train/Test component overlap!"
    assert oob_comps.isdisjoint(te_comps), "OOB/Test component overlap!"
    if ho_archs:
        tr_archs = {ds.archs[i] for i in pos_canon.tolist()}
        assert tr_archs.isdisjoint(ho_archs), f"Held-out arch leaked into train: {tr_archs & ho_archs}"

    return V4Split(
        test_fold=test_fold,
        protocol=protocol,
        train_shards=tuple(sorted(train_shard_set)),
        oob_shards=tuple(sorted(oob_shard_set)),
        test_shards=tuple(sorted(test_shard_set)),
        pos_canon_global=pos_canon,
        pos_cnames=pos_train_cells,
        neg_canon_global=neg_canon,
        neg_strata=st_neg,
        canon_global=canon_global,
        y_canon=y_canon,
        w_canon=w_canon,
        st_canon=st_canon,
        pair_edges_canon=pair_edges_canon,
        pair_neg_weights_canon=pair_neg_weights_canon,
        oob_val_nat_global=oob_val_nat_global,
        oob_val_nat_strata=oob_val_nat_strata,
        oob_val_syn_global=oob_val_syn_global,
        oob_val_syn_cell_ids=oob_val_syn_cell_ids,
        oob_val_syn_is_hard=oob_val_syn_is_hard,
        oob_val_cell_names=oob_cell_names,
        test_nat_global=test_nat_global,
        test_nat_strata=test_nat_strata,
        test_syn_by_cell=test_syn_by_cell,
        test_cells=test_cells,
        n_matched_pairs=len(paired_pos_to_nat_g),
        n_matched_nat=len(matched_nat_sorted),
        n_bg_nat_train=len(neg_bg_canon),
        n_mf_only_nat_train=n_mf_only_added,
        held_out_archs=tuple(sorted(ho_archs)),
        held_out_cells=tuple(sorted(ho_cells)),
        oob_id_filter_stats={
            "mode": "v4_disjoint_component_shards",
            "oob_shards": list(sorted(oob_shard_set)),
            "n_oob_nat": int(len(oob_val_nat_global)),
            "n_oob_syn": int(len(oob_val_syn_global)),
            "n_oob_cells": int(len(oob_cell_names)),
            "cross_shard_component_overlap": 0,
            "mf_scale": round(float(mf_scale), 4),
        },
        split_version=ds.split_version,
        split_sha256=ds.split_sha256,
    )
