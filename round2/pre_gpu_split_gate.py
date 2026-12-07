#!/usr/bin/env python3
"""Hard Pre-GPU Split Hygiene & Provenance Gate (`round2/pre_gpu_split_gate.py`).

Runs automatically before any `v4` shootout GPU worker or Vast.ai instance rental (and as a
standalone CLI) to guarantee:
  1. Cryptographic provenance (`v4_split_metadata.json['provenance']` matches live SHA-256 of
     `v4_sequences.tsv`, `v4_matched_pairs.tsv`, and `v4_viral_exclusions.tsv`, plus metadata
     structural consistency).
  2. Pinned-base immutability (`_pinned_*_snapshot` prefix rows retain exact `seq`, `seq_sha256`,
     `role`, `cell`, `shard`, `fold`, `subfold` across `v4.3` and future `v4.4+` upgrades).
  3. Row schema, exact `seq_sha256(seq)` integrity, zero exact or construct-normalized `[10:-5]`
     duplicates, contiguous `bg_nat` prefix, viral-vs-active disjointness, zero asymmetric
     `manifest_flag` exclusions, and `L_norm >= 45` (plus zero untrimmed `view_specs` fallbacks)
     on all post-`v4.2` additions even when snapshot files are absent on remote GPU hosts.
  4. Zero cross-shard `component_id`, matched-pair (`v4_matched_pairs.tsv` + all upstream
     `*matched_pairs*.tsv`), or exact `(pdb, ctx, ec, acc)` cross-kind / `syn<->nat` template leaks
     across all folds (`train` / `OOB` / `test`), with zero stranded `mf_train_only` rows.
  5. Zero `bg_nat` amputation, zero held-out arch/cell leakage, exact `1:1` Pos:Neg weight parity,
     and `~25/25/25/25%` negative stratum weights across `oob_shards_count in {1, 2}` and all
     metadata protocols + dynamic `loao:<arch>` protocols.
  6. Balanced `bg_nat` & total Fold Kish `N_eff`, `(nat_stratum, wave)` parity, and ZymCTRL Q(L)
     KS <= 0.115.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
V4_DIR = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_v4_unified_split import build_natural_accession_index, norm_trim_sha256, seq_sha256  # noqa: E402
from construct_normalizer import normalize_construct_seq  # noqa: E402
from v4_split_loader import (  # noqa: E402
    NAT_STRATA_ORDER,
    V4Dataset,
    build_v4_split,
    load_v4_dataset,
    verify_v4_split_provenance,
)

CANONICAL_AA_SET = set("ACDEFGHIKLMNPQRSTVWY")


def _canon_tmpl_keys(kind: str, tid: str) -> List[Tuple[str, str]]:
    if not kind or not tid:
        return []
    out = [(kind, tid)]
    if kind in ("pdb", "ctx", "acc"):
        out.append(("acc", tid))
    return out


def run_pre_gpu_split_gate(
    split_dir: Path | str = V4_DIR,
    ds: Optional[V4Dataset] = None,
    require_recorded_provenance: bool = True,
    oob_shards_count: int = 1,
    run_adversarial: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute all mandatory pre-GPU split & provenance checks; raises `AssertionError`, `ValueError`,
    or `RuntimeError` on any violation and returns a verified summary dict."""
    t0 = time.time()
    sdir = Path(split_dir)
    meta = json.loads((sdir / "v4_split_metadata.json").read_text(encoding="utf-8"))
    prov = verify_v4_split_provenance(sdir, metadata=meta, require_recorded=require_recorded_provenance)

    if ds is None:
        ds = load_v4_dataset(sdir, prepare_views=False, verify_provenance=True)
    else:
        if ds.split_sha256 != prov["split_sha256"]:
            raise RuntimeError(
                f"In-memory V4Dataset split_sha256 ({ds.split_sha256}) != on-disk ({prov['split_sha256']})!"
            )

    n_tot = len(ds.all_seqs)
    n_folds = int(meta["n_folds"])
    n_sub = int(meta["n_subfolds"])
    n_shards = n_folds * n_sub
    n_cells = len(ds.cell_names)
    assert n_tot > 100000 and n_cells >= 31, f"Unexpectedly small v4 corpus: N={n_tot}, cells={n_cells}"
    if "corpus_totals" in meta and "total_active" in meta["corpus_totals"]:
        assert int(meta["corpus_totals"]["total_active"]) == n_tot, (
            f"Metadata total_active={meta['corpus_totals']['total_active']} != TSV row count {n_tot}!"
        )

    # 1. Verify pinned base snapshot immutability when provenance declares a pinned incremental base
    pinned_checked = 0
    rec_base_ver = str(meta.get("provenance", {}).get("base_version", ""))
    rec_base_sha = str(meta.get("provenance", {}).get("base_split_sha256", ""))
    if rec_base_ver:
        for snap_dir in sorted(sdir.glob("_pinned_*_snapshot")):
            if not (snap_dir.is_dir() and (snap_dir / "v4_sequences.tsv.gz").is_file()):
                continue
            snap_meta_p = snap_dir / "v4_split_metadata.json"
            if snap_meta_p.is_file():
                snap_meta = json.loads(snap_meta_p.read_text(encoding="utf-8"))
                snap_ver = str(snap_meta.get("version", ""))
                exp_base_sha = str(snap_meta.get("provenance", {}).get("split_sha256", ""))
                if snap_ver and snap_ver == rec_base_ver and exp_base_sha and rec_base_sha:
                    assert exp_base_sha == rec_base_sha, (
                        f"base_split_sha256 mismatch for {snap_ver}: metadata={rec_base_sha} vs snapshot={exp_base_sha}"
                    )
            snap_n = 0
            with gzip.open(snap_dir / "v4_sequences.tsv.gz", "rt", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    i = int(row["v4_idx"])
                    assert ds.all_seqs[i] == row["seq"], f"Pinned base row {i} sequence mutated!"
                    assert ds.seq_shas[i] == row["seq_sha256"], f"Pinned base row {i} seq_sha256 mutated!"
                    assert ds.roles[i] == row["role"], f"Pinned base row {i} role mutated!"
                    assert ds.cells[i] == row["cell"], f"Pinned base row {i} cell mutated!"
                    assert int(ds.shards[i]) == int(row["shard"]), f"Pinned base row {i} shard mutated!"
                    assert int(ds.folds[i]) == int(row["fold"]), f"Pinned base row {i} fold mutated!"
                    assert int(ds.subfolds[i]) == int(row["subfold"]), f"Pinned base row {i} subfold mutated!"
                    snap_n += 1
            pinned_checked = max(pinned_checked, snap_n)

    # 2. Row schema, seq_sha256 integrity, duplicates, viral disjointness, and post-v4.2 L_norm >= 45
    bg_idxs = [i for i, r in enumerate(ds.roles) if r == "bg_nat"]
    assert bg_idxs == list(range(len(bg_idxs))), "bg_nat rows must form contiguous prefix 0 .. n_bg_nat - 1!"

    cell_meta_seen: Dict[str, Tuple[str, str, str]] = {}
    for i in range(n_tot):
        s = ds.all_seqs[i]
        assert 50 <= len(s) <= 500 and set(s) <= CANONICAL_AA_SET, f"Row {i} invalid length/alphabet!"
        assert seq_sha256(s) == ds.seq_shas[i], f"Row {i} seq_sha256 disagrees with actual sequence!"
        sh = int(ds.shards[i])
        assert 0 <= sh < n_shards, f"Row {i} shard={sh} out of range [0, {n_shards - 1}]!"
        assert int(ds.folds[i]) == sh // n_sub and int(ds.subfolds[i]) == sh % n_sub, (
            f"Row {i} shard/fold/subfold inconsistent: shard={sh}, fold={ds.folds[i]}, subfold={ds.subfolds[i]}!"
        )
        role = ds.roles[i]
        lbl = int(ds.labels[i])
        assert role in ("bg_nat", "syn", "mf_train_only"), f"Row {i} invalid role={role!r}!"
        assert (role == "syn") == (lbl == 1), f"Row {i} role={role!r} vs label={lbl} mismatch!"
        if role == "syn":
            c = ds.cells[i]
            sig = (ds.archs[i], ds.conditionings[i], ds.family_groups[i])
            assert c in ds.cell_to_arch and sig[0] and sig[1], f"Row {i} missing cell/arch/conditioning!"
            prev_sig = cell_meta_seen.setdefault(c, sig)
            assert prev_sig == sig, f"Cell {c} has inconsistent metadata {prev_sig} vs {sig} at row {i}!"
        else:
            assert int(ds.nat_strata_ids[i]) >= 0, f"Natural row {i} ({role}) has invalid stratum {ds.nat_strata[i]!r}!"

    assert len(ds.seq_shas) == len(set(ds.seq_shas)), "Duplicate exact seq_sha256 found in v4_sequences.tsv!"
    norm_shas = [norm_trim_sha256(s) for s in ds.all_seqs]
    assert len(norm_shas) == len(set(norm_shas)), "Duplicate construct-normalized [10:-5] sequence found!"

    # Enforce L_norm >= 45 on all wave72 / post-v4.2 rows even on remote Vast hosts without snapshot files
    if rec_base_ver:
        base_v42_end = int(meta.get("provenance", {}).get("pinned_base_rows", 104474))
        post_v42_idxs = list(range(base_v42_end, n_tot))
    else:
        post_v42_idxs = [i for i in range(n_tot) if ds.waves[i] == "wave72"]
    if post_v42_idxs:
        short_new = [i for i in post_v42_idxs if len(normalize_construct_seq(ds.all_seqs[i])) < 45]
        assert not short_new, f"Found {len(short_new)} wave72/post-v4.2 sequences with L_norm < 45: {short_new[:5]}"
        if ds.view_specs is not None:
            untrimmed_new = [
                i for i in post_v42_idxs
                if ds.view_specs[i][2] == 1 and ds.view_specs[i][0] == ds.view_specs[i][1]
            ]
            assert not untrimmed_new, f"Found {len(untrimmed_new)} untrimmed view_specs fallbacks in wave72/post-v4.2 rows!"

    sha_to_idx = {sh: i for i, sh in enumerate(ds.seq_shas)}
    viral_p = sdir / "v4_viral_exclusions.tsv"
    if viral_p.is_file():
        viral_excl_shas: Set[str] = set()
        with viral_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                assert row["max_viral_fid"] != "manifest_flag", "Asymmetric manifest_flag viral exclusion detected!"
                viral_excl_shas.add(row["seq_sha256"].strip())
        leaked_viral = viral_excl_shas & set(sha_to_idx.keys())
        assert not leaked_viral, f"Found {len(leaked_viral)} viral-excluded SHAs inside active v4_sequences.tsv!"

    # 3. Strict 1-component -> 1-shard, matched-pair completeness, zero stranded mf_train_only, & raw TSV parity
    comp_to_sh: Dict[int, int] = {}
    for i in range(n_tot):
        cid = int(ds.component_ids[i])
        sh = int(ds.shards[i])
        prev = comp_to_sh.get(cid)
        if prev is None:
            comp_to_sh[cid] = sh
        else:
            assert prev == sh, f"Component {cid} spans multiple shards ({prev} vs {sh})!"

    assert len(ds.syn_to_nat_idx) >= 20000, f"Unexpectedly few matched pairs: {len(ds.syn_to_nat_idx)}!"
    paired_nat_idxs: Set[int] = set()
    for si, ni in ds.syn_to_nat_idx.items():
        assert ds.roles[si] == "syn" and ds.roles[ni] in ("bg_nat", "mf_train_only"), (
            f"Invalid matched-pair endpoint roles ({si}:{ds.roles[si]} -> {ni}:{ds.roles[ni]})!"
        )
        assert int(ds.component_ids[si]) == int(ds.component_ids[ni]), f"Pair ({si},{ni}) split across components!"
        assert int(ds.shards[si]) == int(ds.shards[ni]), f"Pair ({si},{ni}) split across shards!"
        paired_nat_idxs.add(ni)

    stranded_mf = [i for i, r in enumerate(ds.roles) if r == "mf_train_only" and i not in paired_nat_idxs]
    assert not stranded_mf, f"Found {len(stranded_mf)} stranded mf_train_only naturals with no active paired syn!"

    raw_pair_files = [ROUND2_DIR / "matched_family_pairs_v3_w71.tsv"] + sorted(
        REPO_ROOT.glob("sequences_wave*_filtered/*matched_pairs*.tsv")
    )
    for raw_p in raw_pair_files:
        if raw_p.is_file():
            with raw_p.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    s_sh = (row.get("syn_seq_sha256") or "").strip()
                    n_sh = (row.get("nat_seq_sha256") or "").strip()
                    if s_sh in sha_to_idx and n_sh in sha_to_idx:
                        si, ni = sha_to_idx[s_sh], sha_to_idx[n_sh]
                        assert int(ds.shards[si]) == int(ds.shards[ni]), (
                            f"Active pair ({si},{ni}) from {raw_p.name} crossed shard boundary!"
                        )

    # Local natural FASTA accession -> shard check (`syn(pdb|ctx) <-> nat(acc|pdb)`) when FASTAs are present
    nat_fastas = [
        ROUND2_DIR / "natural_strata_12k.fasta",
        ROUND2_DIR / "natural_aux_hardmine_v26.fasta",
        ROUND2_DIR / "natural_matched_family_v3_w71.fasta",
    ]
    nat_idx_to_accs: Dict[int, Set[Tuple[str, str]]] = {}
    if all(fp.is_file() for fp in nat_fastas):
        nat_sha_accs = build_natural_accession_index(nat_fastas)
        for sh, accs in nat_sha_accs.items():
            if sh in sha_to_idx:
                nat_idx_to_accs[sha_to_idx[sh]] = set(accs)

    # 4. All folds x oob_shards_count: zero component/cross-kind/syn-nat template leak & min cell N >= 60
    oob_modes_to_check = sorted({1, 2, int(oob_shards_count)})
    min_fold_cell_n = 10**9
    for oob_cnt in oob_modes_to_check:
        for fi in range(n_folds):
            sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_cnt)
            assert len(sp.test_cells) == n_cells and len(sp.oob_val_cell_names) == n_cells
            assert sp.split_sha256 == prov["split_sha256"]
            assert isinstance(sp.oob_id_filter_stats, dict) and sp.oob_id_filter_stats.get("n_oob_nat", 0) > 0
            assert not bool(np.any(sp.oob_val_syn_is_hard)), "oob_val_syn_is_hard must be uniform (all False)!"

            def _part_tmpls(syn_arr: np.ndarray, nat_arr: np.ndarray) -> Set[Tuple[str, str]]:
                out: Set[Tuple[str, str]] = set()
                for k in syn_arr.tolist():
                    out.update(_canon_tmpl_keys(ds.template_kinds[int(k)], ds.template_ids[int(k)]))
                if nat_idx_to_accs:
                    for k in nat_arr.tolist():
                        out.update(nat_idx_to_accs.get(int(k), set()))
                return out

            te_syn = np.concatenate([sp.test_syn_by_cell[c] for c in sp.test_cells])
            tr_t = _part_tmpls(sp.pos_canon_global, sp.neg_canon_global)
            oob_t = _part_tmpls(sp.oob_val_syn_global, sp.oob_val_nat_global)
            te_t = _part_tmpls(te_syn, sp.test_nat_global)
            assert tr_t.isdisjoint(te_t), f"Fold {fi} (oob={oob_cnt}) train/test template or nat-accession leak!"
            assert tr_t.isdisjoint(oob_t), f"Fold {fi} (oob={oob_cnt}) train/OOB template or nat-accession leak!"
            assert oob_t.isdisjoint(te_t), f"Fold {fi} (oob={oob_cnt}) OOB/test template or nat-accession leak!"
            if oob_cnt == 1:
                min_fold_cell_n = min(min_fold_cell_n, min(len(v) for v in sp.test_syn_by_cell.values()))
    assert min_fold_cell_n >= 60, f"Minimum per-fold test cell count {min_fold_cell_n} < 60!"

    # 5. All metadata protocols + all dynamic `loao:<arch>` protocols across active oob_shards_count
    sp0_full = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=int(oob_shards_count))
    dyn_loao_protos = [f"loao:{a}" for a in sorted(set(ds.cell_to_arch.values()))]
    all_protos = ["full"] + sorted(set(ds.metadata.get("generalization_protocols", {}).keys()) | set(dyn_loao_protos))
    for proto in all_protos:
        sp_p = (
            sp0_full
            if proto == "full"
            else build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=int(oob_shards_count))
        )
        assert len(sp_p.test_cells) >= 1, f"{proto} produced 0 test cells!"
        assert sp_p.n_bg_nat_train == sp0_full.n_bg_nat_train, f"{proto} amputated bg_nat!"
        assert len(sp_p.oob_val_nat_global) == len(sp0_full.oob_val_nat_global), f"{proto} changed oob_val_nat!"
        assert len(sp_p.test_nat_global) == len(sp0_full.test_nat_global), f"{proto} changed test_nat!"
        if proto != "full":
            tr_c = set(sp_p.pos_cnames)
            oob_c = set(sp_p.oob_val_cell_names)
            te_c = set(sp_p.test_cells)
            assert tr_c.isdisjoint(te_c), f"{proto} leaked held-out test cell into train!"
            assert oob_c.isdisjoint(te_c), f"{proto} leaked held-out test cell into OOB!"
            if not proto.endswith("_within_arch"):
                tr_a = {ds.archs[int(i)] for i in sp_p.pos_canon_global}
                oob_a = {ds.archs[int(i)] for i in sp_p.oob_val_syn_global}
                te_a = {ds.archs[int(i)] for v in sp_p.test_syn_by_cell.values() for i in v}
                assert tr_a.isdisjoint(te_a), f"{proto} leaked test arch into train!"
                assert oob_a.isdisjoint(te_a), f"{proto} leaked test arch into OOB!"

        pos_m = sp_p.y_canon > 0.5
        neg_m = ~pos_m
        w_pos_sum = float(np.sum(sp_p.w_canon[pos_m]))
        w_neg_sum = float(np.sum(sp_p.w_canon[neg_m]))
        assert abs(w_pos_sum / max(1e-9, w_neg_sum) - 1.0) < 1e-4, f"{proto} Pos:Neg weight parity broken!"
        for sid in range(len(NAT_STRATA_ORDER)):
            sh_s = float(np.sum(sp_p.w_canon[neg_m & (sp_p.st_canon == sid)])) / w_neg_sum
            assert 0.235 <= sh_s <= 0.265, f"{proto} negative stratum {sid} weight out of bounds: {sh_s:.4f}"

    # 6. Kish N_eff (both invariant `bg_nat` N_eff and total corpus N_eff), (nat_stratum, wave) balance, & ZymCTRL KS
    neffs_tot: List[float] = []
    neffs_bgnat: List[float] = []
    for fi in range(n_folds):
        cs_tot = Counter(int(ds.component_ids[i]) for i in range(n_tot) if int(ds.folds[i]) == fi)
        v_tot = np.array(list(cs_tot.values()), dtype=np.float64)
        neffs_tot.append(float((v_tot.sum() ** 2) / np.sum(v_tot ** 2)))

        cs_bg = Counter(int(ds.component_ids[i]) for i in bg_idxs if int(ds.folds[i]) == fi)
        v_bg = np.array(list(cs_bg.values()), dtype=np.float64)
        neffs_bgnat.append(float((v_bg.sum() ** 2) / np.sum(v_bg ** 2)))

    assert min(neffs_bgnat) >= 1500.0 and min(neffs_bgnat) / max(neffs_bgnat) >= 0.50, (
        f"Unbalanced bg_nat Fold N_eff: {neffs_bgnat}"
    )
    assert min(neffs_tot) >= 1000.0 and min(neffs_tot) / max(neffs_tot) >= 0.30, (
        f"Total Fold N_eff degraded severely: {neffs_tot}"
    )

    bg_waves = [w for w, cnt in Counter(ds.waves[i] for i in bg_idxs).items() if cnt >= 500]
    for sid, st_nm in enumerate(NAT_STRATA_ORDER):
        for w_nm in bg_waves:
            w_rates = []
            for fi in range(n_folds):
                st_f = [i for i in bg_idxs if int(ds.nat_strata_ids[i]) == sid and int(ds.folds[i]) == fi]
                w_rates.append(sum(1 for i in st_f if ds.waves[i] == w_nm) / max(1, len(st_f)))
            span_pp = (max(w_rates) - min(w_rates)) * 100.0
            assert span_pp <= 1.0, f"Stratum {st_nm} wave={w_nm} fold span {span_pp:.2f}pp > 1.0pp!"

    Ls = np.arange(50, 501)
    nat_cdf = np.zeros(len(Ls), dtype=np.float64)
    for sid in range(len(NAT_STRATA_ORDER)):
        arr = np.array([len(ds.all_seqs[i]) for i in bg_idxs if int(ds.nat_strata_ids[i]) == sid])
        nat_cdf += 0.25 * np.array([float(np.mean(arr <= L)) for L in Ls])
    zym_ks: Dict[str, float] = {}
    for zc in ("zymctrl_base", "zymctrl_fulldist"):
        if zc not in cell_meta_seen:
            continue
        zl = np.array([len(ds.all_seqs[i]) for i in range(n_tot) if ds.cells[i] == zc])
        ks_val = float(np.max(np.abs([float(np.mean(zl <= L)) for L in Ls] - nat_cdf)))
        zym_ks[zc] = round(ks_val, 4)
        assert ks_val <= 0.115, f"{zc} Q(L) KS={ks_val:.4f} > 0.115!"

    adv_summary: Dict[str, float] = {}
    if run_adversarial:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold
        from audit_v4_split_health import feat28_surface

        for tag, mask_idxs in (
            ("syn_fold_ovr", [i for i, r in enumerate(ds.roles) if r == "syn"]),
            ("bgnat_fold_ovr", bg_idxs),
        ):
            X = feat28_surface([ds.all_seqs[i] for i in mask_idxs])
            y = np.array([int(ds.folds[i]) for i in mask_idxs], dtype=np.int32)
            g = np.array([int(ds.component_ids[i]) for i in mask_idxs], dtype=np.int64)
            gkf = GroupKFold(n_splits=n_folds)
            oof_p = np.zeros((len(mask_idxs), n_folds), dtype=np.float64)
            for tr_i, va_i in gkf.split(X, y, g):
                clf = HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=42)
                clf.fit(X[tr_i], y[tr_i])
                oof_p[va_i] = clf.predict_proba(X[va_i])
            auc_ovr = float(roc_auc_score(y, oof_p, multi_class="ovr", average="macro"))
            adv_summary[tag] = round(auc_ovr, 4)
            assert 0.47 <= auc_ovr <= 0.53, f"Adversarial fold-exchangeability {tag} AUC={auc_ovr:.4f} out of bounds!"

    summary = {
        "status": "PASS",
        "version": prov["version"],
        "split_sha256": prov["split_sha256"],
        "n_active": n_tot,
        "n_bg_nat": len(bg_idxs),
        "n_matched_pairs": len(ds.syn_to_nat_idx),
        "pinned_base_rows_verified": pinned_checked,
        "min_fold_cell_n": int(min_fold_cell_n),
        "fold_neff_bgnat": [round(x, 1) for x in neffs_bgnat],
        "fold_neff_total": [round(x, 1) for x in neffs_tot],
        "zymctrl_ks": zym_ks,
        "protocols_verified": len(all_protos),
        "oob_modes_verified": oob_modes_to_check,
        "adversarial": adv_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if not quiet:
        print(
            f"[SPLIT-GATE PASS] version={summary['version']} sha256={summary['split_sha256'][:16]}... "
            f"N={n_tot:,} pairs={len(ds.syn_to_nat_idx):,} pinned={pinned_checked:,} "
            f"min_cell_f={min_fold_cell_n} protos={len(all_protos)} ({summary['elapsed_sec']}s)",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard Pre-GPU Split Hygiene & Provenance Gate.")
    ap.add_argument("--split-dir", type=str, default=str(V4_DIR))
    ap.add_argument("--oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--adversarial", action="store_true", help="Also run GroupKFold 5-way Fold-ID exchangeability check.")
    ap.add_argument("--allow-unrecorded-provenance", action="store_true")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    res = run_pre_gpu_split_gate(
        split_dir=Path(args.split_dir),
        require_recorded_provenance=not bool(args.allow_unrecorded_provenance),
        oob_shards_count=int(args.oob_shards),
        run_adversarial=bool(args.adversarial),
        quiet=False,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
