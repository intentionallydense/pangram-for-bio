#!/usr/bin/env python3
"""Build Wave-7.2 targeted conditioning inputs (`round2/inputs_cache/wave72/`) from `v4.2`.

Non-destructive: NEVER modifies `round2/v4_split/`, `round2/inputs_cache/wave7*`, or Waves 1-7.1 FASTAs.

Tracks built
------------
1. Track 1A — Free AFDB / Foldcomp Structure Pool (`afdb_ready_w71.json` + `w72_afdb_pdbs.tar.gz`):
   - Unpaired `v4.2` `bg_nat` (`Nat12k` + `AuxV26`) targets in `Excised_Domains` (up to `--max-excised-afdb`,
     default 1,500) and `Post2021_Temporal` (all Foldcomp-indexed hits) with `component_size <= 3`,
     uniformly stratified across all 10 `v4.2` shards and length quantiles.
   - Reuses validated Wave-7/7.1 PDBs when available; fetches & slice-validates remaining targets via
     Foldcomp S3 (`afdb_swissprot_v4` / `afdb_uniprot_v6`) with `min_mean_plddt=70.0, plddt_term_bypass=70.0`.
2. Track 1B — ESMFold GPU Queue (`esmfold_candidates_w71.json`):
   - Unpaired `v4.2` `bg_nat` targets (`component_size <= 3`, disjoint from Track 1A, skipping known
     Wave-7 `low_plddt` failures): up to `--max-post-esmfold` (default 1,400) `Post2021_Temporal` +
     `--max-excised-esmfold` (default 150) non-AFDB `Excised_Domains`, uniformly stratified across
     all 10 shards and length quantiles.
3. Track 1C — Component-Safe Homolog-Conditioned Mirrors (`clusters_{poet2,dayhoff,protmamba}_w72_{a,b}.json`):
   - Remaining unpaired `Post2021_Temporal` + `Excised_Domains` `v4.2` `bg_nat` targets (`comp_sz <= 3`,
     disjoint from Track 1A/1B).
   - Mines `>=2` diverse siblings from local non-viral `round2/.natural_build/` FASTAs via MMseqs2
     (`-s 7.5 -e 1e-2 --min-seq-id 0.30 -c 0.70 --cov-mode 0`).
   - Strictly screens every sibling against `viral_ref_sprot_clean.fasta` (`c30_e5e2`) AND against
     all `v4.2` active sequences (dropping any sibling that hits a `v4.2` sequence in a DIFFERENT
     `component_id` than its own target, preventing cross-fold component bridging).
4. Track 2 — ZymCTRL Short-Tail + Fresh-EC Pools (`zymctrl_base_ecs_w72.json`, `zymctrl_fulldist_ecs_w72.json`):
   - Recovers `<200 aa` ECs not yet present in `zymctrl_base` (247 ECs) / `zymctrl_fulldist` (115 ECs),
     plus disjoint unused `200-349 aa` fresh ECs from `zymctrl_fresh_ecs_w71.json`, plus exact
     short-shortfall length PMFs (`zymctrl_short_pmf_w72.json`) so Wave 7.2 unlocks the 764 / 655
     existing Wave-7.1 `>=200 aa` ZymCTRL sequences under clean Q(L) balancing.
5. Track 3 — Exact `v4.2` Stratum-Balanced `bg_nat` Q(L) PMF (`v42_nat_ql_pmf.json`) for DPLM-2
   unconditional diversity shards (`w72_dplm2_650m_uncond*`).
6. Auxiliary reference files for Phase 2 filtering:
   - `w72_target_nats.fasta` (all Track 1 target naturals with `stratum`, `acc`, `v4_idx`, `component_id`)
   - `w72_v4_active_comps.fasta.gz` (all active `v4.2` seqs tagged with `component_id` for zero-bridging check)
   - `w72_sibling_homologs_ref.fasta.gz` (all Track 1 prompt/sibling seqs for `<0.90` near-natural check)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gzip
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
INPUTS_CACHE_DIR = ROUND2_DIR / "inputs_cache"
V4_DIR = ROUND2_DIR / "v4_split"
WAVE7_DIR = INPUTS_CACHE_DIR / "wave7"
WAVE71_DIR = INPUTS_CACHE_DIR / "wave71"
WAVE72_DIR = INPUTS_CACHE_DIR / "wave72"

for _p in (ROUND2_DIR, V4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_wave7_matched_nat_inputs import (  # noqa: E402
    AUX26_FASTA,
    NAT12K_FASTA,
    VIRAL_KEYWORDS,
    AuxTarget,
    fetch_and_extract_foldcomp_pdb,
    find_mmseqs_binary,
    load_foldcomp_index_readonly,
    select_diverse_siblings,
    seq_sha256,
    write_fasta,
)
from build_wave71_inputs import _load_w7_pdb_from_disk_or_tar, _load_w7_v6_spans_readonly  # noqa: E402
from common import MAX_LEN, MIN_LEN, is_valid_synthetic_seq, parse_fasta  # noqa: E402
from v4_split_loader import NAT_STRATA_ORDER, load_v4_dataset  # noqa: E402

MANIFEST_JSON = INPUTS_CACHE_DIR / "manifest.json"
W7_QC_CACHE_JSON = WAVE7_DIR / ".afdb_qc_cache_w7.json"
W71_FRESH_ECS_JSON = WAVE71_DIR / "zymctrl_fresh_ecs_w71.json"
VIRAL_SPROT_CLEAN_FASTA = NAT_BUILD_DIR / "viral_ref_sprot_clean.fasta"

LOCAL_HOMOLOG_DB_FASTAS: Tuple[Path, ...] = (
    NAT_BUILD_DIR / "uniprot_post2021_uniref50_homologs_v26.fasta",
    NAT_BUILD_DIR / "uniprot_post2021_uniref50_homologs_b2_v26.fasta",
    NAT_BUILD_DIR / "uniprot_post2021_temporal_raw_anystart_v2.fasta",
    NAT_BUILD_DIR / "sprot_nonviral_50_500.fasta",
    NAT_BUILD_DIR / "excised_domains_combined_ref.fasta",
    NAT_BUILD_DIR / "uniprot_pre2021_sprot_uniref50_homologs_v26.fasta",
    NAT_BUILD_DIR / "uniprot_pre2021_sprot_uniref50_homologs_b2_v26.fasta",
)


def parse_aux_target_from_v4(
    v4_idx: int,
    seq: str,
    stratum: str,
    wave: str,
    hdr: str,
) -> AuxTarget:
    tok0 = hdr.split()[0] if hdr else f"V4Nat_{v4_idx:06d}"
    m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
    acc = m_acc.group(1).split("-")[0] if m_acc else tok0
    m_src = re.search(r"(?:^|\s)source=(\S+)", hdr)
    src = m_src.group(1) if m_src else wave
    m_pdb = re.search(r"(?:^|\s)pdb=(\S+)", hdr)
    pdb_code = m_pdb.group(1) if m_pdb else ""
    span_start: Optional[int] = None
    span_end: Optional[int] = None
    m_sp = re.search(r"(?:^|\s)span=(\d+)\.\.(\d+)", hdr)
    if m_sp:
        span_start, span_end = int(m_sp.group(1)), int(m_sp.group(2))
    parent_len: Optional[int] = None
    m_pl = re.search(r"(?:^|\s)parent_len=(\d+)", hdr)
    if m_pl:
        parent_len = int(m_pl.group(1))
    return AuxTarget(
        aux_id=tok0,
        stratum=stratum,
        acc=acc,
        seq=seq,
        seq_sha256=seq_sha256(seq),
        header=hdr,
        source=src,
        pdb_code=pdb_code,
        span_start=span_start,
        span_end=span_end,
        parent_len=parent_len,
    )


def stratified_shard_length_sample(
    items: Sequence[Tuple[int, int, AuxTarget]],  # (v4_idx, shard, AuxTarget)
    limit: int,
    seed: int,
) -> List[Tuple[int, int, AuxTarget]]:
    """Deterministically sample up to `limit` targets evenly across 10 shards and length quantiles."""
    if limit <= 0 or len(items) <= limit:
        return sorted(items, key=lambda x: (x[1], len(x[2].seq), x[2].aux_id))

    by_sh: Dict[int, List[Tuple[int, int, AuxTarget]]] = defaultdict(list)
    for it in items:
        by_sh[it[1]].append(it)
    rng = random.Random(seed)
    for sh in by_sh:
        by_sh[sh].sort(key=lambda x: (len(x[2].seq), rng.random(), x[2].aux_id))

    shards = sorted(by_sh.keys())
    quotas: Dict[int, int] = {}
    q_base, q_rem = divmod(limit, len(shards))
    for i, sh in enumerate(shards):
        quotas[sh] = min(len(by_sh[sh]), q_base + (1 if i < q_rem else 0))

    shortfall = limit - sum(quotas.values())
    while shortfall > 0:
        progressed = False
        for sh in shards:
            if shortfall <= 0:
                break
            if quotas[sh] < len(by_sh[sh]):
                quotas[sh] += 1
                shortfall -= 1
                progressed = True
        if not progressed:
            break

    picked: List[Tuple[int, int, AuxTarget]] = []
    for sh in shards:
        arr = by_sh[sh]
        k = quotas[sh]
        if k <= 0:
            continue
        if k >= len(arr):
            picked.extend(arr)
        elif k == 1:
            picked.append(arr[len(arr) // 2])
        else:
            step = (len(arr) - 1) / float(k - 1)
            seen_pos: Set[int] = set()
            for j in range(k):
                pos = min(len(arr) - 1, int(round(j * step)))
                while pos in seen_pos and pos + 1 < len(arr):
                    pos += 1
                seen_pos.add(pos)
                picked.append(arr[pos])
    picked.sort(key=lambda x: (x[1], len(x[2].seq), x[2].aux_id))
    return picked


def build_track1a_afdb(
    candidates: Sequence[Tuple[int, int, AuxTarget]],
    fc_v4: Dict[str, Tuple[int, int]],
    fc_v6: Dict[str, Tuple[int, int]],
    w7_qc: Dict[str, Dict[str, object]],
    out_dir: Path,
    pdb_workers: int = 24,
    skip_fetch: bool = False,
) -> Tuple[List[Dict[str, object]], Set[str], Dict[str, int]]:
    """Fetch & slice-validate Foldcomp v4/v6 PDBs for Track 1A (Excised_Domains + Post2021_Temporal)."""
    t0 = time.time()
    pdbs_dir = out_dir / "pdbs"
    pdbs_dir.mkdir(parents=True, exist_ok=True)
    cache_p = out_dir / ".afdb_qc_cache_w72.json"
    local_qc: Dict[str, Dict[str, object]] = {}
    if cache_p.is_file():
        try:
            local_qc = json.loads(cache_p.read_text(encoding="utf-8"))
        except Exception:
            local_qc = {}

    w7_pdbs_dir = WAVE7_DIR / "pdbs"
    w7_tar_path = WAVE7_DIR / "w7_pdbs.tar.gz"
    w71_pdbs_dir = WAVE71_DIR / "pdbs"
    tar_obj: Optional[tarfile.TarFile] = None
    tar_members: Dict[str, tarfile.TarInfo] = {}

    ready_meta: Dict[str, Dict[str, object]] = {}
    to_fetch: List[Tuple[AuxTarget, Path]] = []
    reused = 0
    cached_skip = 0

    for _v4i, _sh, t in candidates:
        dst = pdbs_dir / f"{t.aux_id}.pdb"
        lc = local_qc.get(t.aux_id)
        if lc is not None:
            if lc.get("valid") and dst.is_file() and dst.stat().st_size > 200:
                ready_meta[t.aux_id] = lc
                reused += 1
            else:
                cached_skip += 1
            continue
        # Check existing valid Wave-7 / Wave-7.1 PDBs first
        w7_c = w7_qc.get(t.aux_id)
        if w7_c and w7_c.get("valid"):
            if (w71_pdbs_dir / f"{t.aux_id}.pdb").is_file():
                shutil.copy2(w71_pdbs_dir / f"{t.aux_id}.pdb", dst)
                local_qc[t.aux_id] = w7_c
                ready_meta[t.aux_id] = w7_c
                reused += 1
                continue
            if not (w7_pdbs_dir / f"{t.aux_id}.pdb").is_file() and tar_obj is None and w7_tar_path.is_file():
                tar_obj = tarfile.open(w7_tar_path, "r:gz")
                tar_members = {m.name: m for m in tar_obj.getmembers() if m.isfile()}
            if _load_w7_pdb_from_disk_or_tar(t.aux_id, dst, w7_pdbs_dir, tar_obj, tar_members):
                local_qc[t.aux_id] = w7_c
                ready_meta[t.aux_id] = w7_c
                reused += 1
                continue
        to_fetch.append((t, dst))

    if tar_obj is not None:
        tar_obj.close()

    def _fetch_one(t: AuxTarget, dst: Path) -> Dict[str, object]:
        if t.acc in fc_v4:
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v4[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_swissprot_v4", src_tag="foldcomp",
            )
            if meta is not None and meta.get("valid"):
                return meta
            if meta is not None and t.acc not in fc_v6:
                return meta
        if t.acc in fc_v6:
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v6[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_uniprot_v6", src_tag="foldcomp_v6",
            )
            if meta is not None:
                return meta
        return {"valid": False, "reason": "not_in_foldcomp"}

    fetched_ok = 0
    fetched_fail = Counter()
    if to_fetch and not skip_fetch:
        print(
            f"[track1a] Fetching {len(to_fetch):,} Foldcomp PDBs (reused={reused:,}, "
            f"cached_skip={cached_skip:,}, workers={pdb_workers})...",
            flush=True,
        )
        pending = list(to_fetch)
        for attempt_round in range(2):
            if not pending:
                break
            retry: List[Tuple[AuxTarget, Path]] = []
            done_n = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(pdb_workers))) as ex:
                fmap = {ex.submit(_fetch_one, t, dst): (t, dst) for t, dst in pending}
                for fut in concurrent.futures.as_completed(fmap):
                    t, dst = fmap[fut]
                    done_n += 1
                    try:
                        meta = fut.result()
                    except Exception as exc:
                        meta = {"valid": False, "reason": f"exc:{type(exc).__name__}"}
                    if meta and meta.get("valid") and dst.is_file() and dst.stat().st_size > 200:
                        local_qc[t.aux_id] = meta
                        ready_meta[t.aux_id] = meta
                        fetched_ok += 1
                    else:
                        reason = str((meta or {}).get("reason", "unknown"))
                        if attempt_round == 0 and (reason.startswith("exc:") or "http" in reason or "timeout" in reason or "transient" in reason):
                            retry.append((t, dst))
                        else:
                            local_qc[t.aux_id] = meta or {"valid": False, "reason": reason}
                            fetched_fail[reason] += 1
                    if done_n % 250 == 0 or done_n == len(pending):
                        print(
                            f"  [track1a r{attempt_round+1}] {done_n:,}/{len(pending):,} | "
                            f"valid={fetched_ok + reused:,} | elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )
            pending = retry
            if pending:
                time.sleep(2.0)

        tmp_c = cache_p.with_suffix(".json.tmp")
        tmp_c.write_text(json.dumps(local_qc), encoding="utf-8")
        tmp_c.replace(cache_p)

    item_by_aid = {t.aux_id: (v4i, sh, t) for v4i, sh, t in candidates}
    afdb_entries: List[Dict[str, object]] = []
    pdb_files: List[Path] = []
    for aid in sorted(ready_meta.keys(), key=lambda a: (item_by_aid[a][2].stratum, item_by_aid[a][1], len(item_by_aid[a][2].seq), a)):
        v4i, sh, t = item_by_aid[aid]
        meta = ready_meta[aid]
        pdb_rel = f"pdbs/{t.aux_id}.pdb"
        pdb_abs = out_dir / pdb_rel
        if not pdb_abs.is_file() or pdb_abs.stat().st_size <= 200:
            continue
        pdb_files.append(pdb_abs)
        afdb_entries.append(
            {
                "aux_id": t.aux_id,
                "v4_idx": v4i,
                "v4_shard": sh,
                "stratum": t.stratum,
                "acc": t.acc,
                "is_excised_domain": bool(t.is_excised_domain),
                "nat_seq": t.seq,
                "native_seq": t.seq,
                "nat_seq_sha256": t.seq_sha256,
                "length": len(t.seq),
                "span": t.span_str,
                "pdb_relpath": pdb_rel,
                "mean_plddt": round(float(meta.get("mean_plddt", 0.0)), 2),
                "pdb_src": str(meta.get("pdb_src", "")),
            }
        )

    # Write BOTH afdb_ready_w71.json (expected by esmfold_and_allocate_w71.py) and afdb_ready_w72.json
    payload = json.dumps(afdb_entries)
    (out_dir / "afdb_ready_w71.json").write_text(payload, encoding="utf-8")
    (out_dir / "afdb_ready_w72.json").write_text(payload, encoding="utf-8")

    tar_p = out_dir / "w72_afdb_pdbs.tar.gz"
    tmp_t = tar_p.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_t, "w:gz") as tf:
        for p_abs in sorted(set(pdb_files)):
            tf.add(p_abs, arcname=f"pdbs/{p_abs.name}")
    tmp_t.replace(tar_p)

    st_cnt = Counter(str(e["stratum"]) for e in afdb_entries)
    print(
        f"[track1a] DONE: {len(afdb_entries):,} valid AFDB PDBs ({dict(st_cnt)}) | "
        f"reused={reused:,}, fetched_ok={fetched_ok:,}, fail={dict(fetched_fail.most_common(5))} | "
        f"tar={tar_p.stat().st_size / 1e6:.2f} MB ({time.time() - t0:.1f}s)",
        flush=True,
    )
    used_aids = {str(e["aux_id"]) for e in afdb_entries}
    stats = {"total_ready": len(afdb_entries), "reused": reused, "fetched_ok": fetched_ok, "by_stratum": dict(st_cnt)}
    return afdb_entries, used_aids, stats


def build_track1b_esmfold(
    post_cands: Sequence[Tuple[int, int, AuxTarget]],
    exc_cands: Sequence[Tuple[int, int, AuxTarget]],
    used_aids: Set[str],
    w7_qc: Dict[str, Dict[str, object]],
    max_post: int,
    max_exc: int,
    out_dir: Path,
    seed: int = 2026720,
) -> Tuple[List[Dict[str, object]], Set[str]]:
    """Build Track 1B ESMFold candidate queue for non-AFDB Post2021_Temporal & Excised_Domains."""
    def _elig(items):
        out = []
        for v4i, sh, t in items:
            if t.aux_id in used_aids:
                continue
            qc = w7_qc.get(t.aux_id)
            if qc and not qc.get("valid") and qc.get("reason") == "low_plddt":
                continue
            out.append((v4i, sh, t))
        return out

    pick_post = stratified_shard_length_sample(_elig(post_cands), limit=max_post, seed=seed + 1)
    pick_exc = stratified_shard_length_sample(_elig(exc_cands), limit=max_exc, seed=seed + 2)
    selected = sorted(pick_post + pick_exc, key=lambda x: (x[2].stratum, x[1], len(x[2].seq), x[2].aux_id))

    entries: List[Dict[str, object]] = [
        {
            "aux_id": t.aux_id,
            "v4_idx": v4i,
            "v4_shard": sh,
            "stratum": t.stratum,
            "acc": t.acc,
            "is_excised_domain": bool(t.is_excised_domain),
            "nat_seq": t.seq,
            "native_seq": t.seq,
            "nat_seq_sha256": t.seq_sha256,
            "length": len(t.seq),
            "span": t.span_str,
            "pdb_relpath": f"pdbs_esmfold/{t.aux_id}.pdb",
        }
        for v4i, sh, t in selected
    ]
    payload = json.dumps(entries)
    (out_dir / "esmfold_candidates_w71.json").write_text(payload, encoding="utf-8")
    (out_dir / "esmfold_candidates_w72.json").write_text(payload, encoding="utf-8")

    st_cnt = Counter(str(e["stratum"]) for e in entries)
    med_l = statistics.median([int(e["length"]) for e in entries]) if entries else 0.0
    print(f"[track1b] Wrote {len(entries):,} ESMFold candidates (med_len={med_l:.1f}, strata={dict(st_cnt)})", flush=True)
    return entries, {str(e["aux_id"]) for e in entries}


def build_track1c_homologs(
    rem_cands: Sequence[Tuple[int, int, AuxTarget]],
    ds_v4,
    mmseqs_bin: Path,
    out_dir: Path,
    max_total_clusters: int = 1500,
    threads: int = 8,
    seed: int = 2026725,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Mine strictly non-viral, non-component-bridging homolog siblings from local `.natural_build/` FASTAs
    and allocate across `poet2_homolog`, `dayhoff_3b_homolog`, and `protmamba_qlfix` (2 shards each).
    """
    t0 = time.time()
    if not rem_cands:
        return [], {"total_clusters": 0}

    print(f"[track1c] Mining local homolog siblings for {len(rem_cands):,} remaining unpaired Post2021/Excised targets...", flush=True)
    target_by_aid: Dict[str, Tuple[int, int, AuxTarget]] = {t.aux_id: (v4i, sh, t) for v4i, sh, t in rem_cands}
    target_comp_by_aid: Dict[str, int] = {t.aux_id: int(ds_v4.component_ids[v4i]) for v4i, _, t in rem_cands}
    target_seq_set: Set[str] = {t.seq for _, _, t in rem_cands}

    with tempfile.TemporaryDirectory(prefix="w72_hom_") as td_s:
        td = Path(td_s)
        q_fa = td / "targets.fa"
        write_fasta(q_fa, ((t.aux_id, t.seq) for _, _, t in rem_cands))

        # Build deduplicated local non-viral candidate sibling DB
        db_fa = td / "local_db.fa"
        db_seqs: Dict[str, str] = {}
        seen_db: Set[str] = set()
        n_db = 0
        for fp in LOCAL_HOMOLOG_DB_FASTAS:
            if not fp.is_file():
                continue
            for hdr, raw_s in parse_fasta(fp):
                h_low = hdr.lower()
                if any(vk in h_low for vk in VIRAL_KEYWORDS):
                    continue
                s = raw_s.strip().upper()
                if not (MIN_LEN <= len(s) <= MAX_LEN) or s in seen_db or s in target_seq_set:
                    continue
                if not is_valid_synthetic_seq(s):
                    continue
                seen_db.add(s)
                n_db += 1
                sid = f"DB{n_db}"
                db_seqs[sid] = s
        write_fasta(db_fa, db_seqs.items())
        print(f"  [track1c] Local candidate sibling DB: {n_db:,} unique clean seqs", flush=True)

        # Search targets -> local DB at >=30%-ID, c>=0.70, bidir cov_mode=0 (avoid domain chaining!)
        hom_tsv = td / "hom_hits.tsv"
        subprocess.run(
            [
                str(mmseqs_bin), "easy-search", str(q_fa), str(db_fa), str(hom_tsv), str(td / "scr_hom"),
                "-s", "7.5", "-e", "1e-2", "--min-seq-id", "0.30",
                "-c", "0.70", "--cov-mode", "0", "--max-seqs", "60",
                "--format-output", "query,target,fident,qcov,tcov",
                "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )

        raw_sibs_by_aid: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
        all_hit_sids: Set[str] = set()
        if hom_tsv.is_file():
            with hom_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 5:
                        continue
                    aid, sid = p[0], p[1]
                    fid = float(p[2])
                    if fid > 1.0:
                        fid /= 100.0
                    # Avoid >=90%-ID near-identical siblings so context isn't memorization trap
                    if 0.30 <= fid < 0.90 and sid in db_seqs:
                        raw_sibs_by_aid[aid].append((fid, sid))
                        all_hit_sids.add(sid)

        print(
            f"  [track1c] Raw targets with >=1 local sibling: {len(raw_sibs_by_aid):,} "
            f"(unique hit siblings={len(all_hit_sids):,})",
            flush=True,
        )
        if not all_hit_sids:
            return [], {"total_clusters": 0}

        # Screen ALL candidate hit siblings for:
        #   (a) Viral hits (>=25%-ID, max_cov>=0.30 vs viral_ref_sprot_clean.fasta)
        #   (b) Cross-component bridging (>=25%-ID vs any v4.2 active seq in a DIFFERENT component)
        hit_sib_fa = td / "hit_sibs.fa"
        write_fasta(hit_sib_fa, ((sid, db_seqs[sid]) for sid in sorted(all_hit_sids)))

        viral_bad_sids: Set[str] = set()
        if VIRAL_SPROT_CLEAN_FASTA.is_file():
            v_tsv = td / "sib_vs_viral.tsv"
            subprocess.run(
                [
                    str(mmseqs_bin), "easy-search", str(hit_sib_fa), str(VIRAL_SPROT_CLEAN_FASTA),
                    str(v_tsv), str(td / "scr_v"),
                    "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.25", "-c", "0.30", "--cov-mode", "2",
                    "--max-seqs", "20", "--format-output", "query,target,fident,qcov,tcov",
                    "--threads", str(threads), "-v", "0",
                ],
                check=True,
            )
            if v_tsv.is_file():
                with v_tsv.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) >= 5 and max(float(p[3]), float(p[4])) >= 0.30:
                            viral_bad_sids.add(p[0])

        # Write all v4.2 active seqs to temp FASTA keyed by v4_idx
        v4_fa = td / "v4_active.fa"
        write_fasta(v4_fa, ((str(i), s) for i, s in enumerate(ds_v4.all_seqs)))
        v4_tsv = td / "sib_vs_v4.tsv"
        subprocess.run(
            [
                str(mmseqs_bin), "easy-search", str(hit_sib_fa), str(v4_fa),
                str(v4_tsv), str(td / "scr_v4"),
                "-s", "7.5", "-e", "1e-2", "--min-seq-id", "0.25", "-c", "0.50", "--cov-mode", "2",
                "--max-seqs", "200", "--format-output", "query,target,fident,evalue,qcov,tcov",
                "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )
        sib_hit_comps: Dict[str, Set[int]] = defaultdict(set)
        if v4_tsv.is_file():
            with v4_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 6:
                        continue
                    sid = p[0]
                    v4_i = int(p[1])
                    fid, ev, qc, tc = float(p[2]), float(p[3]), float(p[4]), float(p[5])
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= 0.25 and (min(qc, tc) >= 0.50 or fid >= 0.50 or (fid >= 0.30 and ev <= 1e-15)):
                        sib_hit_comps[sid].add(int(ds_v4.component_ids[v4_i]))

        print(
            f"  [track1c] Sibling screen: viral_dropped={len(viral_bad_sids):,}, "
            f"v4_comp_mapped={len(sib_hit_comps):,}",
            flush=True,
        )

        # Build clean non-bridging clusters where >=1 diverse sibling survives (prefer >=2!)
        clean_clusters: List[Tuple[int, int, AuxTarget, List[str]]] = []
        for aid, pairs in sorted(raw_sibs_by_aid.items()):
            own_comp = target_comp_by_aid[aid]
            v4i, sh, t = target_by_aid[aid]
            clean_cand_sibs: List[Tuple[float, str]] = []
            for fid, sid in pairs:
                if sid in viral_bad_sids:
                    continue
                hit_c = sib_hit_comps.get(sid)
                if hit_c and (hit_c - {own_comp}):
                    continue  # would bridge to another v4.2 component!
                clean_cand_sibs.append((fid, db_seqs[sid]))
            if not clean_cand_sibs:
                continue
            picked = select_diverse_siblings(t.seq, clean_cand_sibs, max_siblings=6)
            if len(picked) >= 1:
                clean_clusters.append((v4i, sh, t, picked))

    # Prefer n_siblings >= 2 first, then stratified across stratum/shard/length
    rng = random.Random(seed)
    by_st: Dict[str, List[Tuple[int, int, AuxTarget, List[str]]]] = defaultdict(list)
    for cl in clean_clusters:
        by_st[cl[2].stratum].append(cl)
    print(
        f"  [track1c] Clean non-bridging clusters found: {len(clean_clusters):,} "
        f"({ {k: len(v) for k, v in by_st.items()} }, "
        f"n_sib>=2: {sum(1 for x in clean_clusters if len(x[3]) >= 2):,})",
        flush=True,
    )

    # Cap to max_total_clusters balanced across Post2021_Temporal and Excised_Domains
    chosen: List[Tuple[int, int, AuxTarget, List[str]]] = []
    if len(clean_clusters) <= max_total_clusters:
        chosen = list(clean_clusters)
    else:
        st_keys = sorted(by_st.keys())
        half = max_total_clusters // max(1, len(st_keys))
        rem_cap = max_total_clusters
        leftovers = []
        for st in st_keys:
            arr = sorted(by_st[st], key=lambda x: (-(1 if len(x[3]) >= 2 else 0), x[1], len(x[2].seq), x[2].aux_id))
            take = min(len(arr), half)
            chosen.extend(arr[:take])
            leftovers.extend(arr[take:])
            rem_cap -= take
        if rem_cap > 0 and leftovers:
            leftovers.sort(key=lambda x: (-(1 if len(x[3]) >= 2 else 0), x[1], len(x[2].seq), x[2].aux_id))
            chosen.extend(leftovers[:rem_cap])

    # Convert to cluster JSON schema matching gen_matched_nat_w7.py and split evenly across 3 homolog cells x 2 shards
    chosen.sort(key=lambda x: (x[2].stratum, x[1], len(x[2].seq), x[2].aux_id))
    entries: List[Dict[str, object]] = []
    for v4i, sh, t, sibs in chosen:
        hom_list = sorted(list(dict.fromkeys(sibs)) + [t.seq], key=lambda s: (len(s), s))
        entries.append(
            {
                "aux_id": t.aux_id,
                "cluster_id": t.aux_id,
                "v4_idx": v4i,
                "v4_shard": sh,
                "stratum": t.stratum,
                "acc": t.acc,
                "nat_seq": t.seq,
                "nat_seq_sha256": t.seq_sha256,
                "length": len(t.seq),
                "target_len": len(t.seq),
                "span": t.span_str,
                "homologs": hom_list,
                "n_siblings": len(hom_list) - 1,
                "nat_source": "v4_bg_nat",
            }
        )

    # Round-robin across 3 homolog generators (poet2, dayhoff, protmamba) preserving (stratum, shard, length)
    gen_buckets: Dict[str, List[Dict[str, object]]] = {"poet2": [], "dayhoff": [], "protmamba": []}
    gen_order = ("poet2", "dayhoff", "protmamba")
    for idx_e, e in enumerate(entries):
        gen_buckets[gen_order[idx_e % 3]].append(e)

    shard_counts: Dict[str, int] = {}
    for gname in gen_order:
        g_list = gen_buckets[gname]
        sh_a = [e for i, e in enumerate(g_list) if i % 2 == 0]
        sh_b = [e for i, e in enumerate(g_list) if i % 2 == 1]
        for sfx, s_items in (("a", sh_a), ("b", sh_b)):
            fname = f"clusters_{gname}_w72_{sfx}.json"
            (out_dir / fname).write_text(json.dumps(s_items), encoding="utf-8")
            shard_counts[fname] = len(s_items)

    st_cnt = Counter(str(e["stratum"]) for e in entries)
    print(
        f"[track1c] DONE: {len(entries):,} clusters ({dict(st_cnt)}) -> {shard_counts} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return entries, {"total_clusters": len(entries), "by_stratum": dict(st_cnt), "shards": shard_counts}


def build_track2_zymctrl(ds_v4, out_dir: Path) -> Dict[str, object]:
    """Build short-tail + fresh-EC pools & short-shortfall Q(L) PMFs for `w72_zymctrl_base` & `w72_zymctrl_fulldist`."""
    man = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    w71_ecs = json.loads(W71_FRESH_ECS_JSON.read_text(encoding="utf-8"))

    all_ecs_map: Dict[str, Dict[str, object]] = {}
    for e in man.get("zymctrl_ecs", []):
        all_ecs_map[str(e["ec"]).strip()] = dict(e)
    for e in w71_ecs:
        all_ecs_map.setdefault(str(e["ec"]).strip(), dict(e))

    # Active ECs already present in v4.2 per cell, plus all ECs ever generated across Waves 1-7.1
    ec_in_base: Set[str] = {
        ds_v4.template_ids[i]
        for i in range(len(ds_v4.all_seqs))
        if ds_v4.cells[i] == "zymctrl_base" and ds_v4.template_kinds[i] == "ec" and ds_v4.template_ids[i]
    }
    ec_in_full: Set[str] = {
        ds_v4.template_ids[i]
        for i in range(len(ds_v4.all_seqs))
        if ds_v4.cells[i] == "zymctrl_fulldist" and ds_v4.template_kinds[i] == "ec" and ds_v4.template_ids[i]
    }
    ec_ever_used: Set[str] = set(ec_in_base) | set(ec_in_full)
    ec_re = re.compile(r"\b(?:EC|ec)=([0-9]+\.[0-9]+\.[0-9]+\.[0-9n-]+)")
    for fp in REPO_ROOT.glob("sequences*/*zymctrl*.fasta"):
        for line in fp.open("r", encoding="utf-8", errors="ignore"):
            if line.startswith(">"):
                ec_ever_used.update(ec_re.findall(line))

    def _ec_sort_key(e: Dict[str, object]) -> Tuple[int, int, int, str]:
        ec_s = str(e["ec"])
        not_used = 0 if ec_s not in ec_ever_used else 1
        p25 = int(e.get("p25_len", e.get("median_len", 250)))
        med = int(e.get("median_len", 250))
        return (not_used, p25, med, ec_s)

    # Short <200 aa ECs not yet in each cell + completely unused 200-349 aa ECs
    fresh_unused_mid = sorted(
        [e for ec, e in all_ecs_map.items() if ec not in ec_ever_used and 200 <= int(e.get("median_len", 250)) < 350],
        key=_ec_sort_key,
    )
    fresh_unused_long = sorted(
        [e for ec, e in all_ecs_map.items() if ec not in ec_ever_used and int(e.get("median_len", 250)) >= 350],
        key=_ec_sort_key,
    )

    short_for_base = sorted(
        [e for ec, e in all_ecs_map.items() if ec not in ec_in_base and int(e.get("median_len", 250)) < 200],
        key=_ec_sort_key,
    )
    short_for_full = sorted(
        [e for ec, e in all_ecs_map.items() if ec not in ec_in_full and int(e.get("median_len", 250)) < 200],
        key=_ec_sort_key,
    )

    # Split fresh_unused_mid & a small slice of fresh_unused_long (lowest p25_len) disjointly between base and fulldist
    mid_base = [e for i, e in enumerate(fresh_unused_mid) if (i % 3) != 2]  # 2/3 to base
    mid_full = [e for i, e in enumerate(fresh_unused_mid) if (i % 3) == 2]  # 1/3 to fulldist
    long_short_p25 = [e for e in fresh_unused_long if int(e.get("p25_len", 400)) < 320]
    long_base = [e for i, e in enumerate(long_short_p25) if i % 2 == 0][:150]
    long_full = [e for i, e in enumerate(long_short_p25) if i % 2 == 1][:100]

    # Avoid overlap between base and fulldist on the 85 completely unused <200 aa ECs
    used_neither_short = [e for e in short_for_base if str(e["ec"]) not in ec_in_full]
    neither_for_base = {str(e["ec"]) for i, e in enumerate(used_neither_short) if (i % 3) != 2}
    neither_for_full = {str(e["ec"]) for i, e in enumerate(used_neither_short) if (i % 3) == 2}

    pool_base = [
        e for e in short_for_base if str(e["ec"]) not in neither_for_full
    ] + mid_base + long_base
    pool_full = [
        e for e in short_for_full if str(e["ec"]) not in neither_for_base
    ] + mid_full + long_full

    # Deduplicate by ec preserving priority order
    def _dedup(lst):
        seen = set()
        out = []
        for e in lst:
            ec = str(e["ec"]).strip()
            if ec not in seen:
                seen.add(ec)
                out.append(e)
        return out

    pool_base = _dedup(pool_base)
    pool_full = _dedup(pool_full)

    (out_dir / "zymctrl_base_ecs_w72.json").write_text(json.dumps(pool_base), encoding="utf-8")
    (out_dir / "zymctrl_fulldist_ecs_w72.json").write_text(json.dumps(pool_full), encoding="utf-8")

    # Compute exact v4.2 stratum-balanced bg_nat length PMF (50..500) + short-biased PMF (50..240)
    bg_lens = np.array([len(ds_v4.all_seqs[i]) for i in range(len(ds_v4.all_seqs)) if ds_v4.roles[i] == "bg_nat"])
    bg_st = np.array([ds_v4.nat_strata_ids[i] for i in range(len(ds_v4.all_seqs)) if ds_v4.roles[i] == "bg_nat"])
    pmf_full: Dict[str, float] = {}
    pmf_short: Dict[str, float] = {}
    for L in range(MIN_LEN, MAX_LEN + 1):
        p_L = 0.0
        for sid in range(len(NAT_STRATA_ORDER)):
            sub = bg_lens[bg_st == sid]
            p_L += 0.25 * float(np.mean(sub == L))
        pmf_full[str(L)] = p_L
        if L <= 240:
            pmf_short[str(L)] = p_L
    # Normalize
    s_full = sum(pmf_full.values())
    pmf_full = {k: v / s_full for k, v in pmf_full.items()}
    s_short = sum(pmf_short.values())
    pmf_short = {k: v / s_short for k, v in pmf_short.items()}

    (out_dir / "v42_nat_ql_pmf.json").write_text(json.dumps(pmf_full, indent=2), encoding="utf-8")
    (out_dir / "zymctrl_short_pmf_w72.json").write_text(json.dumps(pmf_short, indent=2), encoding="utf-8")

    print(
        f"[track2-zymctrl] base_ecs={len(pool_base):,} (<200aa={sum(int(e.get('median_len',250))<200 for e in pool_base)}), "
        f"fulldist_ecs={len(pool_full):,} (<200aa={sum(int(e.get('median_len',250))<200 for e in pool_full)})",
        flush=True,
    )
    return {
        "zymctrl_base_ecs": len(pool_base),
        "zymctrl_base_lt200": sum(int(e.get("median_len", 250)) < 200 for e in pool_base),
        "zymctrl_fulldist_ecs": len(pool_full),
        "zymctrl_fulldist_lt200": sum(int(e.get("median_len", 250)) < 200 for e in pool_full),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Wave-7.2 targeted conditioning inputs from v4.2.")
    ap.add_argument("--out-dir", type=Path, default=WAVE72_DIR)
    ap.add_argument("--max-excised-afdb", type=int, default=1600)
    ap.add_argument("--max-post-esmfold", type=int, default=1400)
    ap.add_argument("--max-excised-esmfold", type=int, default=150)
    ap.add_argument("--max-homolog-clusters", type=int, default=1500)
    ap.add_argument("--max-comp-size", type=int, default=3)
    ap.add_argument("--pdb-workers", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_binary()

    print("=" * 96, flush=True)
    print("BUILDING WAVE-7.2 TARGETED INPUTS FROM ACTIVE v4.2 UNPAIRED bg_nat + FRESH ZYMCTRL ECs", flush=True)
    print("=" * 96, flush=True)

    ds_v4 = load_v4_dataset(V4_DIR, prepare_views=False)
    paired_nat_idxs = set(ds_v4.syn_to_nat_idx.values())
    sha_to_v4 = {sh: i for i, sh in enumerate(ds_v4.seq_shas)}
    comp_sizes = Counter(int(c) for c in ds_v4.component_ids.tolist())

    # Recover original headers for Nat12k + AuxV26 rows
    hdr_by_v4: Dict[int, str] = {}
    for fp in (NAT12K_FASTA, AUX26_FASTA):
        for hdr, seq in parse_fasta(fp):
            sh = seq_sha256(seq)
            if sh in sha_to_v4:
                hdr_by_v4[sha_to_v4[sh]] = hdr

    unp_post: List[Tuple[int, int, AuxTarget]] = []
    unp_exc: List[Tuple[int, int, AuxTarget]] = []
    for i in range(len(ds_v4.all_seqs)):
        if ds_v4.roles[i] != "bg_nat" or i in paired_nat_idxs:
            continue
        if comp_sizes[int(ds_v4.component_ids[i])] > int(args.max_comp_size):
            continue
        st = ds_v4.nat_strata[i]
        if st not in ("Post2021_Temporal", "Excised_Domains"):
            continue
        t = parse_aux_target_from_v4(i, ds_v4.all_seqs[i], st, ds_v4.waves[i], hdr_by_v4.get(i, ""))
        rec = (i, int(ds_v4.shards[i]), t)
        if st == "Post2021_Temporal":
            unp_post.append(rec)
        else:
            unp_exc.append(rec)

    print(
        f"Unpaired viral-clean v4.2 bg_nat (comp_sz<={args.max_comp_size}): "
        f"Post2021_Temporal={len(unp_post):,}, Excised_Domains={len(unp_exc):,}",
        flush=True,
    )

    fc_v4 = load_foldcomp_index_readonly()
    fc_v6 = _load_w7_v6_spans_readonly()
    w7_qc = json.loads(W7_QC_CACHE_JSON.read_text(encoding="utf-8")) if W7_QC_CACHE_JSON.is_file() else {}

    # Track 1A candidates: Foldcomp-indexed Excised_Domains (up to max_excised_afdb) + ALL Foldcomp Post2021_Temporal
    exc_in_fc = [x for x in unp_exc if x[2].acc in fc_v4 or x[2].acc in fc_v6]
    post_in_fc = [x for x in unp_post if x[2].acc in fc_v4 or x[2].acc in fc_v6]
    t1a_cands = stratified_shard_length_sample(exc_in_fc, limit=int(args.max_excised_afdb), seed=2026721) + post_in_fc
    afdb_entries, t1a_aids, t1a_stats = build_track1a_afdb(
        t1a_cands, fc_v4, fc_v6, w7_qc, out_dir,
        pdb_workers=int(args.pdb_workers), skip_fetch=bool(args.skip_fetch),
    )

    # Track 1B candidates: ESMFold GPU queue (Post2021_Temporal + non-Foldcomp Excised_Domains)
    exc_not_fc = [x for x in unp_exc if x[2].acc not in fc_v4 and x[2].acc not in fc_v6]
    esmfold_entries, t1b_aids = build_track1b_esmfold(
        unp_post, exc_not_fc, t1a_aids, w7_qc,
        max_post=int(args.max_post_esmfold), max_exc=int(args.max_excised_esmfold),
        out_dir=out_dir, seed=2026722,
    )

    # Track 1C: Component-safe homolog-conditioned clusters on remaining disjoint unpaired targets
    used_t1 = t1a_aids | t1b_aids
    rem_for_hom = [x for x in (unp_post + unp_exc) if x[2].aux_id not in used_t1]
    hom_entries, t1c_stats = build_track1c_homologs(
        rem_for_hom, ds_v4, mmseqs_bin, out_dir,
        max_total_clusters=int(args.max_homolog_clusters), threads=int(args.threads), seed=2026725,
    )

    # Track 2: ZymCTRL short-tail + fresh-EC pools + v4.2 Q(L) PMFs
    t2_stats = build_track2_zymctrl(ds_v4, out_dir)

    # Write auxiliary Phase-2 filtering references:
    #   1) w72_target_nats.fasta (all Track 1A + 1B + 1C targets with stratum/acc/v4_idx/comp_id)
    #   2) w72_sibling_homologs_ref.fasta.gz (all Track 1 prompt/sibling sequences for <0.90 near-nat)
    #   3) w72_v4_active_comps.fasta.gz (all 104,474 active v4.2 seqs tagged with comp_id for zero-bridging)
    all_t1_map: Dict[str, Dict[str, object]] = {}
    for e in afdb_entries + esmfold_entries + hom_entries:
        all_t1_map[str(e["aux_id"])] = e

    t_nat_fa = out_dir / "w72_target_nats.fasta"
    with t_nat_fa.open("w", encoding="utf-8", newline="\n") as fh:
        for aid in sorted(all_t1_map.keys()):
            e = all_t1_map[aid]
            v4i = int(e["v4_idx"])
            cid = int(ds_v4.component_ids[v4i])
            w_tag = ds_v4.waves[v4i]
            fh.write(
                f">{aid} stratum={e['stratum']} acc={e['acc']} v4_idx={v4i} "
                f"comp_id={cid} wave={w_tag}\n{e['nat_seq']}\n"
            )

    sib_ref_gz = out_dir / "w72_sibling_homologs_ref.fasta.gz"
    seen_ref: Set[str] = set()
    n_sib_ref = 0
    with gzip.open(sib_ref_gz, "wt", encoding="utf-8", newline="\n") as gfh:
        for aid, e in sorted(all_t1_map.items()):
            ns = str(e["nat_seq"])
            if ns not in seen_ref:
                seen_ref.add(ns)
                n_sib_ref += 1
                gfh.write(f">w72_tgt_{aid} stratum={e['stratum']}\n{ns}\n")
            for si, hs in enumerate(e.get("homologs", []), 1):
                s = str(hs)
                if s not in seen_ref:
                    seen_ref.add(s)
                    n_sib_ref += 1
                    gfh.write(f">w72_sib_{aid}_{si} stratum={e['stratum']}\n{s}\n")

    v4_comps_gz = out_dir / "w72_v4_active_comps.fasta.gz"
    with gzip.open(v4_comps_gz, "wt", encoding="utf-8", newline="\n") as gfh:
        for i, s in enumerate(ds_v4.all_seqs):
            gfh.write(f">v4_{i}_c{int(ds_v4.component_ids[i])}\n{s}\n")

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v4_version": ds_v4.metadata.get("version"),
        "track1a_afdb": t1a_stats,
        "track1b_esmfold": {
            "total_candidates": len(esmfold_entries),
            "by_stratum": dict(Counter(str(e["stratum"]) for e in esmfold_entries)),
        },
        "track1c_homologs": t1c_stats,
        "track2_zymctrl": t2_stats,
        "aux_refs": {
            "target_nats": len(all_t1_map),
            "sibling_ref_seqs": n_sib_ref,
            "v4_active_seqs": len(ds_v4.all_seqs),
        },
    }
    (out_dir / "w72_inputs_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    readme_lines = [
        "# Wave 7.2 Targeted Generation Inputs (`round2/inputs_cache/wave72/`)",
        "",
        "Built reproducibly from active, viral-clean `v4.2` unpaired `bg_nat` targets (`component_size <= 3`)",
        "plus fresh/unused short-enzyme ZymCTRL ECs and `v4.2` stratum-balanced `Q(L)` PMFs.",
        "",
        "## Provenance & Regeneration",
        "```bash",
        "/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/build_wave72_inputs.py --threads 8",
        "```",
        "",
        "## Summary",
        f"- **Track 1A (AFDB/Foldcomp PDBs):** `{t1a_stats['total_ready']:,}` valid structures (`{t1a_stats['by_stratum']}`) packed in `w72_afdb_pdbs.tar.gz`",
        f"- **Track 1B (ESMFold GPU Queue):** `{len(esmfold_entries):,}` candidates (`{dict(Counter(str(e['stratum']) for e in esmfold_entries))}`)",
        f"- **Track 1C (Component-Safe Homolog Clusters):** `{t1c_stats['total_clusters']:,}` clusters (`{t1c_stats.get('by_stratum', {})}`) across `poet2_homolog`, `dayhoff_3b_homolog`, `protmamba_qlfix`",
        f"- **Track 2 (ZymCTRL Short-Tail + Fresh ECs):** `zymctrl_base={t2_stats['zymctrl_base_ecs']:,}` (`<200aa={t2_stats['zymctrl_base_lt200']}`), `zymctrl_fulldist={t2_stats['zymctrl_fulldist_ecs']:,}` (`<200aa={t2_stats['zymctrl_fulldist_lt200']}`)",
        "- **Track 3 (DPLM-2 Diversity):** On-policy `dplm2_650m_uncond` (1,200) + `dplm2_650m_uncond_soft` (1,200) drawn from `v42_nat_ql_pmf.json`",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    print(f"\n[DONE] Wave-7.2 inputs built in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
