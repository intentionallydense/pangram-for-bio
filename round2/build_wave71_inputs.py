#!/usr/bin/env python3
"""Build strictly eval-disjoint (<25%-ID) Wave-7.1 backfill conditioning inputs in round2/inputs_cache/wave71/.

Non-destructive: NEVER modifies `round2/inputs_cache/wave7/` or `sequences_wave7_filtered/`.

Tracks built
------------
1. Track 1A — Free AFDB Structure Pool (`afdb_ready_w71.json` + `w71_afdb_pdbs.tar.gz`):
   - Remaining unpaired `0:1` `AuxNatV26` targets with Wave-7 QC `valid == True` (`~647`; reuses
     already-validated PDBs from `round2/inputs_cache/wave7/pdbs/` or `w7_pdbs.tar.gz`).
   - PLUS remaining unpaired `AuxNatV26` targets with `qc_reason == "terminal_disorder"` and
     `mean_plddt >= 70.0` (`~360`; re-fetched & slice-validated via Foldcomp S3 / AFDB v6 / AFDB REST
     with `plddt_term_bypass=70.0`).
   - Packed into `w71_afdb_pdbs.tar.gz` (archive members `pdbs/<aux_id>.pdb`).

2. Track 1B — ESMFold Candidate Queue (`esmfold_candidates_w71.json`):
   - Remaining unpaired `not_in_afdb` targets matching the length-debiasing filter:
     - `DarkMatter_Metagenomic` with `len < 250`
     - ALL `Post2021_Temporal` `not_in_afdb`
     - `Excised_Domains` `not_in_afdb` with `len >= 250`

3. Track 2 — Long `n_ctx>=2` ProtMamba Pool (`clusters_protmamba_w71_{a,b}.json`,
   `w71_protmamba_nat_targets.fasta`, `w71_sibling_homologs_ref.fasta.gz`):
   - Remaining unpaired `AuxNatV26` targets with `n_siblings >= 1` and `len >= 220` that are strictly
     disjoint from Track 1A & Track 1B (siblings reused from Wave-7 cluster JSONs).
   - Supplemented with net-new strictly `<25%-ID` eval-disjoint long (`240–500 aa`), multi-homolog
     (`n_ctx >= 3`, i.e., `>=2` diverse siblings) clusters (`W71U50_*`) recruited from local
     `round2/.natural_build/` FASTAs with zero overlap against `nat12k`, `viral`,
     `w55_holdout_clean_lt25`, active Part-B, `natural_matched_family_v3.fasta`, `AuxNatV26`, or
     Waves 1–7 prompts/synthetics.
   - Split length-balanced across `clusters_protmamba_w71_a.json` and `clusters_protmamba_w71_b.json`.

4. Track 3 — ZymCTRL Disjoint EC Exclusions (`exclude_zymctrl_ecs_w71.txt`):
   - Union of `wave6/exclude_zymctrl_ecs_w6.txt` and all ECs found in existing ZymCTRL FASTAs.

5. Non-destructive Wave-7 ProtMamba Q(L) Manifest (`round2/w7_protmamba_ql_keep_manifest.tsv`):
   - Keeps 100% of `n_ctx >= 2` seqs (`1,061`) and 100% of `n_ctx == 1` with `syn_len >= 150` (`380`),
     plus a deterministic length-stratified subset of `<150 aa` `n_ctx == 1` seqs so the kept W7
     subset + expected ~700–800 W7.1 long ProtMamba pairs hits Q(L) (`~235–245 aa`, target `239 aa`).

6. Independent Post-Write MMseqs2 Verification (`-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 5000`,
   bidirectional) against `nat12k`, `viral`, `w55_holdout_clean_lt25`, and active Part-B.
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

ROUND2_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND2_DIR.parent
NAT_BUILD_DIR = ROUND2_DIR / ".natural_build"
INPUTS_CACHE_DIR = ROUND2_DIR / "inputs_cache"
WAVE5_DIR = INPUTS_CACHE_DIR / "wave5"
WAVE55_DIR = INPUTS_CACHE_DIR / "wave55"
WAVE6_DIR = INPUTS_CACHE_DIR / "wave6"
WAVE7_DIR = INPUTS_CACHE_DIR / "wave7"
WAVE71_DIR = INPUTS_CACHE_DIR / "wave71"
W7_FILTERED_DIR = REPO_ROOT / "sequences_wave7_filtered"

sys.path.insert(0, str(ROUND2_DIR))
from build_wave7_matched_nat_inputs import (  # noqa: E402
    AUX26_EXCL_TSV,
    AUX26_FASTA,
    MATCHED_V27_FASTA,
    MATCHED_V3_FASTA,
    NAT12K_FASTA,
    PART_B_SYN_DIRS,
    STRATA_ORDER,
    VIRAL_KEYWORDS,
    VIRAL_REF_FASTA,
    W55_HOLDOUT_FASTA,
    AuxTarget,
    collect_unique_seqs_from_dirs,
    fetch_and_extract_afdb_rest_pdb,
    fetch_and_extract_foldcomp_pdb,
    find_mmseqs_binary,
    load_aux_v26_targets,
    load_foldcomp_index_readonly,
    run_mmseqs_bidirectional_max,
    run_mmseqs_search,
    select_diverse_siblings,
    seq_sha256,
    write_fasta,
)
from common import CANONICAL_AA, MAX_LEN, MIN_LEN, is_valid_synthetic_seq, parse_fasta  # noqa: E402

MANIFEST_JSON = INPUTS_CACHE_DIR / "manifest.json"
PROTMAMBA_JSON = INPUTS_CACHE_DIR / "protmamba_clusters.json"
PG2_FULLDIST_FASTA = ROUND2_DIR / "sequences_pilot" / "pg2_fulldist.fasta"
W7_PROTMAMBA_FASTA = W7_FILTERED_DIR / "w7_protmamba_qlfix.fasta"
W7_MATCHED_PAIRS_TSV = W7_FILTERED_DIR / "w7_matched_pairs.tsv"
W7_MANIFEST_TSV = WAVE7_DIR / "w7_target_manifest.tsv"
W7_QC_CACHE_JSON = WAVE7_DIR / ".afdb_qc_cache_w7.json"
W7_V6_SPANS_JSON = WAVE7_DIR / ".afdb_uniprot_v6_spans.json"
W7_PROTMAMBA_QL_MANIFEST_TSV = ROUND2_DIR / "w7_protmamba_ql_keep_manifest.tsv"

# Local clean source FASTAs for Track 2 net-new long (240-500 aa, n_ctx>=3) ProtMamba clusters
NETNEW_SOURCE_FASTAS: Dict[str, Tuple[Path, ...]] = {
    "Pre2021_InDist": (
        NAT_BUILD_DIR / "sprot_nonviral_50_500.fasta",
        NAT_BUILD_DIR / "uniprot_pre2021_sprot_uniref50_homologs_v26.fasta",
        NAT_BUILD_DIR / "uniprot_pre2021_sprot_uniref50_homologs_b2_v26.fasta",
    ),
    "Post2021_Temporal": (
        NAT_BUILD_DIR / "uniprot_post2021_temporal_raw_anystart_v2.fasta",
        NAT_BUILD_DIR / "uniprot_post2021_uniref50_homologs_v26.fasta",
        NAT_BUILD_DIR / "uniprot_post2021_uniref50_homologs_b2_v26.fasta",
    ),
    "DarkMatter_Metagenomic": (
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_trembl_250_500_v26.fasta",
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_bac_250_500_v26.fasta",
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_euk_250_500_v26.fasta",
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_arc_250_500_v26.fasta",
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_long250_500_v26.fasta",
        NAT_BUILD_DIR / "uniprot_dark_matter_post2022_raw_anystart_v2.fasta",
    ),
}

# Target source split for net-new long ProtMamba clusters (gracefully backfilled if any stratum runs short)
NETNEW_STRATA_SHARES: Dict[str, float] = {
    "Pre2021_InDist": 0.45,
    "Post2021_Temporal": 0.35,
    "DarkMatter_Metagenomic": 0.20,
}

ALL_ZYMCTRL_DIRS: Tuple[Path, ...] = (
    REPO_ROOT / "sequences",
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4",
    REPO_ROOT / "sequences_wave4_filtered",
    REPO_ROOT / "sequences_wave5",
    REPO_ROOT / "sequences_wave5_filtered",
    REPO_ROOT / "sequences_wave55",
    REPO_ROOT / "sequences_wave55_filtered",
    REPO_ROOT / "sequences_wave6_filtered",
    REPO_ROOT / "sequences_wave7_filtered",
)


def _extract_acc_from_hdr(hdr: str) -> str:
    tok0 = hdr.split()[0] if hdr.split() else ""
    if "|" in tok0 and len(tok0.split("|")) >= 2 and tok0.split("|")[1]:
        return tok0.split("|")[1]
    m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
    if m_acc:
        return m_acc.group(1).split("-")[0]
    return tok0


def collect_active_part_b_recs() -> List[Tuple[str, str]]:
    """Collect unique active Part-B benchmark synthetics including `round2/sequences_pilot/pg2_fulldist.fasta`."""
    recs = collect_unique_seqs_from_dirs(PART_B_SYN_DIRS)
    seen = {s for _, s in recs}
    idx = len(recs)
    if PG2_FULLDIST_FASTA.is_file():
        for _, seq in parse_fasta(PG2_FULLDIST_FASTA):
            s = seq.strip().upper()
            if len(s) >= 20 and s not in seen:
                seen.add(s)
                idx += 1
                recs.append((f"S{idx}_pg2_fulldist", s))
    return recs


def _load_w7_pdb_from_disk_or_tar(
    aux_id: str,
    dest_pdb: Path,
    w7_pdbs_dir: Path,
    tar_obj: Optional[tarfile.TarFile],
    tar_members: Dict[str, tarfile.TarInfo],
) -> bool:
    src_p = w7_pdbs_dir / f"{aux_id}.pdb"
    dest_pdb.parent.mkdir(parents=True, exist_ok=True)
    if src_p.is_file() and src_p.stat().st_size > 200:
        shutil.copy2(src_p, dest_pdb)
        return True
    if tar_obj is not None:
        m = tar_members.get(f"pdbs/{aux_id}.pdb") or tar_members.get(f"{aux_id}.pdb")
        if m is not None:
            fobj = tar_obj.extractfile(m)
            if fobj is not None:
                data = fobj.read()
                if len(data) > 200:
                    tmp_p = dest_pdb.with_suffix(f".pdb.{os.getpid()}.tmp")
                    tmp_p.write_bytes(data)
                    tmp_p.replace(dest_pdb)
                    return True
    return False


def _load_w7_v6_spans_readonly() -> Dict[str, Tuple[int, int]]:
    if not W7_V6_SPANS_JSON.is_file():
        return {}
    obj = json.loads(W7_V6_SPANS_JSON.read_text(encoding="utf-8"))
    out: Dict[str, Tuple[int, int]] = {}
    for k, v in obj.get("spans", {}).items():
        if isinstance(v, list) and len(v) == 2:
            out[str(k)] = (int(v[0]), int(v[1]))
    return out


def build_track1a_afdb(
    rem_targets: Sequence[AuxTarget],
    w7_qc_cache: Dict[str, Dict[str, object]],
    out_dir: Path,
    pdb_workers: int = 24,
    skip_fetch: bool = False,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Build Track 1A: 647 reused `ok` AFDB PDBs + ~360 `terminal_disorder` (pLDDT>=70) re-fetched PDBs."""
    t0 = time.time()
    pdbs_out_dir = out_dir / "pdbs"
    pdbs_out_dir.mkdir(parents=True, exist_ok=True)
    local_qc_path = out_dir / ".afdb_qc_cache_w71.json"
    local_qc: Dict[str, Dict[str, object]] = {}
    if local_qc_path.is_file():
        try:
            local_qc = json.loads(local_qc_path.read_text(encoding="utf-8"))
        except Exception:
            local_qc = {}

    w7_pdbs_dir = WAVE7_DIR / "pdbs"
    w7_tar_path = WAVE7_DIR / "w7_pdbs.tar.gz"
    tar_obj: Optional[tarfile.TarFile] = None
    tar_members: Dict[str, tarfile.TarInfo] = {}

    ok_targets: List[Tuple[AuxTarget, Dict[str, object]]] = []
    td70_targets: List[Tuple[AuxTarget, Dict[str, object]]] = []

    for t in rem_targets:
        c = w7_qc_cache.get(t.aux_id)
        if not c:
            continue
        if c.get("valid"):
            ok_targets.append((t, c))
        elif c.get("reason") == "terminal_disorder" and float(c.get("mean_plddt", 0.0)) >= 70.0:
            td70_targets.append((t, c))

    print(
        f"[track1a] Identified {len(ok_targets):,} `ok` + {len(td70_targets):,} `terminal_disorder` (pLDDT>=70.0) "
        f"= {len(ok_targets) + len(td70_targets):,} Track 1A AFDB targets."
    )

    ready_meta: Dict[str, Dict[str, object]] = {}
    reused_ok = 0
    missing_ok = 0
    for t, c in ok_targets:
        dst = pdbs_out_dir / f"{t.aux_id}.pdb"
        if dst.is_file() and dst.stat().st_size > 200:
            ready_meta[t.aux_id] = c
            reused_ok += 1
            continue
        if not (w7_pdbs_dir / f"{t.aux_id}.pdb").is_file() and tar_obj is None and w7_tar_path.is_file():
            tar_obj = tarfile.open(w7_tar_path, "r:gz")
            tar_members = {m.name: m for m in tar_obj.getmembers() if m.isfile()}
        if _load_w7_pdb_from_disk_or_tar(t.aux_id, dst, w7_pdbs_dir, tar_obj, tar_members):
            ready_meta[t.aux_id] = c
            reused_ok += 1
        else:
            missing_ok += 1
    if tar_obj is not None:
        tar_obj.close()
    if missing_ok:
        raise RuntimeError(f"Track 1A: {missing_ok} `ok` PDBs missing from wave7/pdbs and w7_pdbs.tar.gz!")
    print(f"  [track1a] Reused {reused_ok:,}/{len(ok_targets):,} already-validated Wave-7 AFDB PDBs.")

    # Re-fetch & slice-validate `terminal_disorder` (pLDDT >= 70.0) with `plddt_term_bypass=70.0`
    fc_v4_spans = load_foldcomp_index_readonly()
    fc_v6_spans = _load_w7_v6_spans_readonly()

    to_fetch: List[Tuple[AuxTarget, Dict[str, object], Path]] = []
    td70_cached_hit = 0
    for t, prev_c in td70_targets:
        dst = pdbs_out_dir / f"{t.aux_id}.pdb"
        lc = local_qc.get(t.aux_id)
        if lc is not None and lc.get("valid") and dst.is_file() and dst.stat().st_size > 200:
            ready_meta[t.aux_id] = lc
            td70_cached_hit += 1
        else:
            to_fetch.append((t, prev_c, dst))

    def _fetch_one_td70(t: AuxTarget, prev_c: Dict[str, object], dst: Path) -> Optional[Dict[str, object]]:
        prev_src = str(prev_c.get("pdb_src", ""))
        # 1. Try previous source first for fast hit
        if prev_src == "foldcomp" and t.acc in fc_v4_spans:
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v4_spans[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_swissprot_v4", src_tag="foldcomp",
            )
            if meta is not None and meta.get("valid"):
                return meta
        if prev_src == "foldcomp_v6" and t.acc in fc_v6_spans:
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v6_spans[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_uniprot_v6", src_tag="foldcomp_v6",
            )
            if meta is not None and meta.get("valid"):
                return meta
        # 2. Try whichever Foldcomp index has acc
        if t.acc in fc_v4_spans and prev_src != "foldcomp":
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v4_spans[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_swissprot_v4", src_tag="foldcomp",
            )
            if meta is not None and meta.get("valid"):
                return meta
        if t.acc in fc_v6_spans and prev_src != "foldcomp_v6":
            meta = fetch_and_extract_foldcomp_pdb(
                t, fc_v6_spans[t.acc], dst,
                min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
                s3_key="/foldcomp/afdb_uniprot_v6", src_tag="foldcomp_v6",
            )
            if meta is not None and meta.get("valid"):
                return meta
        # 3. Fallback to AFDB REST v6/v4
        return fetch_and_extract_afdb_rest_pdb(
            t, dst, min_mean_plddt=70.0, max_term_disorder=0.50, plddt_term_bypass=70.0,
        )

    td70_fetched_ok = 0
    td70_failed: List[Tuple[str, str]] = []
    if to_fetch and not skip_fetch:
        print(
            f"  [track1a] Re-fetching {len(to_fetch):,} `terminal_disorder` (pLDDT>=70.0) PDBs "
            f"(cached={td70_cached_hit:,}, workers={pdb_workers})..."
        )
        pending_f = list(to_fetch)
        for attempt_round in range(2):
            if not pending_f:
                break
            next_retry: List[Tuple[AuxTarget, Dict[str, object], Path]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(pdb_workers))) as ex:
                fut_map = {ex.submit(_fetch_one_td70, t, pc, dst): (t, pc, dst) for t, pc, dst in pending_f}
                for fut in concurrent.futures.as_completed(fut_map):
                    t, pc, dst = fut_map[fut]
                    try:
                        meta = fut.result()
                    except Exception as exc:
                        meta = {"valid": False, "reason": f"exc:{type(exc).__name__}"}
                    if meta is not None and meta.get("valid") and dst.is_file() and dst.stat().st_size > 200:
                        local_qc[t.aux_id] = meta
                        ready_meta[t.aux_id] = meta
                        td70_fetched_ok += 1
                    else:
                        if attempt_round == 0:
                            next_retry.append((t, pc, dst))
                        else:
                            reason = str(meta.get("reason", "none")) if meta else "transient_none"
                            td70_failed.append((t.aux_id, reason))
                            if meta is not None:
                                local_qc[t.aux_id] = meta
            pending_f = next_retry
            if pending_f:
                print(f"  [track1a] Retrying {len(pending_f)} failed td70 fetches...")
                time.sleep(2.0)

        tmp_q = local_qc_path.with_suffix(".json.tmp")
        tmp_q.write_text(json.dumps(local_qc), encoding="utf-8")
        tmp_q.replace(local_qc_path)
        print(
            f"  [track1a] Re-fetched td70 PDBs: {td70_fetched_ok + td70_cached_hit:,}/{len(td70_targets):,} valid "
            f"(failed={len(td70_failed)}, {time.time() - t0:.1f}s)"
        )
        if td70_failed:
            print(f"  [track1a] WARN td70 failures: {td70_failed[:10]}")

    # Build deterministic afdb_ready_w71.json records + pack tarball
    target_by_id = {t.aux_id: t for t in rem_targets}
    afdb_entries: List[Dict[str, object]] = []
    pdb_files_to_pack: List[Path] = []
    for aid in sorted(ready_meta.keys(), key=lambda a: (target_by_id[a].stratum, len(target_by_id[a].seq), a)):
        t = target_by_id[aid]
        meta = ready_meta[aid]
        pdb_rel = f"pdbs/{t.aux_id}.pdb"
        pdb_abs = out_dir / pdb_rel
        if not pdb_abs.is_file() or pdb_abs.stat().st_size <= 200:
            raise FileNotFoundError(f"Expected Track 1A PDB missing: {pdb_abs}")
        pdb_files_to_pack.append(pdb_abs)
        afdb_entries.append(
            {
                "aux_id": t.aux_id,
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

    afdb_json_path = out_dir / "afdb_ready_w71.json"
    afdb_json_path.write_text(json.dumps(afdb_entries), encoding="utf-8")

    tar_out_path = out_dir / "w71_afdb_pdbs.tar.gz"
    tmp_tar = tar_out_path.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for p_abs in sorted(set(pdb_files_to_pack)):
            tf.add(p_abs, arcname=f"pdbs/{p_abs.name}")
    tmp_tar.replace(tar_out_path)
    print(
        f"[track1a] Wrote {len(afdb_entries):,} entries -> {afdb_json_path.name} and packed "
        f"{len(set(pdb_files_to_pack)):,} PDBs -> {tar_out_path.name} ({tar_out_path.stat().st_size / 1e6:.2f} MB)"
    )
    stats = {
        "ok_reused": reused_ok,
        "td70_eligible": len(td70_targets),
        "td70_valid": td70_fetched_ok + td70_cached_hit,
        "td70_failed": len(td70_failed),
        "total_ready": len(afdb_entries),
    }
    return afdb_entries, stats


def build_track1b_esmfold(
    rem_targets: Sequence[AuxTarget],
    w7_qc_cache: Dict[str, Dict[str, object]],
    out_dir: Path,
) -> List[Dict[str, object]]:
    """Build Track 1B: ESMFold candidate queue for length-debiased `not_in_afdb` targets."""
    selected: List[AuxTarget] = []
    for t in rem_targets:
        c = w7_qc_cache.get(t.aux_id)
        if not c or c.get("valid") or c.get("reason") != "not_in_afdb":
            continue
        L = len(t.seq)
        if (
            (t.stratum == "DarkMatter_Metagenomic" and L < 250)
            or (t.stratum == "Post2021_Temporal")
            or (t.stratum == "Excised_Domains" and L >= 250)
        ):
            selected.append(t)

    selected.sort(key=lambda t: (t.stratum, len(t.seq), t.aux_id))
    entries: List[Dict[str, object]] = [
        {
            "aux_id": t.aux_id,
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
        for t in selected
    ]
    out_p = out_dir / "esmfold_candidates_w71.json"
    out_p.write_text(json.dumps(entries), encoding="utf-8")
    st_c = Counter(t.stratum for t in selected)
    med_l = statistics.median([len(t.seq) for t in selected]) if selected else 0.0
    print(f"[track1b] Wrote {len(entries):,} ESMFold candidates (med_len={med_l:.1f}, strata={dict(st_c)}) -> {out_p.name}")
    return entries


def _collect_all_prior_prompt_and_syn_exclusions() -> Tuple[Set[str], Set[str], List[Tuple[str, str]]]:
    """Collect accessions, exact sequences, and a unique FASTA record list for all prior
    Waves 1–7 prompts, synthetics, `natural_matched_family_v3/v27`, and `AuxNatV26`.
    """
    excl_accs: Set[str] = set()
    excl_seqs: Set[str] = set()
    ref_recs: List[Tuple[str, str]] = []
    seen_ref: Set[str] = set()

    def _add_seq(seq: str, tag: str) -> None:
        s = seq.strip().upper()
        if len(s) >= 20:
            excl_seqs.add(s)
            if s not in seen_ref:
                seen_ref.add(s)
                ref_recs.append((f"{tag}_{len(ref_recs) + 1}", s))

    def _ingest_fasta(fp: Path, tag: str) -> None:
        if not fp.is_file():
            return
        for hdr, seq in parse_fasta(fp):
            acc = _extract_acc_from_hdr(hdr)
            if acc:
                excl_accs.add(acc)
            _add_seq(seq, tag)

    for fp, tag in (
        (NAT12K_FASTA, "nat12k"),
        (VIRAL_REF_FASTA, "viral"),
        (W55_HOLDOUT_FASTA, "w55h"),
        (MATCHED_V3_FASTA, "mv3"),
        (MATCHED_V27_FASTA, "mv27"),
        (AUX26_FASTA, "aux26"),
        (PG2_FULLDIST_FASTA, "pg2f"),
    ):
        _ingest_fasta(fp, tag)

    # All prior synthetic FASTAs across Waves 1-7
    for fdir in (
        *PART_B_SYN_DIRS,
        REPO_ROOT / "sequences_wave55_filtered",
        REPO_ROOT / "sequences_wave6_filtered",
        W7_FILTERED_DIR,
    ):
        if not fdir.is_dir():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            _ingest_fasta(fp, f"syn_{fp.stem[:10]}")

    # All prior conditioning JSONs (Waves 1-7)
    if MANIFEST_JSON.is_file():
        m_obj = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        for pool in m_obj.get("afdb_pools", {}).values():
            for e in pool:
                if e.get("acc"):
                    excl_accs.add(str(e["acc"]))
                if e.get("native_seq"):
                    _add_seq(str(e["native_seq"]), "m_afdb")

    if PROTMAMBA_JSON.is_file():
        for e in json.loads(PROTMAMBA_JSON.read_text(encoding="utf-8")):
            if e.get("cluster_id"):
                excl_accs.add(str(e["cluster_id"]))
            for hs in e.get("homologs", []):
                _add_seq(str(hs), "w4_pm")

    for wdir, tag in ((WAVE5_DIR, "w5p"), (WAVE55_DIR, "w55p"), (WAVE6_DIR, "w6p"), (WAVE7_DIR, "w7p")):
        if not wdir.is_dir():
            continue
        for jp in sorted(wdir.glob("*.json")):
            if jp.name.startswith("."):
                continue
            for e in json.loads(jp.read_text(encoding="utf-8")):
                for k in ("acc", "cluster_id", "aux_id"):
                    if e.get(k):
                        excl_accs.add(str(e[k]))
                for k in ("nat_seq", "native_seq"):
                    if e.get(k):
                        _add_seq(str(e[k]), tag)
                for hs in e.get("homologs", []):
                    _add_seq(str(hs), tag)

    return excl_accs, excl_seqs, ref_recs


def _cluster_local_long_source(
    fasta_paths: Sequence[Path],
    stratum: str,
    excl_accs: Set[str],
    excl_seqs: Set[str],
    mmseqs_bin: Path,
    threads: int,
    preferred_accs: Optional[Set[str]] = None,
    min_member_len: int = 220,
    min_target_len: int = 240,
    max_candidates: int = 1200,
    seed: int = 2026711,
) -> List[Tuple[str, str, str, List[str]]]:
    """Cluster local non-viral `220-500 aa` sequences at 30%-ID (`-c 0.80`) and return up to
    `max_candidates` `(stratum, rep_acc, target_seq, diverse_siblings)` tuples where
    `min_target_len <= len(target_seq) <= MAX_LEN` and `len(diverse_siblings) >= 2`.
    """
    present = [p for p in fasta_paths if p.is_file() and p.stat().st_size > 0]
    if not present:
        return []

    seqs_map: Dict[str, str] = {}
    seen_s: Set[str] = set(excl_seqs)
    for fp in present:
        for hdr, raw_s in parse_fasta(fp):
            h_low = hdr.lower()
            if "(fragment)" in h_low or "(fragments)" in h_low or any(vk in h_low for vk in VIRAL_KEYWORDS):
                continue
            acc = _extract_acc_from_hdr(hdr)
            if not acc or acc in excl_accs or acc in seqs_map:
                continue
            s = raw_s.strip().upper()
            if not (min_member_len <= len(s) <= MAX_LEN) or s in seen_s:
                continue
            if not is_valid_synthetic_seq(s):
                continue
            seen_s.add(s)
            seqs_map[acc] = s

    if len(seqs_map) < 3:
        return []

    with tempfile.TemporaryDirectory(prefix=f"w71_clu_{stratum}_") as td_s:
        td = Path(td_s)
        in_fa = td / "in.fa"
        clu_pre = td / "clu"
        scr = td / "scr"
        write_fasta(in_fa, seqs_map.items())
        subprocess.run(
            [
                str(mmseqs_bin),
                "easy-cluster",
                str(in_fa),
                str(clu_pre),
                str(scr),
                "--min-seq-id",
                "0.30",
                "-c",
                "0.80",
                "--cov-mode",
                "0",
                "--threads",
                str(max(1, int(threads))),
                "-v",
                "0",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        clusters: Dict[str, List[str]] = defaultdict(list)
        with open(f"{clu_pre}_cluster.tsv", "r", encoding="utf-8") as cfh:
            for line in cfh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    clusters[parts[0]].append(parts[1])

    rng = random.Random(seed)
    raw_cands: List[Tuple[str, str, str, List[str]]] = []
    for rep, mems in clusters.items():
        if len(mems) < 3 or rep not in seqs_map:
            continue
        t_seq = seqs_map[rep]
        if not (min_target_len <= len(t_seq) <= MAX_LEN):
            continue
        # Other cluster members are guaranteed >=30%-ID, >=80% cov to `rep` by easy-cluster.
        # Subsample large clusters to <=32 candidate siblings before O(M^2) k-mer Jaccard diversity selection.
        other_mems = [m for m in mems if m != rep and m in seqs_map and seqs_map[m] != t_seq]
        if len(other_mems) > 32:
            rng.shuffle(other_mems)
            other_mems = other_mems[:32]
        cand_sibs = [(0.50, seqs_map[m]) for m in other_mems]
        picked = select_diverse_siblings(t_seq, cand_sibs, max_siblings=6)
        if len(picked) >= 2:
            raw_cands.append((stratum, rep, t_seq, picked))

    rng.shuffle(raw_cands)
    # Prioritize pre-cleaned reps when provided, and downsample length-stratified across 240-500 aa
    if preferred_accs:
        pref_c = [x for x in raw_cands if x[1] in preferred_accs]
        other_c = [x for x in raw_cands if x[1] not in preferred_accs]
        if len(pref_c) >= max_candidates:
            raw_cands = pref_c
        else:
            raw_cands = pref_c + other_c[: max(0, max_candidates - len(pref_c))]
    if len(raw_cands) > max_candidates:
        raw_cands.sort(key=lambda x: (len(x[2]), rng.random()))
        step = len(raw_cands) / max_candidates
        raw_cands = [raw_cands[min(len(raw_cands) - 1, int(i * step))] for i in range(max_candidates)]

    print(
        f"  [netnew-{stratum}] {len(seqs_map):,} long seqs -> {len(clusters):,} clusters -> "
        f"{len(raw_cands):,} candidate long >=3-member clusters (target 240-500 aa)."
    )
    return raw_cands


def build_track2_protmamba(
    rem_targets: Sequence[AuxTarget],
    t1a_ids: Set[str],
    t1b_ids: Set[str],
    t1_all_entries: Sequence[Dict[str, object]],
    part_b_fa: Path,
    mmseqs_bin: Path,
    out_dir: Path,
    target_total: int = 1000,
    threads: int = 16,
    seed: int = 2026711,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Build Track 2 long `n_ctx>=2` ProtMamba pool:
    1) Disjoint unpaired `AuxNatV26` (`len >= 220`, `n_siblings >= 1`, not in Track 1A or Track 1B)
    2) Net-new `<25%-ID` eval-disjoint long (`240-500 aa`, `n_ctx >= 3`) clusters from `round2/.natural_build/`.
    """
    t0 = time.time()

    # Load verified clean Wave-7 sibling clusters (read-only)
    w7_cluster_by_aid: Dict[str, Dict[str, object]] = {}
    for jp in sorted(WAVE7_DIR.glob("clusters_*_w7_*.json")):
        for e in json.loads(jp.read_text(encoding="utf-8")):
            w7_cluster_by_aid[str(e["aux_id"])] = e

    # Part A: Remaining unpaired AuxNatV26 with n_siblings >= 1 and len >= 220
    aux_cand_507: List[AuxTarget] = []
    overlap_t1a_list: List[AuxTarget] = []
    overlap_t1b_list: List[AuxTarget] = []
    aux_disjoint: List[AuxTarget] = []

    for t in rem_targets:
        if len(t.seq) < 220:
            continue
        ce = w7_cluster_by_aid.get(t.aux_id)
        if ce is None or int(ce.get("n_siblings", 0)) < 1:
            continue
        aux_cand_507.append(t)
        if t.aux_id in t1a_ids:
            overlap_t1a_list.append(t)
        elif t.aux_id in t1b_ids:
            overlap_t1b_list.append(t)
        else:
            aux_disjoint.append(t)

    print(
        f"[track2-aux] Remaining unpaired AuxNatV26 (len>=220, n_siblings>=1): total={len(aux_cand_507):,} | "
        f"overlap_T1A={len(overlap_t1a_list):,}, overlap_T1B={len(overlap_t1b_list):,}, "
        f"strictly_disjoint={len(aux_disjoint):,}"
    )

    aux_entries: List[Dict[str, object]] = []
    aux_disjoint_seqs: Set[str] = set()
    for t in sorted(aux_disjoint, key=lambda x: (x.stratum, len(x.seq), x.aux_id)):
        ce = w7_cluster_by_aid[t.aux_id]
        raw_homs = [str(s) for s in ce.get("homologs", []) if str(s)]
        sibs = [s for s in raw_homs if s != t.seq]
        hom_list = sorted(list(dict.fromkeys(sibs)) + [t.seq], key=lambda s: (len(s), s))
        n_sibs = len(hom_list) - 1
        assert n_sibs >= 1
        aux_disjoint_seqs.update(hom_list)
        aux_entries.append(
            {
                "aux_id": t.aux_id,
                "cluster_id": t.aux_id,
                "stratum": t.stratum,
                "acc": t.acc,
                "nat_seq": t.seq,
                "nat_seq_sha256": t.seq_sha256,
                "length": len(t.seq),
                "target_len": len(t.seq),
                "span": t.span_str,
                "homologs": hom_list,
                "n_siblings": n_sibs,
                "nat_source": "aux_v26",
            }
        )

    netnew_need = max(0, int(target_total) - len(aux_entries))
    print(f"[track2-netnew] Recruiting {netnew_need:,} net-new long (240-500 aa, n_ctx>=3) clusters...")

    netnew_entries: List[Dict[str, object]] = []
    if netnew_need > 0:
        excl_accs, excl_seqs, prior_ref_recs = _collect_all_prior_prompt_and_syn_exclusions()
        print(
            f"  [track2-netnew] Exclusion surface: {len(excl_accs):,} accs, {len(excl_seqs):,} exact seqs, "
            f"{len(prior_ref_recs):,} unique prior/holdout/prompt/syn seqs."
        )

        # Load pre-cleaned rep sets when available so Pre2021/Post2021 sampling avoids known holdout superfamilies
        pref_by_stratum: Dict[str, Set[str]] = {}
        for st_k, glob_pat in (
            ("Pre2021_InDist", "clean_reps_Pre2021_InDist_*.fasta"),
            ("Post2021_Temporal", "clean_reps_Post2021_Temporal_NonViral_*.fasta"),
            ("DarkMatter_Metagenomic", "clean_reps_DarkMatter_Metagenomic_NonViral_*.fasta"),
        ):
            pset: Set[str] = set()
            for cfp in NAT_BUILD_DIR.glob(glob_pat):
                for hdr, _ in parse_fasta(cfp):
                    pset.add(_extract_acc_from_hdr(hdr))
            if pset:
                pref_by_stratum[st_k] = pset

        # Build candidate long >=3-member clusters from each clean local source
        all_raw_cands: List[Tuple[str, str, str, List[str]]] = []
        seen_c_accs: Set[str] = set(excl_accs)
        seen_c_seqs: Set[str] = set(excl_seqs) | set(aux_disjoint_seqs)

        cand_caps = {
            "Pre2021_InDist": 1200,
            "Post2021_Temporal": 1200,
            "DarkMatter_Metagenomic": 1600,
        }
        for idx_s, stratum in enumerate(("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic")):
            cands_s = _cluster_local_long_source(
                NETNEW_SOURCE_FASTAS[stratum],
                stratum=stratum,
                excl_accs=seen_c_accs,
                excl_seqs=seen_c_seqs,
                mmseqs_bin=mmseqs_bin,
                threads=threads,
                preferred_accs=pref_by_stratum.get(stratum),
                min_member_len=220,
                min_target_len=240,
                max_candidates=cand_caps[stratum],
                seed=seed + idx_s * 31,
            )
            for st, rep, t_seq, sibs in cands_s:
                seen_c_accs.add(rep)
                seen_c_seqs.add(t_seq)
                seen_c_seqs.update(sibs)
            all_raw_cands.extend(cands_s)

        print(f"  [track2-netnew] Total raw candidate clusters before MMseqs2 <25%-ID screen: {len(all_raw_cands):,}")

        # Bidirectional MMseqs2 (-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 5000) screen of EVERY
        # candidate target + sibling sequence against ALL holdout surfaces + prior prompts/synthetics
        with tempfile.TemporaryDirectory(prefix="w71_netnew_screen_") as td_s:
            td = Path(td_s)
            cand_fa = td / "cand_all.fa"
            qid_to_meta: Dict[str, Tuple[int, int]] = {}  # qid -> (cand_idx, member_idx: -1 for target else sib_i)
            cand_recs: List[Tuple[str, str]] = []
            for ci, (_, _, t_seq, sibs) in enumerate(all_raw_cands):
                qid_t = f"C{ci}_T"
                qid_to_meta[qid_t] = (ci, -1)
                cand_recs.append((qid_t, t_seq))
                for si, sseq in enumerate(sibs):
                    qid_s = f"C{ci}_S{si}"
                    qid_to_meta[qid_s] = (ci, si)
                    cand_recs.append((qid_s, sseq))
            write_fasta(cand_fa, cand_recs)

            # Exclude eval-holdout seqs already screened separately from prior_only_fa to avoid redundant searches
            eval_holdout_seqs: Set[str] = set()
            for h_fp in (NAT12K_FASTA, VIRAL_REF_FASTA, W55_HOLDOUT_FASTA, part_b_fa):
                for _, hs in parse_fasta(h_fp):
                    eval_holdout_seqs.add(hs.strip().upper())
            prior_dedup_recs = [(rid, s) for rid, s in prior_ref_recs if s not in eval_holdout_seqs]
            prior_only_fa = td / "prior_w1_w7_and_v3.fa"
            write_fasta(prior_only_fa, prior_dedup_recs)

            # Screen sequentially: bidirectional -s 7.5 against all 4 eval holdouts,
            # then forward -s 7.5 against prior training prompts/synthetics/v3/AuxNatV26.
            bad_qids: Set[str] = set()
            for lbl, ref_fa, is_bidir in (
                ("natural_strata_12k", NAT12K_FASTA, True),
                ("sprot_viral_holdout", VIRAL_REF_FASTA, True),
                ("w55_holdout_clean_lt25", W55_HOLDOUT_FASTA, True),
                ("part_b_synthetics", part_b_fa, True),
                ("prior_w1_w7_v3_aux26", prior_only_fa, False),
            ):
                # Also drop sibling queries whose target already failed (saves search time!)
                dead_cis = {ci for ci in range(len(all_raw_cands)) if f"C{ci}_T" in bad_qids}
                rem_recs = [
                    (qid, s)
                    for qid, s in cand_recs
                    if qid not in bad_qids and qid_to_meta[qid][0] not in dead_cis
                ]
                if not rem_recs:
                    break
                rem_fa = td / f"rem_{lbl}.fa"
                write_fasta(rem_fa, rem_recs)
                if is_bidir:
                    hits = run_mmseqs_bidirectional_max(
                        mmseqs_bin,
                        rem_fa,
                        ref_fa,
                        min_seq_id=0.25,
                        evalue=1e-2,
                        max_seqs=5000,
                        threads=threads,
                    )
                else:
                    hits = run_mmseqs_search(
                        mmseqs_bin,
                        rem_fa,
                        ref_fa,
                        min_seq_id=0.25,
                        evalue=1e-2,
                        max_seqs=5000,
                        threads=threads,
                    )
                bad_qids.update(hits.keys())
                print(
                    f"    [screen vs {lbl:24s}] searched {len(rem_recs):,} -> flagged {len(hits):,} seqs "
                    f"(cum_bad={len(bad_qids):,}/{len(cand_recs):,})"
                )

            # Reassemble clean clusters where target survived AND >=2 siblings survived
            surviving_cands: List[Tuple[str, str, str, List[str]]] = []
            for ci, (st, rep, t_seq, sibs) in enumerate(all_raw_cands):
                if f"C{ci}_T" in bad_qids:
                    continue
                clean_sibs = [sseq for si, sseq in enumerate(sibs) if f"C{ci}_S{si}" not in bad_qids]
                if len(clean_sibs) >= 2:
                    surviving_cands.append((st, rep, t_seq, clean_sibs))
            print(
                f"  [track2-netnew] Post-ref surviving >=3-member clusters: {len(surviving_cands):,} "
                f"({dict(Counter(x[0] for x in surviving_cands))})"
            )

            # Enforce pairwise <25%-ID disjointness among surviving net-new clusters
            # AND vs Track 2 AuxNatV26 + Track 1 targets
            if surviving_cands:
                self_fa = td / "surv_all.fa"
                self_recs: List[Tuple[str, str]] = []
                qid_to_ci: Dict[str, int] = {}
                for ci, (_, _, t_seq, sibs) in enumerate(surviving_cands):
                    for mi, s in enumerate([t_seq] + sibs):
                        qid = f"N{ci}_{mi}"
                        qid_to_ci[qid] = ci
                        self_recs.append((qid, s))
                write_fasta(self_fa, self_recs)

                # Check against existing Track 1 + Track 2 AuxNatV26 sequences
                t1_t2_aux_recs: List[Tuple[str, str]] = []
                seen_existing_w71: Set[str] = set()
                for e in t1_all_entries:
                    s = str(e["nat_seq"])
                    if s not in seen_existing_w71:
                        seen_existing_w71.add(s)
                        t1_t2_aux_recs.append((f"EX_{len(t1_t2_aux_recs)}", s))
                for e in aux_entries:
                    for s in e["homologs"]:
                        if s not in seen_existing_w71:
                            seen_existing_w71.add(s)
                            t1_t2_aux_recs.append((f"EX_{len(t1_t2_aux_recs)}", s))

                blocked_ci: Set[int] = set()
                if t1_t2_aux_recs:
                    ex_fa = td / "w71_existing.fa"
                    write_fasta(ex_fa, t1_t2_aux_recs)
                    ex_hits = run_mmseqs_bidirectional_max(
                        mmseqs_bin, self_fa, ex_fa, min_seq_id=0.25, evalue=1e-2, max_seqs=5000, threads=threads
                    )
                    for qid in ex_hits:
                        blocked_ci.add(qid_to_ci[qid])
                    print(f"  [track2-netnew] Dropped {len(blocked_ci):,} clusters hitting Track 1/2 AuxNatV26 >=25%-ID.")

                # Pairwise self-search across surviving net-new clusters
                self_tsv = td / "self_hits.tsv"
                self_scr = td / "self_scr"
                subprocess.run(
                    [
                        str(mmseqs_bin),
                        "easy-search",
                        str(self_fa),
                        str(self_fa),
                        str(self_tsv),
                        str(self_scr),
                        "-s", "7.5",
                        "-e", "1e-2",
                        "--min-seq-id", "0.25",
                        "--max-seqs", "1000",
                        "--format-output", "query,target,fident",
                        "--threads", str(max(1, int(threads))),
                        "-v", "0",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                adj: Dict[int, Set[int]] = defaultdict(set)
                if self_tsv.is_file():
                    with self_tsv.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            parts = line.rstrip("\n").split("\t")
                            if len(parts) < 3:
                                continue
                            ci_a = qid_to_ci.get(parts[0])
                            ci_b = qid_to_ci.get(parts[1])
                            if ci_a is None or ci_b is None or ci_a == ci_b:
                                continue
                            fid = float(parts[2])
                            if fid > 1.0:
                                fid /= 100.0
                            if fid >= 0.25:
                                adj[ci_a].add(ci_b)
                                adj[ci_b].add(ci_a)

                # Greedy independent set preferring larger clusters & balanced across strata
                rng_ind = random.Random(seed + 77)
                order = [ci for ci in range(len(surviving_cands)) if ci not in blocked_ci]
                rng_ind.shuffle(order)
                order.sort(key=lambda ci: min(6, len(surviving_cands[ci][3])), reverse=True)
                kept_cands_by_st: Dict[str, List[Tuple[str, str, str, List[str]]]] = defaultdict(list)
                for ci in order:
                    if ci in blocked_ci:
                        continue
                    kept_cands_by_st[surviving_cands[ci][0]].append(surviving_cands[ci])
                    blocked_ci.add(ci)
                    blocked_ci.update(adj.get(ci, ()))

                n_avail = sum(len(v) for v in kept_cands_by_st.values())
                print(
                    f"  [track2-netnew] Pairwise <25%-ID disjoint clean clusters available: {n_avail:,} "
                    f"({ {k: len(v) for k, v in kept_cands_by_st.items()} })"
                )

                # Allocate `netnew_need` across strata cleanly & length-stratified (240-500 aa)
                quotas: Dict[str, int] = {}
                for st, sh in NETNEW_STRATA_SHARES.items():
                    quotas[st] = min(len(kept_cands_by_st[st]), int(round(netnew_need * sh)))
                # Top up any shortfall from remaining strata
                rem_need = netnew_need - sum(quotas.values())
                while rem_need > 0:
                    progressed = False
                    for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"):
                        if rem_need > 0 and quotas[st] < len(kept_cands_by_st[st]):
                            quotas[st] += 1
                            rem_need -= 1
                            progressed = True
                    if not progressed:
                        break
                # Trim if rounding overshot
                while sum(quotas.values()) > netnew_need:
                    top_st = max(quotas.keys(), key=lambda s: quotas[s])
                    quotas[top_st] -= 1

                picked_netnew: List[Tuple[str, str, str, List[str]]] = []
                rng_pick = random.Random(seed + 99)
                for st in ("Pre2021_InDist", "Post2021_Temporal", "DarkMatter_Metagenomic"):
                    pool = list(kept_cands_by_st[st])
                    q_n = quotas[st]
                    if q_n <= 0:
                        continue
                    pool.sort(key=lambda x: (len(x[2]), rng_pick.random()))
                    if q_n >= len(pool):
                        picked_netnew.extend(pool)
                    else:
                        step = len(pool) / q_n
                        picked_netnew.extend(pool[min(len(pool) - 1, int(i * step))] for i in range(q_n))

                picked_netnew.sort(key=lambda x: (x[0], len(x[2]), x[1]))
                for idx_n, (st, rep, t_seq, sibs) in enumerate(picked_netnew, 1):
                    aid = f"W71U50_{idx_n:05d}"
                    hom_list = sorted(list(dict.fromkeys(sibs)) + [t_seq], key=lambda s: (len(s), s))
                    netnew_entries.append(
                        {
                            "aux_id": aid,
                            "cluster_id": aid,
                            "stratum": st,
                            "acc": rep,
                            "nat_seq": t_seq,
                            "nat_seq_sha256": seq_sha256(t_seq),
                            "length": len(t_seq),
                            "target_len": len(t_seq),
                            "span": "",
                            "homologs": hom_list,
                            "n_siblings": len(hom_list) - 1,
                            "nat_source": "w71_netnew",
                        }
                    )

    combined = aux_entries + netnew_entries
    # Length-balanced round-robin split across shard a and shard b preserving stratum & nat_source balance
    combined.sort(key=lambda e: (str(e["nat_source"]), str(e["stratum"]), int(e["length"]), str(e["aux_id"])))
    shard_a = [e for i, e in enumerate(combined) if i % 2 == 0]
    shard_b = [e for i, e in enumerate(combined) if i % 2 == 1]

    (out_dir / "clusters_protmamba_w71_a.json").write_text(json.dumps(shard_a), encoding="utf-8")
    (out_dir / "clusters_protmamba_w71_b.json").write_text(json.dumps(shard_b), encoding="utf-8")

    # Write w71_protmamba_nat_targets.fasta
    nat_fa_path = out_dir / "w71_protmamba_nat_targets.fasta"
    with nat_fa_path.open("w", encoding="utf-8", newline="\n") as fh:
        for e in combined:
            span_tok = f" span={e['span']}" if e.get("span") else ""
            fh.write(
                f">{e['aux_id']} stratum={e['stratum']} nat_source={e['nat_source']} "
                f"acc={e['acc']}{span_tok} len={e['length']} n_siblings={e['n_siblings']}\n"
                f"{e['nat_seq']}\n"
            )

    # Write w71_sibling_homologs_ref.fasta.gz (all target + sibling sequences across Tracks 1 & 2)
    sib_ref_gz = out_dir / "w71_sibling_homologs_ref.fasta.gz"
    seen_ref_seq: Set[str] = set()
    ref_written = 0
    with gzip.open(sib_ref_gz, "wt", encoding="utf-8", newline="\n") as gfh:
        for e in t1_all_entries:
            s = str(e["nat_seq"])
            if s not in seen_ref_seq:
                seen_ref_seq.add(s)
                ref_written += 1
                gfh.write(f">w71_t1_{e['aux_id']} stratum={e['stratum']} acc={e['acc']}\n{s}\n")
        for e in combined:
            t_s = str(e["nat_seq"])
            if t_s not in seen_ref_seq:
                seen_ref_seq.add(t_s)
                ref_written += 1
                gfh.write(f">w71_t2_{e['aux_id']} stratum={e['stratum']} nat_source={e['nat_source']}\n{t_s}\n")
            for si, hs in enumerate(e["homologs"], 1):
                if hs not in seen_ref_seq:
                    seen_ref_seq.add(hs)
                    ref_written += 1
                    gfh.write(f">w71_sib_{e['aux_id']}_{si} stratum={e['stratum']} nat_source={e['nat_source']}\n{hs}\n")

    med_all = statistics.median([int(e["length"]) for e in combined]) if combined else 0.0
    med_a = statistics.median([int(e["length"]) for e in shard_a]) if shard_a else 0.0
    med_b = statistics.median([int(e["length"]) for e in shard_b]) if shard_b else 0.0
    print(
        f"[track2] Wrote {len(combined):,} ProtMamba clusters (aux_v26={len(aux_entries):,}, netnew={len(netnew_entries):,}, "
        f"shard_a={len(shard_a):,} med={med_a:.1f}, shard_b={len(shard_b):,} med={med_b:.1f}, "
        f"all_med={med_all:.1f}, ref_seqs={ref_written:,}, {time.time() - t0:.1f}s)"
    )

    stats = {
        "aux_len220_sib1_total": len(aux_cand_507),
        "aux_overlap_t1a": len(overlap_t1a_list),
        "aux_overlap_t1b": len(overlap_t1b_list),
        "aux_disjoint_used": len(aux_entries),
        "netnew_used": len(netnew_entries),
        "total_clusters": len(combined),
        "shard_a": len(shard_a),
        "shard_b": len(shard_b),
        "med_len_all": round(med_all, 1),
        "med_len_a": round(med_a, 1),
        "med_len_b": round(med_b, 1),
        "strata_counts": dict(Counter(str(e["stratum"]) for e in combined)),
        "source_counts": dict(Counter(str(e["nat_source"]) for e in combined)),
        "ref_seqs_written": ref_written,
    }
    return combined, stats


def build_track3_zymctrl_exclusions(out_dir: Path) -> Dict[str, int]:
    """Union `exclude_zymctrl_ecs_w6.txt` with every EC found in all ZymCTRL FASTAs."""
    ec_re = re.compile(r"\bEC=([^\s]+)")
    ec_set: Set[str] = set()
    w6_excl = WAVE6_DIR / "exclude_zymctrl_ecs_w6.txt"
    if w6_excl.is_file():
        ec_set.update(l.strip() for l in w6_excl.read_text(encoding="utf-8").splitlines() if l.strip())
    for d in ALL_ZYMCTRL_DIRS:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.fasta")):
            if "zymctrl" in fp.name.lower():
                for line in fp.open("r", encoding="utf-8"):
                    if line.startswith(">"):
                        ec_set.update(ec_re.findall(line))

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest_ecs = {str(e["ec"]).strip() for e in manifest.get("zymctrl_ecs", [])}
    remaining_ecs = manifest_ecs - ec_set
    out_p = out_dir / "exclude_zymctrl_ecs_w71.txt"
    out_p.write_text("\n".join(sorted(ec_set)) + "\n", encoding="utf-8")
    print(
        f"[track3] Wrote {len(ec_set):,} excluded ZymCTRL ECs -> {out_p.name} "
        f"({len(remaining_ecs):,} clean unused ECs remaining out of {len(manifest_ecs):,} in manifest.json)."
    )
    return {
        "excluded_ecs": len(ec_set),
        "manifest_total_ecs": len(manifest_ecs),
        "remaining_clean_ecs": len(remaining_ecs),
    }


def build_w7_protmamba_ql_keep_manifest(
    keep_n1_lt150_cap: int = 360,
) -> Dict[str, object]:
    """Build non-destructive `round2/w7_protmamba_ql_keep_manifest.tsv` for Wave-7 ProtMamba Q(L) balance.

    Keeps 100% of `n_ctx >= 2` seqs (1,061) and 100% of `n_ctx == 1 & syn_len >= 150` seqs (380),
    plus a deterministic length-stratified Bresenham subset of `keep_n1_lt150_cap` out of 478
    `n_ctx == 1 & syn_len < 150` seqs so kept W7 + expected ~700-800 W7.1 long ProtMamba pairs
    lands squarely on Q(L) (`~235-245 aa`, target median `239 aa`).
    """
    fasta_recs = list(parse_fasta(W7_PROTMAMBA_FASTA))
    fasta_sha_by_idx = {i: seq_sha256(seq) for i, (_, seq) in enumerate(fasta_recs)}
    fasta_len_by_idx = {i: len(seq.strip()) for i, (_, seq) in enumerate(fasta_recs)}

    pm_rows: List[Dict[str, object]] = []
    with W7_MATCHED_PAIRS_TSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["cell"] != "protmamba_qlfix":
                continue
            syn_idx = int(r["syn_idx"])
            syn_sha = r["syn_seq_sha256"].strip()
            syn_len = int(r["syn_len"])
            assert fasta_sha_by_idx.get(syn_idx) == syn_sha, f"Mismatch at syn_idx={syn_idx}"
            assert fasta_len_by_idx.get(syn_idx) == syn_len, f"Len mismatch at syn_idx={syn_idx}"
            m_nctx = re.search(r"\bn_ctx=(\d+)\b", r["syn_header"])
            n_ctx = int(m_nctx.group(1)) if m_nctx else 1
            pm_rows.append(
                {
                    "syn_idx": syn_idx,
                    "syn_seq_sha256": syn_sha,
                    "nat_id": r["nat_id"].strip(),
                    "syn_len": syn_len,
                    "n_ctx": n_ctx,
                }
            )
    assert len(pm_rows) == len(fasta_recs), f"Row count {len(pm_rows)} != FASTA count {len(fasta_recs)}"

    # Deterministically select `keep_n1_lt150_cap` from `n_ctx == 1 & syn_len < 150` via Bresenham accumulator
    n1_lt150 = sorted(
        [r for r in pm_rows if int(r["n_ctx"]) == 1 and int(r["syn_len"]) < 150],
        key=lambda r: (int(r["syn_len"]), str(r["syn_seq_sha256"]), int(r["syn_idx"])),
    )
    k = min(len(n1_lt150), max(0, int(keep_n1_lt150_cap)))
    kept_lt150_idxs: Set[int] = set()
    if k > 0 and n1_lt150:
        n = len(n1_lt150)
        acc = n // 2
        for row in n1_lt150:
            acc += k
            if acc >= n and len(kept_lt150_idxs) < k:
                acc -= n
                kept_lt150_idxs.add(int(row["syn_idx"]))

    kept_lens: List[int] = []
    n_keep_n2 = 0
    n_keep_n1_ge150 = 0
    n_keep_n1_lt150 = 0
    n_drop_n1_lt150 = 0

    tmp_p = W7_PROTMAMBA_QL_MANIFEST_TSV.with_suffix(".tsv.tmp")
    cols = ["syn_idx", "syn_seq_sha256", "nat_id", "syn_len", "n_ctx", "keep_ql_balanced"]
    with tmp_p.open("w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in sorted(pm_rows, key=lambda x: int(x["syn_idx"])):
            n_ctx = int(r["n_ctx"])
            syn_len = int(r["syn_len"])
            syn_idx = int(r["syn_idx"])
            if n_ctx >= 2:
                keep = 1
                n_keep_n2 += 1
            elif syn_len >= 150:
                keep = 1
                n_keep_n1_ge150 += 1
            elif syn_idx in kept_lt150_idxs:
                keep = 1
                n_keep_n1_lt150 += 1
            else:
                keep = 0
                n_drop_n1_lt150 += 1
            if keep:
                kept_lens.append(syn_len)
            w.writerow({**r, "keep_ql_balanced": keep})
    tmp_p.replace(W7_PROTMAMBA_QL_MANIFEST_TSV)

    med_all = statistics.median([int(r["syn_len"]) for r in pm_rows])
    med_kept = statistics.median(kept_lens)
    print(
        f"[ql-manifest] Wrote {W7_PROTMAMBA_QL_MANIFEST_TSV.name}: total={len(pm_rows):,} (med={med_all:.1f}) -> "
        f"kept={len(kept_lens):,} (med={med_kept:.1f}; n_ctx>=2={n_keep_n2:,}, "
        f"n_ctx=1&>=150={n_keep_n1_ge150:,}, n_ctx=1&<150={n_keep_n1_lt150:,}, dropped={n_drop_n1_lt150:,})"
    )
    return {
        "total": len(pm_rows),
        "kept": len(kept_lens),
        "dropped": n_drop_n1_lt150,
        "kept_nctx_ge2": n_keep_n2,
        "kept_nctx1_ge150": n_keep_n1_ge150,
        "kept_nctx1_lt150": n_keep_n1_lt150,
        "med_raw": round(med_all, 1),
        "med_kept": round(med_kept, 1),
    }


def run_independent_postwrite_verification(
    out_dir: Path,
    part_b_fa: Path,
    mmseqs_bin: Path,
    threads: int = 16,
) -> Tuple[int, Dict[str, int]]:
    """Re-read all emitted Wave-7.1 JSONs from disk and verify 0 bidirectional >=25%-ID hits."""
    print("[verify] Running independent post-write MMseqs2 (-s 7.5 -e 1e-2 --min-seq-id 0.25, bidirectional) audit...")
    json_files = [
        out_dir / "afdb_ready_w71.json",
        out_dir / "esmfold_candidates_w71.json",
        out_dir / "clusters_protmamba_w71_a.json",
        out_dir / "clusters_protmamba_w71_b.json",
    ]

    # Check cross-track disjointness + exclusion compliance
    seen_ids_by_file: Dict[str, Set[str]] = {}
    all_seen_ids: Set[str] = set()
    all_emitted_seqs: List[Tuple[str, str]] = []
    seen_s: Set[str] = set()

    for jp in json_files:
        entries = json.loads(jp.read_text(encoding="utf-8"))
        ids_here = {str(e["aux_id"]) for e in entries}
        assert len(ids_here) == len(entries), f"Duplicate aux_id inside {jp.name}"
        overlap = all_seen_ids & ids_here
        assert not overlap, f"Cross-track aux_id overlap in {jp.name}: {sorted(overlap)[:5]}"
        all_seen_ids.update(ids_here)
        seen_ids_by_file[jp.name] = ids_here
        for e in entries:
            for k in ("nat_seq", "native_seq"):
                s = e.get(k)
                if s and s not in seen_s:
                    seen_s.add(s)
                    all_emitted_seqs.append((f"E{len(all_emitted_seqs) + 1}", str(s)))
            for hs in e.get("homologs", []):
                if hs and hs not in seen_s:
                    seen_s.add(hs)
                    all_emitted_seqs.append((f"E{len(all_emitted_seqs) + 1}", str(hs)))

    # Assert 0 overlap with aux_v26_strict_exclusions.tsv and w7_matched_pairs.tsv
    strict_excl = {
        r["aux26_id"].strip()
        for r in csv.DictReader(AUX26_EXCL_TSV.open("r", encoding="utf-8"), delimiter="\t")
        if r.get("aux26_id")
    }
    w7_paired = {
        r["nat_id"].strip()
        for r in csv.DictReader(W7_MATCHED_PAIRS_TSV.open("r", encoding="utf-8"), delimiter="\t")
        if r.get("nat_id")
    }
    assert not (all_seen_ids & strict_excl), f"Strict exclusion leaked: {sorted(all_seen_ids & strict_excl)[:5]}"
    assert not (all_seen_ids & w7_paired), f"Already-paired W7 target leaked: {sorted(all_seen_ids & w7_paired)[:5]}"

    verify_counts: Dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="w71_verify_") as td_s:
        td = Path(td_s)
        emitted_fa = td / "emitted_w71_all.fa"
        write_fasta(emitted_fa, all_emitted_seqs)
        for v_label, v_ref in (
            ("natural_strata_12k", NAT12K_FASTA),
            ("sprot_viral_holdout", VIRAL_REF_FASTA),
            ("w55_holdout_clean_lt25", W55_HOLDOUT_FASTA),
            ("part_b_synthetics", part_b_fa),
        ):
            vhits = run_mmseqs_bidirectional_max(
                mmseqs_bin,
                emitted_fa,
                v_ref,
                min_seq_id=0.25,
                evalue=1e-2,
                max_seqs=5000,
                threads=threads,
            )
            verify_counts[v_label] = len(vhits)
            print(f"  [verify] emitted ({len(all_emitted_seqs):,} unique seqs) vs {v_label:24s}: {len(vhits)} hits")
            if len(vhits) > 0:
                raise RuntimeError(f"LEAKAGE CHECK FAILED: {len(vhits)} hits >=25%-ID vs {v_label}!")

    return len(all_emitted_seqs), verify_counts


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build strictly eval-disjoint (<25%-ID) Wave-7.1 backfill conditioning inputs."
    )
    ap.add_argument("--out-dir", type=Path, default=WAVE71_DIR)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--pdb-workers", type=int, default=24)
    ap.add_argument("--target-protmamba-total", type=int, default=1000)
    ap.add_argument("--ql-keep-n1-lt150", type=int, default=360)
    ap.add_argument("--seed", type=int, default=2026711)
    ap.add_argument("--skip-pdb-fetch", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_binary()
    print(f"[w71-inputs] Using MMseqs2: {mmseqs_bin} (threads={args.threads})")

    # 1. Load active AuxNatV26 (respecting synced strict exclusions) and identify exact remaining unpaired targets
    all_aux = load_aux_v26_targets(AUX26_FASTA, AUX26_EXCL_TSV)
    aux_by_id = {t.aux_id: t for t in all_aux}

    w7_manifest_ids = [
        r["aux_id"].strip()
        for r in csv.DictReader(W7_MANIFEST_TSV.open("r", encoding="utf-8"), delimiter="\t")
    ]
    w7_paired_ids = {
        r["nat_id"].strip()
        for r in csv.DictReader(W7_MATCHED_PAIRS_TSV.open("r", encoding="utf-8"), delimiter="\t")
    }
    rem_ids = [aid for aid in w7_manifest_ids if aid not in w7_paired_ids]
    missing_in_aux = [aid for aid in rem_ids if aid not in aux_by_id]
    if missing_in_aux:
        raise RuntimeError(
            f"{len(missing_in_aux)} remaining Wave-7 targets missing from active AuxNatV26 "
            f"(e.g. {missing_in_aux[:5]})!"
        )
    rem_targets = [aux_by_id[aid] for aid in rem_ids]
    print(
        f"[w71-inputs] Wave-7 manifest={len(w7_manifest_ids):,}, confirmed_paired={len(w7_paired_ids):,}, "
        f"remaining_unpaired={len(rem_targets):,}"
    )

    w7_qc_cache: Dict[str, Dict[str, object]] = json.loads(W7_QC_CACHE_JSON.read_text(encoding="utf-8"))

    # Build shared active Part-B FASTA (including `pg2_fulldist.fasta`) FIRST and screen remaining
    # unpaired AuxNatV26 targets against `pg2_fulldist.fasta` (not included in Wave-7's PART_B_SYN_DIRS)
    with tempfile.TemporaryDirectory(prefix="w71_partb_") as td_s:
        part_b_fa = Path(td_s) / "active_part_b_syn.fa"
        part_b_recs = collect_active_part_b_recs()
        write_fasta(part_b_fa, part_b_recs)
        print(f"[w71-inputs] Active Part-B reference: {len(part_b_recs):,} unique synthetic sequences.")

        rem_fa = Path(td_s) / "rem_unpaired.fa"
        write_fasta(rem_fa, ((t.aux_id, t.seq) for t in rem_targets))
        rem_partb_hits = run_mmseqs_bidirectional_max(
            mmseqs_bin, rem_fa, part_b_fa, min_seq_id=0.25, evalue=1e-2, max_seqs=5000, threads=args.threads
        )
        if rem_partb_hits:
            print(
                f"[w71-inputs] Filtered {len(rem_partb_hits):,} remaining unpaired AuxNatV26 hitting active Part-B "
                f"(incl. pg2_fulldist): {sorted(rem_partb_hits.keys())[:10]}"
            )
            rem_targets = [t for t in rem_targets if t.aux_id not in rem_partb_hits]

        # 2. Track 1A — Free AFDB Structure Pool
        t1a_entries, t1a_stats = build_track1a_afdb(
            rem_targets=rem_targets,
            w7_qc_cache=w7_qc_cache,
            out_dir=out_dir,
            pdb_workers=args.pdb_workers,
            skip_fetch=args.skip_pdb_fetch,
        )
        t1a_ids = {str(e["aux_id"]) for e in t1a_entries}
        # Clean any stale PDBs in wave71/pdbs/ from filtered targets
        for stale_pdb in (out_dir / "pdbs").glob("*.pdb"):
            if stale_pdb.stem not in t1a_ids:
                stale_pdb.unlink()

        # 3. Track 1B — ESMFold Candidate Queue
        t1b_entries = build_track1b_esmfold(
            rem_targets=rem_targets,
            w7_qc_cache=w7_qc_cache,
            out_dir=out_dir,
        )
        t1b_ids = {str(e["aux_id"]) for e in t1b_entries}
        assert t1a_ids.isdisjoint(t1b_ids), "Track 1A and Track 1B must be disjoint!"

        # 4. Track 2 — Long n_ctx>=2 ProtMamba Pool
        t2_entries, t2_stats = build_track2_protmamba(
            rem_targets=rem_targets,
            t1a_ids=t1a_ids,
            t1b_ids=t1b_ids,
            t1_all_entries=t1a_entries + t1b_entries,
            part_b_fa=part_b_fa,
            mmseqs_bin=mmseqs_bin,
            out_dir=out_dir,
            target_total=args.target_protmamba_total,
            threads=args.threads,
            seed=args.seed,
        )

        # 5. Track 3 — ZymCTRL Disjoint EC Exclusions
        t3_stats = build_track3_zymctrl_exclusions(out_dir=out_dir)

        # 6. Non-destructive Wave-7 ProtMamba Q(L) Manifest
        ql_stats = build_w7_protmamba_ql_keep_manifest(keep_n1_lt150_cap=args.ql_keep_n1_lt150)

        # 7. Independent Post-Write MMseqs2 Verification
        n_emitted_unique, verify_counts = run_independent_postwrite_verification(
            out_dir=out_dir,
            part_b_fa=part_b_fa,
            mmseqs_bin=mmseqs_bin,
            threads=args.threads,
        )

    # 8. Write README provenance
    t1a_st = Counter(str(e["stratum"]) for e in t1a_entries)
    t1a_med = statistics.median([int(e["length"]) for e in t1a_entries]) if t1a_entries else 0.0
    t1b_st = Counter(str(e["stratum"]) for e in t1b_entries)
    t1b_med = statistics.median([int(e["length"]) for e in t1b_entries]) if t1b_entries else 0.0
    tar_mb = (out_dir / "w71_afdb_pdbs.tar.gz").stat().st_size / 1e6

    readme_lines = [
        "# Wave 7.1 Backfill Conditioning Inputs (`round2/inputs_cache/wave71/`)",
        "",
        "Built deterministically and independently leak-verified by `round2/build_wave71_inputs.py`.",
        "Non-destructive: `round2/inputs_cache/wave7/` and `sequences_wave7_filtered/` are untouched.",
        "",
        "## Headline Summary",
        f"- Wave-7 target manifest: `{len(w7_manifest_ids):,}` | Confirmed Wave-7 pairs: `{len(w7_paired_ids):,}` | Remaining `0:1` unpaired `AuxNatV26`: **`{len(rem_targets):,}`**",
        f"- **Track 1A — Free AFDB Structure Pool** (`afdb_ready_w71.json` + `w71_afdb_pdbs.tar.gz`, `{tar_mb:.2f} MB`): **`{t1a_stats['total_ready']:,}`** targets (`med_len={t1a_med:.1f} aa`)",
        f"  - Reused Wave-7 `ok` PDBs: `{t1a_stats['ok_reused']:,}`",
        f"  - Re-fetched `terminal_disorder` (`mean_plddt >= 70.0`, `plddt_term_bypass=70.0`): `{t1a_stats['td70_valid']:,}/{t1a_stats['td70_eligible']:,}` (failed: `{t1a_stats['td70_failed']}`)",
        f"  - Strata: `{dict(t1a_st)}`",
        f"- **Track 1B — ESMFold Candidate Queue** (`esmfold_candidates_w71.json`): **`{len(t1b_entries):,}`** `not_in_afdb` targets (`med_len={t1b_med:.1f} aa`)",
        f"  - Filter: `DarkMatter_Metagenomic` (`len < 250`), ALL `Post2021_Temporal`, `Excised_Domains` (`len >= 250`)",
        f"  - Strata: `{dict(t1b_st)}`",
        f"- **Track 2 — Long `n_ctx>=2` ProtMamba Pool** (`clusters_protmamba_w71_{{a,b}}.json` + `w71_protmamba_nat_targets.fasta` + `w71_sibling_homologs_ref.fasta.gz`): **`{t2_stats['total_clusters']:,}`** clusters (`med_len={t2_stats['med_len_all']:.1f} aa`)",
        f"  - Remaining unpaired `AuxNatV26` (`len >= 220`, `n_siblings >= 1`): `{t2_stats['aux_len220_sib1_total']:,}` total -> `{t2_stats['aux_overlap_t1a']:,}` overlapped Track 1A, `{t2_stats['aux_overlap_t1b']:,}` overlapped Track 1B -> **`{t2_stats['aux_disjoint_used']:,}`** strictly disjoint `aux_v26` clusters used",
        f"  - Net-new `<25%-ID` eval-disjoint long (`240–500 aa`, `n_ctx >= 3`) clusters (`W71U50_*`): **`{t2_stats['netnew_used']:,}`**",
        f"  - Shards: `clusters_protmamba_w71_a.json` (`{t2_stats['shard_a']:,}`, `med={t2_stats['med_len_a']:.1f}`) | `clusters_protmamba_w71_b.json` (`{t2_stats['shard_b']:,}`, `med={t2_stats['med_len_b']:.1f}`)",
        f"  - Strata: `{t2_stats['strata_counts']}` | Sources: `{t2_stats['source_counts']}`",
        f"  - Combined `<0.90` copy-filter ref (`w71_sibling_homologs_ref.fasta.gz`): `{t2_stats['ref_seqs_written']:,}` unique target + sibling sequences across Tracks 1 & 2",
        f"- **Track 3 — ZymCTRL Disjoint EC Exclusions** (`exclude_zymctrl_ecs_w71.txt`): **`{t3_stats['excluded_ecs']:,}`** excluded ECs (**`{t3_stats['remaining_clean_ecs']:,}`** clean unused ECs remaining out of `{t3_stats['manifest_total_ecs']:,}` in `manifest.json`)",
        f"- **Non-destructive Wave-7 ProtMamba Q(L) Manifest** (`round2/w7_protmamba_ql_keep_manifest.tsv`): keeps **`{ql_stats['kept']:,}/{ql_stats['total']:,}`** (`n_ctx>=2`: `{ql_stats['kept_nctx_ge2']:,}`, `n_ctx=1 & len>=150`: `{ql_stats['kept_nctx1_ge150']:,}`, `n_ctx=1 & len<150`: `{ql_stats['kept_nctx1_lt150']:,}`, dropped `<150 n_ctx=1`: `{ql_stats['dropped']:,}`; W7 raw med `{ql_stats['med_raw']:.1f}` -> kept med `{ql_stats['med_kept']:.1f}` aa)",
        "",
        "## Independent Post-Write MMseqs2 (`-s 7.5 -e 1e-2 --min-seq-id 0.25 --max-seqs 5000`, bidirectional) Audit",
        f"- Total unique emitted Wave-7.1 sequences audited (all Tracks 1A + 1B + Track 2 targets & siblings): `{n_emitted_unique:,}`",
        "- Cross-track `aux_id` overlap (Track 1A vs 1B vs 2): **`0`**",
        "- Overlap with synced `round2/aux_v26_strict_exclusions.tsv`: **`0`**",
        "- Overlap with confirmed `sequences_wave7_filtered/w7_matched_pairs.tsv`: **`0`**",
    ]
    for v_label, v_cnt in verify_counts.items():
        readme_lines.append(f"- `{v_label}`: **`{v_cnt}` hits**")
    readme_lines += [
        "",
        "## Reproduction Command",
        "```bash",
        f"/home/iodide/projects/pangram-bio/.venv/bin/python {Path(__file__).resolve()}",
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Wave-7.1 backfill inputs built & verified in {time.time() - t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
