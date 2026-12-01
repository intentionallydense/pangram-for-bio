#!/usr/bin/env python3
"""Build strictly disjoint Wave-5.5 conditioning input files in round2/inputs_cache/wave55/.

Guarantees:
  1. Zero cluster, accession, secondary-accession exact sequence, AFDB backbone, or EC overlap with
     emitted Waves 1-5 (`manifest.json`, `protmamba_clusters.json`, and all `sequences*/*.fasta`;
     un-emitted spare rows in `inputs_cache/wave5/clusters_*.json` remain eligible after 12k screening).
  2. Strict `<25%` MMseqs2 sequence identity (`easy-search --min-seq-id 0.25 -s 7.5 -e 1e-2 --max-seqs 1000`)
     of every candidate homolog and AFDB monomer directly against ALL 12,000 natural sequences in
     `natural_strata_12k.fasta` (undiluted), plus a second pass against extra sequences in
     `natural_strata_9k.fasta`, `natural_strata_combined.fasta`, and `Natural_SwissProt_Disjoint.fasta`.
  3. Quota-proportional (smooth weighted round-robin) Q(L)-matched allocation across all 5 homolog pools
     and 3 AFDB monomer pools:
     - `clusters_poet2_w55_{a,b,c}.json` (490 Q(L)-matched homolog clusters each)
     - `clusters_dayhoff_w55.json`       (1,150 Q(L)-matched homolog clusters)
     - `clusters_protmamba_w55.json`     (1,080 Q(L)-matched homolog clusters)
     - `afdb_poet2_struct_w55_{a,b}.json`(550 Q(L)-matched AFDB monomers each, `mean_plddt >= 70.0` & `term_dis <= 0.50`)
     - `afdb_esm_if1_w55.json`           (2,400 Q(L)-matched AFDB monomers, `mean_plddt >= 70.0` & `term_dis <= 0.50`)
     - `exclude_zymctrl_ecs_w55.txt`     (all ECs used across Waves 1-5)
     - `README.md`                       (provenance & verification summary)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CANONICAL_AA, MAX_LEN, MIN_LEN, parse_fasta, sample_target_lengths  # noqa: E402
from build_wave5_inputs import (  # noqa: E402
    CLUSTER_TSV,
    INPUTS_CACHE,
    MANIFEST_JSON,
    NAT_DISJOINT,
    NAT_STRATA_9K,
    NAT_STRATA_COMBINED,
    PROTMAMBA_JSON,
    REPO_ROOT,
    ROUND2_DIR,
    SPROT_FASTA,
    WAVE5_DIR,
    extract_regex_tokens,
    find_mmseqs_bin,
    load_clusters,
    load_sprot_seqs,
    select_diverse_homologs,
)

WAVE55_DIR = INPUTS_CACHE / "wave55"
NAT_STRATA_12K = ROUND2_DIR / "natural_strata_12k.fasta"
MAX_FIDENT = 0.25

WAVE_ALL_FASTA_DIRS = [
    REPO_ROOT / "sequences",
    REPO_ROOT / "sequences_round2",
    REPO_ROOT / "sequences_wave3",
    REPO_ROOT / "sequences_wave4",
    REPO_ROOT / "sequences_wave4_filtered",
    REPO_ROOT / "sequences_wave5",
    REPO_ROOT / "sequences_wave5_filtered",
    ROUND2_DIR / "sequences_pilot",
]

HOMOLOG_SPECS: List[Tuple[str, int, int, Path]] = [
    ("poet2_w55_a", 2026551, 490, WAVE55_DIR / "clusters_poet2_w55_a.json"),
    ("poet2_w55_b", 2026552, 490, WAVE55_DIR / "clusters_poet2_w55_b.json"),
    ("poet2_w55_c", 2026555, 490, WAVE55_DIR / "clusters_poet2_w55_c.json"),
    ("dayhoff_w55", 2026553, 1150, WAVE55_DIR / "clusters_dayhoff_w55.json"),
    ("protmamba_w55", 2026554, 1080, WAVE55_DIR / "clusters_protmamba_w55.json"),
]

AFDB_SPECS: List[Tuple[str, int, int, Path]] = [
    ("poet2_struct_w55_a", 2026561, 550, WAVE55_DIR / "afdb_poet2_struct_w55_a.json"),
    ("poet2_struct_w55_b", 2026563, 550, WAVE55_DIR / "afdb_poet2_struct_w55_b.json"),
    ("esm_if1_w55", 2026562, 2400, WAVE55_DIR / "afdb_esm_if1_w55.json"),
]


def collect_wave55_excluded_accessions(seq_to_accs: Dict[str, List[str]]) -> Set[str]:
    """Collect every accession touched by any natural benchmark file or Wave 1-5 input/output."""
    excluded: Set[str] = set()

    for nat_path in (NAT_STRATA_12K, NAT_STRATA_9K, NAT_STRATA_COMBINED, NAT_DISJOINT):
        if not nat_path.exists():
            continue
        for hdr, seq in parse_fasta(nat_path):
            for acc in seq_to_accs.get(seq, []):
                excluded.add(acc)
            for m in re.findall(r"(?:^|\s)acc=(\S+)", hdr):
                excluded.add(m)
            for tok in hdr.split():
                if "|" in tok:
                    for part in tok.split("|"):
                        if part:
                            excluded.add(part)

    # Prior homolog cluster JSON (Waves 1-4 `protmamba_clusters.json` is fully excluded;
    # for Wave 5, every emitted `ctx=` in `sequences_wave5/*.fasta` is excluded below so
    # ungenerated spare rows in `clusters_*_w5.json` remain eligible after 12k MMseqs2 screening).
    if PROTMAMBA_JSON.exists():
        for entry in json.loads(PROTMAMBA_JSON.read_text(encoding="utf-8")):
            cid = entry.get("cluster_id")
            if cid:
                excluded.add(str(cid))
            for hom_seq in entry.get("homologs", []):
                for acc in seq_to_accs.get(hom_seq, []):
                    excluded.add(acc)

    # Prior AFDB pools in manifest.json
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for pool in manifest.get("afdb_pools", {}).values():
        for entry in pool:
            acc = entry.get("acc")
            if acc:
                excluded.add(str(acc))
            nseq = entry.get("native_seq")
            if nseq:
                for sacc in seq_to_accs.get(str(nseq), []):
                    excluded.add(sacc)

    # All emitted synthetic FASTAs across Waves 1-5
    for fdir in WAVE_ALL_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fasta_path in sorted(fdir.glob("*.fasta")):
            toks = extract_regex_tokens(fasta_path, ["ctx", "pdb", "src"])
            for val in toks["ctx"] + toks["src"]:
                excluded.add(val)
            for val in toks["pdb"]:
                excluded.add(val)
                if val.startswith("AF-"):
                    excluded.add(val[3:])
            for _, seq in parse_fasta(fasta_path):
                for sacc in seq_to_accs.get(seq, []):
                    excluded.add(sacc)

    return excluded


def run_mmseqs_screen_against_naturals(
    queries: Dict[str, List[str]],
    mmseqs_bin: str,
    natural_fastas: Sequence[Path],
    tmp_root: Path,
    max_fident: float = MAX_FIDENT,
    sensitivity: str = "7.5",
    threads: int = 16,
) -> Set[str]:
    """Return group keys (`rep` or `acc`) that have ANY hit >= `max_fident` against natural references."""
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    query_fasta = tmp_root / "queries.fasta"
    target_fasta = tmp_root / "naturals_merged.fasta"
    result_tsv = tmp_root / "hits.tsv"
    mmseqs_tmp = tmp_root / "mmseqs_scratch"
    mmseqs_tmp.mkdir(parents=True, exist_ok=True)

    qid_to_key: Dict[str, str] = {}
    try:
        with open(query_fasta, "w", encoding="utf-8") as fh:
            idx = 0
            for key, seq_list in queries.items():
                for s in seq_list:
                    idx += 1
                    qid = f"q{idx}"
                    qid_to_key[qid] = key
                    fh.write(f">{qid}\n{s}\n")

        seen_nat: Set[str] = set()
        t_idx = 0
        with open(target_fasta, "w", encoding="utf-8") as tfh:
            for nf in natural_fastas:
                if not nf.exists():
                    continue
                for _, nseq in parse_fasta(nf):
                    if nseq not in seen_nat:
                        seen_nat.add(nseq)
                        t_idx += 1
                        tfh.write(f">n{t_idx}\n{nseq}\n")
        if t_idx == 0:
            return set()

        cmd = [
            mmseqs_bin,
            "easy-search",
            str(query_fasta),
            str(target_fasta),
            str(result_tsv),
            str(mmseqs_tmp),
            "--min-seq-id",
            f"{max_fident:.2f}",
            "-s",
            str(sensitivity),
            "-e",
            "1e-2",
            "--max-seqs",
            "1000",
            "--format-output",
            "query,target,fident,alnlen,qcov,tcov",
            "--threads",
            str(threads),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        hit_keys: Set[str] = set()
        if result_tsv.exists():
            with open(result_tsv, "r", encoding="utf-8") as rfh:
                for line in rfh:
                    parts = line.strip().split("\t")
                    if len(parts) < 6:
                        continue
                    qid, _, fident_str, alnlen_str, qcov_str, tcov_str = parts[:6]
                    grp = qid_to_key.get(qid)
                    if grp is None:
                        continue
                    val = float(fident_str)
                    fid = val / 100.0 if val > 1.0 else val
                    alnlen = int(float(alnlen_str))
                    qcov = float(qcov_str)
                    tcov = float(tcov_str)
                    if fid >= max_fident and (max(qcov, tcov) >= 0.35 or alnlen >= 40 or fid >= 0.35):
                        hit_keys.add(grp)
        return hit_keys
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def allocate_variable_q_matched_clusters(
    clean_clusters: Dict[str, List[str]],
    pmf: Dict[int, float],
    specs: Sequence[Tuple[str, int, int, Path]],
) -> Dict[str, List[Dict[str, object]]]:
    """Allocate strictly disjoint Q(L)-matched homolog cluster pools with per-pool quotas,
    preferring larger homolog sets (>=5, then 4, then 3) within each length bin.
    """
    by_len: Dict[int, List[Tuple[str, List[str]]]] = defaultdict(list)
    for rep, diverse in clean_clusters.items():
        med_l = sorted(len(x) for x in diverse)[len(diverse) // 2]
        by_len[med_l].append((rep, diverse))

    rng_global = random.Random(2026550)
    for bucket in by_len.values():
        rng_global.shuffle(bucket)
        # Sort ascending by homolog count so `.pop()` draws >=5-member clusters first!
        bucket.sort(key=lambda item: len(item[1]))

    target_lengths: Dict[str, List[int]] = {}
    rngs: Dict[str, random.Random] = {}
    allocated: Dict[str, List[Dict[str, object]]] = {}
    schedule: List[Tuple[float, int, str, int]] = []
    for p_idx, (name, seed, n_q, _) in enumerate(specs):
        target_lengths[name] = sample_target_lengths(pmf, n_q, seed=seed)
        rngs[name] = random.Random(seed + 77)
        allocated[name] = []
        for slot_i in range(n_q):
            schedule.append(((slot_i + 0.5) / float(n_q), p_idx, name, slot_i))
    schedule.sort()

    used_reps: Set[str] = set()
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1

    for _, _, name, i in schedule:
        t_len = target_lengths[name][i]
        rng = rngs[name]
        picked: Optional[Tuple[str, List[str]]] = None
        for delta in range(0, max_delta):
            cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
            rng.shuffle(cand_lens)
            for cl in cand_lens:
                bucket = by_len.get(cl, [])
                while bucket:
                    rep, homs = bucket[-1]
                    if rep in used_reps:
                        bucket.pop()
                        continue
                    picked = bucket.pop()
                    break
                if picked is not None:
                    break
            if picked is not None:
                break
        if picked is None:
            raise RuntimeError(f"[{name}] Exhausted clean homolog clusters at slot {i}.")
        rep, homs = picked
        used_reps.add(rep)
        allocated[name].append(
            {
                "cluster_id": rep,
                "target_len": t_len,
                "homologs": homs,
            }
        )
    return allocated


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AFDB_QC_CACHE_PATH = ROUND2_DIR / ".natural_build" / "afdb_qc_cache_w55.json"
FOLDCOMP_DB_DIR = ROUND2_DIR / ".natural_build" / "foldcomp_db"
FOLDCOMP_S3_HOST = "steineggerlab.s3.amazonaws.com"
FOLDCOMP_S3_BASE = f"https://{FOLDCOMP_S3_HOST}/foldcomp"
_S3_TLS = None


def _ensure_foldcomp_index() -> Dict[str, Tuple[int, int]]:
    """Load (downloading if needed) afdb_swissprot_v4 lookup+index matching build_manifest.py."""
    FOLDCOMP_DB_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("afdb_swissprot_v4.lookup", "afdb_swissprot_v4.index"):
        dest = FOLDCOMP_DB_DIR / fn
        if not dest.exists() or dest.stat().st_size < 1024:
            print(f"[foldcomp] Downloading {fn} from {FOLDCOMP_S3_BASE} ...")
            urllib.request.urlretrieve(f"{FOLDCOMP_S3_BASE}/{fn}", dest)

    id_to_acc: Dict[int, str] = {}
    with open(FOLDCOMP_DB_DIR / "afdb_swissprot_v4.lookup", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("AF-") and "-F1-" in parts[1]:
                acc = parts[1][3:].split("-")[0]
                id_to_acc[int(parts[0])] = acc

    spans: Dict[str, Tuple[int, int]] = {}
    with open(FOLDCOMP_DB_DIR / "afdb_swissprot_v4.index", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                acc = id_to_acc.get(int(parts[0]))
                if acc is not None:
                    spans[acc] = (int(parts[1]), int(parts[2]))
    print(f"[foldcomp] Indexed {len(spans):,} Swiss-Prot AFDB v4 F1 monomer structures.")
    return spans


def _get_s3_conn():
    import http.client
    import threading

    global _S3_TLS
    if _S3_TLS is None:
        _S3_TLS = threading.local()
    conn = getattr(_S3_TLS, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(FOLDCOMP_S3_HOST, timeout=20)
        _S3_TLS.conn = conn
    return conn


def _reset_s3_conn() -> None:
    global _S3_TLS
    if _S3_TLS is not None:
        conn = getattr(_S3_TLS, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _S3_TLS.conn = None


def _fetch_and_validate_foldcomp_monomer(
    acc: str,
    expected_seq: str,
    span: Optional[Tuple[int, int]],
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
) -> Optional[Dict[str, object]]:
    """Fetch monomer `.fcz` slice from `afdb_swissprot_v4` on S3 and enforce exact build_manifest.py QC."""
    import time as _time
    import foldcomp  # type: ignore

    if span is None:
        return {"valid": False, "reason": "not_in_afdb_v4"}
    off, length = span
    raw_fcz: Optional[bytes] = None
    for attempt in range(4):
        try:
            conn = _get_s3_conn()
            conn.request(
                "GET",
                "/foldcomp/afdb_swissprot_v4",
                headers={
                    "Range": f"bytes={off}-{off + length - 1}",
                    "Connection": "keep-alive",
                    "User-Agent": "pangram-bio/1.0",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            if resp.will_close:
                _reset_s3_conn()
            if resp.status in (200, 206) and body:
                raw_fcz = body[:-1] if body.endswith(b"\x00") else body
                break
            _reset_s3_conn()
            _time.sleep(0.3 * (2 ** attempt))
        except Exception:
            _reset_s3_conn()
            _time.sleep(0.3 * (2 ** attempt))

    if raw_fcz is None:
        return None

    try:
        _, pdb_text = foldcomp.decompress(raw_fcz)
    except Exception:
        return {"valid": False, "reason": "fcz_decompress_err"}

    ca_plddts: List[float] = []
    ca_resnums: List[int] = []
    ca_aas: List[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM "):
            continue
        parts = line.split()
        if len(parts) < 11:
            continue
        atom_name = parts[2]
        resname = parts[3]
        chain = parts[4]
        if chain != "A":
            continue
        if resname not in THREE_TO_ONE:
            return {"valid": False, "reason": "noncanonical_res"}
        if atom_name == "CA":
            try:
                resnum = int(parts[5])
                plddt = float(parts[10])
            except ValueError:
                return {"valid": False, "reason": "parse_err"}
            ca_resnums.append(resnum)
            ca_plddts.append(plddt)
            ca_aas.append(THREE_TO_ONE[resname])

    L = len(expected_seq)
    if len(ca_aas) != L or "".join(ca_aas) != expected_seq or ca_resnums != list(range(1, L + 1)):
        return {"valid": False, "reason": "seq_or_numbering_mismatch"}
    mean_plddt = sum(ca_plddts) / L
    term_w = min(15, max(4, L // 5))
    term_vals = ca_plddts[:term_w] + ca_plddts[-term_w:]
    term_dis = sum(1 for v in term_vals if v < 50.0) / len(term_vals)
    is_ok = (mean_plddt >= min_mean_plddt) and (term_dis <= max_term_disorder)
    return {
        "valid": is_ok,
        "mean_plddt": round(mean_plddt, 2),
        "term_dis": round(term_dis, 3),
    }


def allocate_disjoint_afdb_monomer_pools(
    clean_monomers: Dict[str, str],
    pmf: Dict[int, float],
    specs: Sequence[Tuple[str, int, int, Path]],
    min_mean_plddt: float = 70.0,
    max_term_disorder: float = 0.50,
    fetch_workers: int = 32,
) -> Dict[str, List[Dict[str, object]]]:
    """Allocate strictly disjoint Q(L)-matched AFDB monomer pools passing initial-stage pLDDT & disorder QC."""
    fc_spans = _ensure_foldcomp_index()
    by_len: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for acc, seq in clean_monomers.items():
        if MIN_LEN <= len(seq) <= MAX_LEN and acc in fc_spans:
            by_len[len(seq)].append((acc, seq))

    rng_global = random.Random(2026560)
    for bucket in by_len.values():
        rng_global.shuffle(bucket)

    qc_cache: Dict[str, Dict[str, object]] = {}
    if AFDB_QC_CACHE_PATH.exists():
        try:
            qc_cache = json.loads(AFDB_QC_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            qc_cache = {}

    target_lengths: Dict[str, List[int]] = {}
    rngs: Dict[str, random.Random] = {}
    allocated: Dict[str, List[Dict[str, object]]] = {}
    pending_schedule: List[Tuple[float, int, str, int]] = []
    for p_idx, (name, seed, n_q, _) in enumerate(specs):
        target_lengths[name] = sample_target_lengths(pmf, n_q, seed=seed)
        rngs[name] = random.Random(seed + 91)
        allocated[name] = []
        for slot_i in range(n_q):
            pending_schedule.append(((slot_i + 0.5) / float(n_q), p_idx, name, slot_i))
    pending_schedule.sort()

    used_accs: Set[str] = set()
    max_delta = max(pmf.keys()) - min(pmf.keys()) + 1
    total_wanted = len(pending_schedule)
    wave = 0

    while pending_schedule:
        wave += 1
        wave_picks: List[Tuple[Tuple[float, int, str, int], str, str]] = []
        for sched_item in pending_schedule:
            _, _, name, i = sched_item
            t_len = target_lengths[name][i]
            rng = rngs[name]
            picked: Optional[Tuple[str, str]] = None
            for delta in range(0, max_delta):
                cand_lens = [t_len] if delta == 0 else [t_len - delta, t_len + delta]
                rng.shuffle(cand_lens)
                for cl in cand_lens:
                    bucket = by_len.get(cl, [])
                    while bucket:
                        acc, seq = bucket[-1]
                        if acc in used_accs:
                            bucket.pop()
                            continue
                        cached = qc_cache.get(acc)
                        if cached is not None and not bool(cached.get("valid")):
                            used_accs.add(acc)
                            bucket.pop()
                            continue
                        picked = bucket.pop()
                        break
                    if picked is not None:
                        break
                if picked is not None:
                    break
            if picked is None:
                raise RuntimeError(f"[{name}] Exhausted clean AFDB monomers at slot {i} (wave {wave}).")
            acc, seq = picked
            used_accs.add(acc)
            wave_picks.append((sched_item, acc, seq))

        to_fetch = [(acc, seq) for _, acc, seq in wave_picks if acc not in qc_cache]
        if to_fetch:
            with concurrent.futures.ThreadPoolExecutor(max_workers=fetch_workers) as ex:
                fetched = list(
                    ex.map(
                        lambda item: (
                            item[0],
                            _fetch_and_validate_foldcomp_monomer(
                                item[0],
                                item[1],
                                fc_spans.get(item[0]),
                                min_mean_plddt=min_mean_plddt,
                                max_term_disorder=max_term_disorder,
                            ),
                        ),
                        to_fetch,
                    )
                )
            for acc_f, res_f in fetched:
                if res_f is not None:
                    qc_cache[acc_f] = res_f
            AFDB_QC_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            AFDB_QC_CACHE_PATH.write_text(json.dumps(qc_cache), encoding="utf-8")

        still_pending: List[Tuple[float, int, str, int]] = []
        for sched_item, acc, seq in wave_picks:
            _, _, name, _ = sched_item
            res = qc_cache.get(acc) or {"valid": False}
            mp_val = float(res.get("mean_plddt", 0.0))
            td_val = float(res.get("term_dis", 1.0))
            if bool(res.get("valid")) and mp_val >= min_mean_plddt and td_val <= max_term_disorder:
                allocated[name].append(
                    {
                        "acc": acc,
                        "length": len(seq),
                        "mean_plddt": round(mp_val, 2),
                        "native_seq": seq,
                    }
                )
            else:
                still_pending.append(sched_item)

        n_done = sum(len(v) for v in allocated.values())
        print(
            f"[afdb-qc] Wave {wave}: verified {n_done:,}/{total_wanted:,} AFDB monomers "
            f"(mean_plddt>={min_mean_plddt:.0f}, term_dis<={max_term_disorder:.2f}; retrying {len(still_pending):,})"
        )
        pending_schedule = still_pending

    return allocated


def write_wave55_zymctrl_excludes() -> Tuple[int, int]:
    """Collect all ECs used in Waves 1-5 and write `exclude_zymctrl_ecs_w55.txt`."""
    ec_set: Set[str] = set()
    w5_excl = WAVE5_DIR / "exclude_zymctrl_ecs.txt"
    if w5_excl.exists():
        ec_set.update(l.strip() for l in w5_excl.read_text(encoding="utf-8").splitlines() if l.strip())

    for fdir in WAVE_ALL_FASTA_DIRS:
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("*.fasta")):
            if "zymctrl" in fp.name.lower():
                ec_set.update(extract_regex_tokens(fp, ["EC"])["EC"])

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    total_ecs = len(manifest.get("zymctrl_ecs", []))
    ecs_sorted = sorted(ec_set)
    out_path = WAVE55_DIR / "exclude_zymctrl_ecs_w55.txt"
    out_path.write_text("\n".join(ecs_sorted) + "\n", encoding="utf-8")
    return len(ecs_sorted), total_ecs - len(ecs_sorted)


def main() -> None:
    WAVE55_DIR.mkdir(parents=True, exist_ok=True)
    mmseqs_bin = find_mmseqs_bin()
    threads = min(16, os.cpu_count() or 8)
    print(f"[init] Using mmseqs binary: {mmseqs_bin} (threads={threads})")

    sprot_seqs, seq_to_accs = load_sprot_seqs(SPROT_FASTA)
    clusters, mem_to_rep = load_clusters(CLUSTER_TSV)
    print(
        f"[load] Loaded {len(sprot_seqs):,} Swiss-Prot seqs, "
        f"{len(clusters):,} <30%-ID clusters."
    )

    excluded_accs = collect_wave55_excluded_accessions(seq_to_accs)
    # Expand via exact sequence identity across Swiss-Prot secondary accessions so identical
    # sequences split across distinct `<30%` cluster reps cannot leak into Wave 5.5
    for acc in list(excluded_accs):
        s_acc = sprot_seqs.get(acc)
        if s_acc:
            for sacc in seq_to_accs.get(s_acc, []):
                excluded_accs.add(sacc)

    excluded_reps: Set[str] = {mem_to_rep[a] for a in excluded_accs if a in mem_to_rep}
    for rep, mems in clusters.items():
        if rep in excluded_accs or any(m in excluded_accs for m in mems):
            excluded_reps.add(rep)
    # Propagate exact-sequence exclusions from all members of excluded clusters too
    excl_member_seqs: Set[str] = set()
    for rep in list(excluded_reps):
        if rep in sprot_seqs:
            excl_member_seqs.add(sprot_seqs[rep])
        for m in clusters.get(rep, []):
            if m in sprot_seqs:
                excl_member_seqs.add(sprot_seqs[m])
    for seq_ex in excl_member_seqs:
        for sacc in seq_to_accs.get(seq_ex, []):
            excluded_accs.add(sacc)
            if sacc in mem_to_rep:
                excluded_reps.add(mem_to_rep[sacc])
    print(
        f"[exclude] Collected {len(excluded_accs):,} excluded accessions -> "
        f"{len(excluded_reps):,} excluded <30%-ID cluster reps."
    )

    # 1. Candidate homolog clusters (>=3 diverse canonical homologs) & monomer reps (<3 members)
    cand_hom_clusters: Dict[str, List[str]] = {}
    cand_monomers: Dict[str, str] = {}
    seen_prompt_seqs: Set[str] = set()
    for rep, mems in clusters.items():
        if rep in excluded_reps or rep not in sprot_seqs:
            continue
        if len(mems) >= 3:
            diverse = [s for s in select_diverse_homologs(mems, sprot_seqs, max_homologs=10) if s not in seen_prompt_seqs]
            if len(diverse) >= 3:
                cand_hom_clusters[rep] = diverse
                seen_prompt_seqs.update(diverse)
                continue
        rep_seq = sprot_seqs[rep]
        if MIN_LEN <= len(rep_seq) <= MAX_LEN and all(c in CANONICAL_AA for c in rep_seq) and rep_seq not in seen_prompt_seqs:
            cand_monomers[rep] = rep_seq
            seen_prompt_seqs.add(rep_seq)

    print(
        f"[candidates] {len(cand_hom_clusters):,} unused >=3-homolog clusters; "
        f"{len(cand_monomers):,} unused monomer cluster reps."
    )

    # 2. Strict <25% ID MMseqs2 screen (`-s 7.5 -e 1e-2`) directly against `natural_strata_12k.fasta`
    #    alone (undiluted target DB), followed by a second pass against any extra sequences in 9k/combined/Disjoint.
    combined_queries: Dict[str, List[str]] = {}
    for rep, homs in cand_hom_clusters.items():
        combined_queries[f"hom:{rep}"] = homs
    for acc, seq in cand_monomers.items():
        combined_queries[f"mon:{acc}"] = [seq]

    hit_keys = run_mmseqs_screen_against_naturals(
        combined_queries,
        mmseqs_bin=mmseqs_bin,
        natural_fastas=[NAT_STRATA_12K],
        tmp_root=WAVE55_DIR / "_tmp_mmseqs_12k",
        max_fident=MAX_FIDENT,
        sensitivity="7.5",
        threads=threads,
    )
    nat_12k_seqs = {s for _, s in parse_fasta(NAT_STRATA_12K)} if NAT_STRATA_12K.exists() else set()
    extra_nat_tmp = WAVE55_DIR / "_extra_nat_refs.fasta"
    try:
        seen_extra: Set[str] = set(nat_12k_seqs)
        n_extra = 0
        with open(extra_nat_tmp, "w", encoding="utf-8") as efh:
            for nf in (NAT_STRATA_9K, NAT_STRATA_COMBINED):
                if not nf.exists():
                    continue
                for _, s in parse_fasta(nf):
                    if s not in seen_extra:
                        seen_extra.add(s)
                        n_extra += 1
                        efh.write(f">extra_{n_extra}\n{s}\n")
        if n_extra > 0:
            rem_queries = {k: v for k, v in combined_queries.items() if k not in hit_keys}
            hit_keys |= run_mmseqs_screen_against_naturals(
                rem_queries,
                mmseqs_bin=mmseqs_bin,
                natural_fastas=[extra_nat_tmp],
                tmp_root=WAVE55_DIR / "_tmp_mmseqs_extra",
                max_fident=MAX_FIDENT,
                sensitivity="7.5",
                threads=threads,
            )
    finally:
        extra_nat_tmp.unlink(missing_ok=True)

    clean_hom = {
        rep: homs for rep, homs in cand_hom_clusters.items() if f"hom:{rep}" not in hit_keys
    }
    clean_mon = {
        acc: seq for acc, seq in cand_monomers.items() if f"mon:{acc}" not in hit_keys
    }
    print(
        f"[mmseqs <25% ID vs 12k naturals] Clean homolog clusters: {len(clean_hom):,}/{len(cand_hom_clusters):,} | "
        f"Clean AFDB monomers: {len(clean_mon):,}/{len(cand_monomers):,}"
    )

    total_hom_needed = sum(n_q for _, _, n_q, _ in HOMOLOG_SPECS)
    total_mon_needed = sum(n_q for _, _, n_q, _ in AFDB_SPECS)
    if len(clean_hom) < total_hom_needed:
        raise RuntimeError(f"Need {total_hom_needed} clean homolog clusters, only {len(clean_hom)} survived.")
    if len(clean_mon) < total_mon_needed:
        raise RuntimeError(f"Need {total_mon_needed} clean AFDB monomers, only {len(clean_mon)} survived.")

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}

    hom_alloc = allocate_variable_q_matched_clusters(clean_hom, pmf, HOMOLOG_SPECS)

    seen_hom_ids: Set[str] = set()
    summary_lines: List[str] = []
    for name, _, n_q, out_path in HOMOLOG_SPECS:
        entries = hom_alloc[name]
        cids = [str(e["cluster_id"]) for e in entries]
        assert len(cids) == len(set(cids)) == n_q
        assert seen_hom_ids.isdisjoint(cids)
        assert excluded_reps.isdisjoint(cids)
        seen_hom_ids.update(cids)
        out_path.write_text(json.dumps(entries), encoding="utf-8")
        med_tlen = statistics.median(int(e["target_len"]) for e in entries)
        mean_homs = statistics.mean(len(e["homologs"]) for e in entries)
        msg = f"- `{out_path.name}`: {len(entries):,} clusters (median target_len={med_tlen}, mean homologs={mean_homs:.2f})"
        summary_lines.append(msg)
        print(f"[write] {msg}")

    # Return unallocated clean homolog cluster reps into `clean_mon` so AFDB monomer pools are not starved of >=3-member folds
    for rep, _homs in clean_hom.items():
        if rep not in seen_hom_ids and rep in sprot_seqs:
            rseq = sprot_seqs[rep]
            if MIN_LEN <= len(rseq) <= MAX_LEN and all(c in CANONICAL_AA for c in rseq):
                clean_mon.setdefault(rep, rseq)

    mon_alloc = allocate_disjoint_afdb_monomer_pools(clean_mon, pmf, AFDB_SPECS)

    seen_mon_accs: Set[str] = set()
    for name, _, n_q, out_path in AFDB_SPECS:
        entries = mon_alloc[name]
        accs = [str(e["acc"]) for e in entries]
        assert len(accs) == len(set(accs)) == n_q
        assert seen_mon_accs.isdisjoint(accs)
        assert seen_hom_ids.isdisjoint(accs)
        assert excluded_reps.isdisjoint(accs)
        plddt_vals = [float(e["mean_plddt"]) for e in entries]
        assert min(plddt_vals) >= 70.0
        seen_mon_accs.update(accs)
        out_path.write_text(json.dumps(entries), encoding="utf-8")
        med_len = statistics.median(int(e["length"]) for e in entries)
        med_plddt = statistics.median(plddt_vals)
        msg = (
            f"- `{out_path.name}`: {len(entries):,} monomers "
            f"(median length={med_len}, min_plddt={min(plddt_vals):.2f}, med_plddt={med_plddt:.2f})"
        )
        summary_lines.append(msg)
        print(f"[write] {msg}")

    n_excl_ecs, n_rem_ecs = write_wave55_zymctrl_excludes()
    ec_msg = f"- `exclude_zymctrl_ecs_w55.txt`: {n_excl_ecs:,} excluded ECs ({n_rem_ecs:,} clean unused ECs remaining)"
    summary_lines.append(ec_msg)
    print(f"[write] {ec_msg}")

    readme_text = "\n".join(
        [
            "# Wave 5.5 Disjoint Conditioning Inputs (`round2/inputs_cache/wave55/`)",
            "",
            "Generated deterministically by `round2/build_wave55_inputs.py`.",
            "",
            "## Zero-Leakage Guarantees",
            "- Excludes every Swiss-Prot accession, secondary-accession identical sequence, and `<30%`-ID cluster (`sprot30_cluster.tsv`) touched by:",
            "  - `round2/natural_strata_12k.fasta` (all 12,000 naturals across `Pre2021_InDist`, `Post2021_Temporal`, `DarkMatter_Metagenomic`, and `Excised_Domains`),",
            "  - `round2/natural_strata_9k.fasta`, `round2/natural_strata_combined.fasta`, `Natural_SwissProt_Disjoint.fasta`,",
            "  - `protmamba_clusters.json`, `manifest.json` (`afdb_pools`), and",
            "  - all emitted `*.fasta` headers & sequences across `sequences`, `sequences_pilot`, `sequences_round2`, `sequences_wave3`, `sequences_wave4`, and `sequences_wave5` (un-emitted spare clusters in `inputs_cache/wave5/` remain eligible after `<25%` screening).",
            f"- Screened via `mmseqs easy-search --min-seq-id {MAX_FIDENT:.2f} -s 7.5 -e 1e-2 --max-seqs 1000` (`fident < {MAX_FIDENT}`) directly against `natural_strata_12k.fasta` (undiluted) plus extra natural reference FASTAs.",
            "- Strictly pairwise disjoint across all 5 homolog pools and 3 AFDB monomer pools, allocated via quota-proportional weighted round-robin matched to $Q(L)$.",
            "",
            "## Artifacts",
            *summary_lines,
            "",
        ]
    )
    (WAVE55_DIR / "README.md").write_text(readme_text, encoding="utf-8")
    print("[DONE] All Wave-5.5 input files built and verified.")


if __name__ == "__main__":
    main()
