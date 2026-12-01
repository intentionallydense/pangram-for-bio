#!/usr/bin/env python3
"""Wave 7.1 ESMFold GPU Folding + Deterministic Weighted 6-Cell Structure Allocation.

Runs on the Vast GPU host inside `dplm2_env` (Phase 0 of `round2/run_wave71_all.sh`):
  1. Loads `esmfold_candidates_w71.json` (unpaired `DarkMatter_Metagenomic`, `Post2021_Temporal`,
     and `Excised_Domains` targets lacking AFDB structures) and folds them with HuggingFace
     `facebook/esmfold_v1` (`transformers.EsmForProteinFolding` + `AutoTokenizer`).
     - For `Excised_Domains`, `nat_seq` is ALREADY the excised domain sequence, so ESMFold folds
       the exact domain directly without parent slicing (`span_start=None, span_end=None`).
     - Pure-PyTorch PDB emission + automatic pLDDT scale normalization (`[0,1] -> [0,100]`) +
       `mean_plddt >= 70.0` & exact sequence + N/CA/C/O backbone QC via `slice_and_validate_pdb_text`.
     - Multi-GPU automatic worker sharding across all visible CUDA GPUs (or manual `--gpu-id` /
       `--num-shards` / `--shard-idx`) + atomic incremental checkpointing (`.esmfold_qc_cache_w71.json`)
       for seamless resume on preemption.
  2. Merges pre-validated `afdb_ready_w71.json` + passing ESMFold PDBs (`pdbs_esmfold/<aux_id>.pdb`)
     and deterministically allocates all valid structures across the **6 structure cells** with
     weighted shares stratified by `(stratum, source_kind, length_quantile)`:
       - `poet2_struct`  : 0.28 (2 shards: a, b)
       - `esm_if1`       : 0.24 (2 shards: a, b)
       - `dplm2_invfold` : 0.18 (2 shards: a, b)
       - `esm3`          : 0.12 (2 shards: a, b)
       - `saprot`        : 0.10 (1 shard:  a)
       - `proteinmpnn`   : 0.08 (1 shard:  a)
  3. Emits `struct_<gen>_w71_<shard>.json` matching the exact schema expected by
     `round2/gen_matched_nat_w7.py` (`--pdb-root "$W71_INPUTS"`) + `w71_struct_allocation_summary.txt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))
from build_wave7_matched_nat_inputs import (  # noqa: E402
    STRATA_ORDER,
    THREE_TO_ONE,
    slice_and_validate_pdb_text,
)

ONE_TO_THREE: Dict[str, str] = {v: k for k, v in THREE_TO_ONE.items()}

# Weighted 6-cell allocation plan: (gen_key, weight_share, num_shards)
STRUCT_ALLOC_SPECS: Tuple[Tuple[str, float, int], ...] = (
    ("poet2_struct", 0.28, 2),
    ("esm_if1", 0.24, 2),
    ("dplm2_invfold", 0.18, 2),
    ("esm3", 0.12, 2),
    ("saprot", 0.10, 1),
    ("proteinmpnn", 0.08, 1),
)
STRUCT_WEIGHTS: Dict[str, float] = {g: w for g, w, _ in STRUCT_ALLOC_SPECS}
STRUCT_SHARDS: Dict[str, int] = {g: s for g, _, s in STRUCT_ALLOC_SPECS}
SHARD_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _extract_entry_seq(entry: Dict) -> str:
    return str(entry.get("native_seq") or entry.get("nat_seq") or "").strip().upper()


def normalize_pdb_plddt_scale(pdb_text: str) -> str:
    """Ensure PDB B-factor pLDDT values are on the standard [0, 100] scale.

    HuggingFace `EsmForProteinFolding.output_to_pdb` can emit [0, 1] or [0, 100] depending on
    transformers version; if max CA B-factor <= 1.05, rescale all ATOM B-factors by 100.0.
    """
    ca_bfacs: List[float] = []
    lines = pdb_text.splitlines()
    for line in lines:
        if line.startswith("ATOM  ") and len(line) >= 66 and line[12:16].strip() == "CA":
            try:
                ca_bfacs.append(float(line[60:66].strip()))
            except ValueError:
                continue
    if not ca_bfacs or max(ca_bfacs) > 1.05:
        return pdb_text

    rescaled: List[str] = []
    for line in lines:
        if line.startswith("ATOM  ") and len(line) >= 66:
            try:
                bval = float(line[60:66].strip()) * 100.0
                bval = max(0.0, min(100.0, bval))
                rescaled.append(f"{line[:60]}{bval:6.2f}{line[66:]}")
                continue
            except ValueError:
                pass
        rescaled.append(line)
    return "\n".join(rescaled) + "\n"


def coords_and_plddt_to_pdb(
    bb_coords: np.ndarray,
    plddt: np.ndarray,
    seq: str,
    chain: str = "A",
) -> str:
    """Pure-PyTorch/NumPy fallback PDB serializer from backbone (L, 4, 3) [N, CA, C, O] and pLDDT (L,)."""
    L = len(seq)
    if bb_coords.shape[0] < L:
        raise ValueError(f"Coordinate length {bb_coords.shape[0]} < sequence length {L}")
    pl = np.asarray(plddt[:L], dtype=np.float32)
    if pl.size > 0 and float(np.nanmax(pl)) <= 1.05:
        pl = pl * 100.0
    pl = np.clip(np.nan_to_num(pl, nan=0.0), 0.0, 100.0)

    atom_specs = (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O"))
    out_lines: List[str] = []
    serial = 1
    for i, aa in enumerate(seq):
        res3 = ONE_TO_THREE.get(aa)
        if res3 is None:
            raise ValueError(f"Non-canonical amino acid '{aa}' at pos {i + 1}")
        bf = float(pl[i])
        for a_idx, (aname, elem) in enumerate(atom_specs):
            x, y, z = (float(bb_coords[i, a_idx, 0]), float(bb_coords[i, a_idx, 1]), float(bb_coords[i, a_idx, 2]))
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                raise ValueError(f"Non-finite coordinate at residue {i + 1} atom {aname}")
            out_lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {res3} {chain}{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}           {elem:>2s}"
            )
            serial += 1
    out_lines.append("END")
    return "\n".join(out_lines) + "\n"


def esmfold_outputs_to_pdb(model, outputs, seq: str) -> str:
    """Convert HuggingFace `EsmForProteinFolding` outputs to normalized chain-A PDB text."""
    if hasattr(model, "output_to_pdb"):
        try:
            pdbs = model.output_to_pdb(outputs)
            if pdbs and isinstance(pdbs, (list, tuple)) and pdbs[0]:
                return normalize_pdb_plddt_scale(str(pdbs[0]))
        except Exception:
            pass

    # Pure-PyTorch fallback directly from final-layer backbone positions + per-residue pLDDT
    positions = outputs["positions"][-1, 0].detach().float().cpu().numpy()  # (L, 14|37, 3)
    n_atoms = positions.shape[1]
    # In OpenFold/ESMFold: atom14 = [N, CA, C, O, ...], atom37 = [N, CA, C, CB, O, ...]
    o_idx = 3 if n_atoms == 14 else 4
    bb_coords = positions[:, [0, 1, 2, o_idx], :]

    plddt_t = outputs["plddt"][0].detach().float().cpu().numpy()
    if plddt_t.ndim == 2:
        # Per-atom pLDDT -> take CA (index 1)
        plddt_res = plddt_t[:, 1]
    else:
        plddt_res = plddt_t
    return coords_and_plddt_to_pdb(bb_coords, plddt_res, seq=seq)


def select_stratified_candidates(entries: List[Dict], limit: int) -> List[Dict]:
    """Deterministically sample `limit` entries evenly across strata and length quantiles."""
    if limit <= 0 or len(entries) <= limit:
        return list(entries)

    by_stratum: Dict[str, List[Dict]] = defaultdict(list)
    for e in entries:
        by_stratum[str(e.get("stratum") or "Unknown")].append(e)

    ordered_strata = [s for s in STRATA_ORDER if s in by_stratum] + sorted(
        s for s in by_stratum if s not in STRATA_ORDER
    )
    quotas: Dict[str, int] = {}
    base_q, rem_q = divmod(limit, len(ordered_strata))
    for i, st in enumerate(ordered_strata):
        quotas[st] = min(len(by_stratum[st]), base_q + (1 if i < rem_q else 0))

    shortfall = limit - sum(quotas.values())
    while shortfall > 0:
        progressed = False
        for st in ordered_strata:
            if quotas[st] < len(by_stratum[st]) and shortfall > 0:
                quotas[st] += 1
                shortfall -= 1
                progressed = True
        if not progressed:
            break

    selected: List[Dict] = []
    for st in ordered_strata:
        pool = sorted(
            by_stratum[st],
            key=lambda x: (int(x.get("length") or len(_extract_entry_seq(x))), str(x.get("aux_id") or "")),
        )
        k = quotas[st]
        if k <= 0:
            continue
        if k >= len(pool):
            selected.extend(pool)
            continue
        if k == 1:
            selected.append(pool[len(pool) // 2])
            continue
        used = set()
        idxs: List[int] = []
        for j in range(k):
            cand_idx = int(round(j * (len(pool) - 1) / (k - 1)))
            while cand_idx in used and cand_idx + 1 < len(pool):
                cand_idx += 1
            while cand_idx in used and cand_idx - 1 >= 0:
                cand_idx -= 1
            used.add(cand_idx)
            idxs.append(cand_idx)
        idxs.sort()
        selected.extend(pool[idx] for idx in idxs)
    return selected


def load_qc_caches(cache_path: Path) -> Dict[str, Dict]:
    """Load main QC cache plus any per-shard worker caches (`.shard*.json`)."""
    merged: Dict[str, Dict] = {}
    cand_paths = [cache_path]
    shard_glob = sorted(cache_path.parent.glob(f"{cache_path.stem}.shard*.json"))
    cand_paths.extend(shard_glob)
    for p in cand_paths:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    merged.update(data)
            except Exception as exc:
                print(f"[ESMFold] WARN ignoring corrupt cache {p}: {exc}", file=sys.stderr)
    return merged


def run_esmfold_worker(
    candidates: List[Dict],
    inputs_dir: Path,
    cache_path: Path,
    model_id: str,
    chunk_size: int,
    min_mean_plddt: float,
    max_term_disorder: float,
    plddt_term_bypass: float,
    num_shards: int,
    shard_idx: int,
) -> Dict[str, Dict]:
    """Fold assigned shard of `candidates` using `facebook/esmfold_v1` with atomic checkpointing."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    pdbs_esmfold_dir = inputs_dir / "pdbs_esmfold"
    pdbs_esmfold_dir.mkdir(parents=True, exist_ok=True)

    existing_cache = load_qc_caches(cache_path)
    out_cache_path = (
        cache_path.with_name(f"{cache_path.stem}.shard{shard_idx}.json")
        if num_shards > 1
        else cache_path
    )
    local_cache: Dict[str, Dict] = {}
    if out_cache_path.is_file():
        try:
            loaded = json.loads(out_cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                local_cache.update(loaded)
        except Exception:
            pass

    # Filter out already-evaluated entries (verifying PDB file still exists for valid hits)
    all_pending: List[Dict] = []
    resumed_ok = 0
    resumed_fail = 0
    for item in candidates:
        aid = str(item["aux_id"])
        rec = existing_cache.get(aid)
        if rec is not None:
            if rec.get("valid"):
                pdb_p = pdbs_esmfold_dir / f"{aid}.pdb"
                if pdb_p.is_file() and pdb_p.stat().st_size > 100:
                    resumed_ok += 1
                    continue
            else:
                resumed_fail += 1
                continue
        all_pending.append(item)

    # Sort deterministically by (length, aux_id) and round-robin across GPU shards for balanced wall-clock
    all_pending.sort(key=lambda x: (int(x.get("length") or len(_extract_entry_seq(x))), str(x["aux_id"])))
    shard_pending = [item for i, item in enumerate(all_pending) if (i % num_shards) == shard_idx]

    print(
        f"[ESMFold shard {shard_idx}/{num_shards}] total={len(candidates)}, "
        f"resumed_ok={resumed_ok}, resumed_fail={resumed_fail}, shard_pending={len(shard_pending)}"
    )
    if not shard_pending:
        if num_shards == 1 and existing_cache:
            _atomic_write_json(cache_path, existing_cache)
        return existing_cache if num_shards == 1 else local_cache

    t0 = time.time()
    print(f"[ESMFold shard {shard_idx}/{num_shards}] Loading {model_id} (chunk_size={chunk_size})...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = EsmForProteinFolding.from_pretrained(model_id, low_cpu_mem_usage=True)
    # Official HF ESMFold recipe: fp16 ESM-2 language trunk + fp32 folding structure module
    model.esm = model.esm.half()
    if hasattr(model, "trunk") and hasattr(model.trunk, "set_chunk_size"):
        model.trunk.set_chunk_size(chunk_size)
    model = model.cuda().eval()
    print(f"[ESMFold shard {shard_idx}/{num_shards}] Model loaded in {time.time() - t0:.1f}s.")

    n_ok = 0
    n_fail = 0
    fail_reasons: Counter[str] = Counter()
    since_flush = 0

    for idx_i, item in enumerate(shard_pending, 1):
        aid = str(item["aux_id"])
        seq = _extract_entry_seq(item)
        if not seq:
            meta: Dict[str, object] = {"valid": False, "reason": "empty_seq", "pdb_src": "esmfold_v1"}
            local_cache[aid] = meta
            n_fail += 1
            fail_reasons["empty_seq"] += 1
            continue

        try:
            tok_out = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
            input_ids = tok_out["input_ids"].cuda()
            with torch.no_grad():
                try:
                    outputs = model(input_ids)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if hasattr(model, "trunk") and hasattr(model.trunk, "set_chunk_size"):
                        model.trunk.set_chunk_size(max(16, chunk_size // 2))
                    outputs = model(input_ids)
                    if hasattr(model, "trunk") and hasattr(model.trunk, "set_chunk_size"):
                        model.trunk.set_chunk_size(chunk_size)

            raw_pdb = esmfold_outputs_to_pdb(model, outputs, seq=seq)
            del outputs, input_ids
            # Excised_Domains nat_seq is ALREADY the excised domain sequence -> never slice with parent span!
            clean_pdb, qc_meta = slice_and_validate_pdb_text(
                raw_pdb,
                expected_seq=seq,
                span_start=None,
                span_end=None,
                min_mean_plddt=min_mean_plddt,
                max_term_disorder=max_term_disorder,
                plddt_term_bypass=plddt_term_bypass,
            )
            qc_meta["pdb_src"] = "esmfold_v1"
            if clean_pdb is not None and qc_meta.get("valid"):
                out_pdb = pdbs_esmfold_dir / f"{aid}.pdb"
                _atomic_write_text(out_pdb, clean_pdb)
                qc_meta["pdb_relpath"] = f"pdbs_esmfold/{aid}.pdb"
                n_ok += 1
            else:
                n_fail += 1
                fail_reasons[str(qc_meta.get("reason", "qc_fail"))] += 1
            local_cache[aid] = qc_meta
        except Exception as exc:
            torch.cuda.empty_cache()
            err_tag = type(exc).__name__
            local_cache[aid] = {
                "valid": False,
                "reason": f"esmfold_err:{err_tag}",
                "error": str(exc)[:200],
                "pdb_src": "esmfold_v1",
            }
            n_fail += 1
            fail_reasons[f"esmfold_err:{err_tag}"] += 1
            if n_fail <= 5:
                print(f"[ESMFold shard {shard_idx}] WARN {aid} (L={len(seq)}): {exc}", file=sys.stderr)

        since_flush += 1
        if since_flush >= 10 or idx_i == len(shard_pending):
            if num_shards == 1:
                existing_cache.update(local_cache)
                _atomic_write_json(cache_path, existing_cache)
            else:
                _atomic_write_json(out_cache_path, local_cache)
            since_flush = 0
        if idx_i % 25 == 0 or idx_i == len(shard_pending):
            torch.cuda.empty_cache()
            elapsed = time.time() - t0
            rate = idx_i / max(elapsed, 0.1)
            print(
                f"  [ESMFold s{shard_idx}] {idx_i}/{len(shard_pending)} "
                f"(pass={n_ok}, fail={n_fail}, {rate:.2f} seq/s, {elapsed:.1f}s) "
                f"reasons={dict(fail_reasons)}"
            )

    return existing_cache if num_shards == 1 else local_cache


def _detect_visible_gpu_count() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        devs = [d.strip() for d in cvd.split(",") if d.strip() and d.strip() != "-1"]
        return len(devs)
    try:
        res = subprocess.run(
            ["nvidia-smi", "--list-gpus"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            if lines:
                return len(lines)
    except Exception:
        pass
    try:
        import torch
        return int(torch.cuda.device_count())
    except Exception:
        return 0


def launch_multi_gpu_esmfold(args: argparse.Namespace, n_gpus: int) -> None:
    """Spawn one ESMFold subprocess per visible GPU and merge their QC caches on completion."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        gpu_ids = [d.strip() for d in cvd.split(",") if d.strip() and d.strip() != "-1"]
    else:
        gpu_ids = [str(i) for i in range(n_gpus)]

    num_shards = len(gpu_ids)
    print(f"[ESMFold] Launching {num_shards} parallel GPU workers (GPUs={gpu_ids})...")
    procs: List[Tuple[int, str, subprocess.Popen]] = []
    script_path = Path(__file__).resolve()

    for s_idx, g_id in enumerate(gpu_ids):
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--inputs-dir", str(args.inputs_dir),
            "--out-dir", str(args.out_dir or args.inputs_dir),
            "--cache-file", str(args.cache_file or (args.inputs_dir / ".esmfold_qc_cache_w71.json")),
            "--model-id", str(args.model_id),
            "--chunk-size", str(args.chunk_size),
            "--min-mean-plddt", str(args.min_mean_plddt),
            "--max-term-disorder", str(args.max_term_disorder),
            "--plddt-term-bypass", str(args.plddt_term_bypass),
            "--num-shards", str(num_shards),
            "--shard-idx", str(s_idx),
            "--limit", str(args.limit),
            "--no-allocate",
        ]
        if args.stratified_limit:
            cmd.append("--stratified-limit")
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = g_id
        procs.append((s_idx, g_id, subprocess.Popen(cmd, env=env)))

    failed: List[Tuple[int, int]] = []
    for s_idx, g_id, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((s_idx, rc))
            print(f"[ESMFold] ERROR: worker shard {s_idx} (GPU={g_id}) exited with rc={rc}", file=sys.stderr)

    # Always merge partial shard caches into the main cache so progress is preserved even on failure
    cache_path = args.cache_file or (args.inputs_dir / ".esmfold_qc_cache_w71.json")
    merged_cache = load_qc_caches(cache_path)
    if merged_cache:
        _atomic_write_json(cache_path, merged_cache)
    if failed:
        raise RuntimeError(f"ESMFold multi-GPU folding failed on shards: {failed}")


def _largest_remainder_quotas(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    if total <= 0:
        return {k: 0 for k in weights}
    w_sum = sum(weights.values())
    raw = {k: total * (w / w_sum) for k, w in weights.items()}
    quotas = {k: int(v) for k, v in raw.items()}
    rem = total - sum(quotas.values())
    order = sorted(weights.keys(), key=lambda k: (-(raw[k] - quotas[k]), -weights[k], k))
    for k in order[:rem]:
        quotas[k] += 1
    return quotas


def _normalize_struct_entry(
    raw: Dict,
    pdb_relpath: str,
    pdb_src: str,
    mean_plddt: float,
) -> Dict:
    seq = _extract_entry_seq(raw)
    aid = str(raw["aux_id"])
    acc = str(raw.get("acc") or aid)
    stratum = str(raw.get("stratum") or "Unknown")
    span = str(raw.get("span") or "")
    is_excised = bool(raw.get("is_excised_domain", stratum == "Excised_Domains" and bool(span)))
    sha = str(raw.get("nat_seq_sha256") or seq_sha256(seq))
    return {
        "aux_id": aid,
        "acc": acc,
        "stratum": stratum,
        "is_excised_domain": is_excised,
        "span": span,
        "pdb_relpath": pdb_relpath,
        "pdb_src": pdb_src,
        "length": int(raw.get("length") or len(seq)),
        "mean_plddt": round(float(mean_plddt), 2),
        "native_seq": seq,
        "nat_seq": seq,
        "nat_seq_sha256": sha,
    }


def merge_valid_structures(
    afdb_entries: Sequence[Dict],
    esmfold_candidates: Sequence[Dict],
    qc_cache: Dict[str, Dict],
    inputs_dir: Path,
    min_mean_plddt: float = 70.0,
    verify_pdb_files: bool = True,
) -> Tuple[List[Dict], Dict[str, int]]:
    """Merge valid AFDB entries + passing ESMFold entries, deduplicated by `aux_id`."""
    merged: List[Dict] = []
    seen_aids = set()
    stats = Counter()

    for raw in afdb_entries:
        aid = str(raw["aux_id"])
        if aid in seen_aids:
            continue
        seq = _extract_entry_seq(raw)
        rel = str(raw.get("pdb_relpath") or f"pdbs/{aid}.pdb")
        pdb_p = inputs_dir / rel
        if verify_pdb_files and (not pdb_p.is_file() or pdb_p.stat().st_size <= 100):
            stats["afdb_missing_pdb"] += 1
            continue
        plddt = float(raw.get("mean_plddt") or 80.0)
        if not seq or plddt < min_mean_plddt:
            stats["afdb_filtered"] += 1
            continue
        seen_aids.add(aid)
        merged.append(
            _normalize_struct_entry(
                raw,
                pdb_relpath=rel,
                pdb_src=str(raw.get("pdb_src") or "afdb"),
                mean_plddt=plddt,
            )
        )
        stats["afdb_valid"] += 1

    for raw in esmfold_candidates:
        aid = str(raw["aux_id"])
        if aid in seen_aids:
            stats["esmfold_dup_afdb"] += 1
            continue
        qc = qc_cache.get(aid)
        if not qc or not qc.get("valid"):
            stats["esmfold_failed_or_missing"] += 1
            continue
        plddt = float(qc.get("mean_plddt") or 0.0)
        if plddt < min_mean_plddt:
            stats["esmfold_low_plddt"] += 1
            continue
        rel = str(qc.get("pdb_relpath") or f"pdbs_esmfold/{aid}.pdb")
        pdb_p = inputs_dir / rel
        if verify_pdb_files and (not pdb_p.is_file() or pdb_p.stat().st_size <= 100):
            stats["esmfold_missing_pdb"] += 1
            continue
        seq = _extract_entry_seq(raw)
        if not seq:
            stats["esmfold_empty_seq"] += 1
            continue
        seen_aids.add(aid)
        merged.append(
            _normalize_struct_entry(
                raw,
                pdb_relpath=rel,
                pdb_src="esmfold_v1",
                mean_plddt=plddt,
            )
        )
        stats["esmfold_valid"] += 1

    return merged, dict(stats)


def allocate_structures_weighted_stratified(
    entries: Sequence[Dict],
    weights: Dict[str, float] = STRUCT_WEIGHTS,
) -> Dict[str, List[Dict]]:
    """Deterministically allocate merged structures to the 6 structure cells with weighted shares,
    stratified by `(stratum, source_kind, length_quantile)`.

    Algorithm:
      1. Compute exact global target counts via largest-remainder over `weights`.
      2. Group entries by `(stratum, source_kind)` where `source_kind` is `"esmfold"` vs `"afdb"`,
         and sort each group by `(length, aux_id)`.
      3. Partition per-group quotas proportionally (using residual-preserving largest-remainder so
         per-cell totals match the exact global quotas).
      4. Within each `(stratum, source_kind)` group, walk entries in ascending length order and
         assign each item to the cell `g` with remaining group quota that minimizes
         `(assigned_in_group[g] + 0.5) / group_quota[g]` (smooth weighted interleaving).
         This places every cell's picks at evenly-spaced quantiles across the entire length
         distribution of every stratum and both structure sources!
    """
    gens = list(weights.keys())
    assigned: Dict[str, List[Dict]] = {g: [] for g in gens}
    if not entries:
        return assigned

    # Group by (stratum, source_kind)
    groups: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for e in entries:
        st = str(e.get("stratum") or "Unknown")
        src_k = "esmfold" if str(e.get("pdb_src", "")).lower().startswith("esmfold") else "afdb"
        groups[(st, src_k)].append(e)

    ordered_strata = [s for s in STRATA_ORDER if any(k[0] == s for k in groups)] + sorted(
        {k[0] for k in groups if k[0] not in STRATA_ORDER}
    )
    group_keys: List[Tuple[str, str]] = []
    for st in ordered_strata:
        for src_k in ("afdb", "esmfold"):
            if (st, src_k) in groups:
                group_keys.append((st, src_k))

    # Global exact quotas & residual-preserving per-group quotas
    global_quotas = _largest_remainder_quotas(len(entries), weights)
    remaining_global = dict(global_quotas)
    w_sum = sum(weights.values())
    norm_w = {g: weights[g] / w_sum for g in gens}

    # Maintain running fractional carry so small groups still balance accurately
    carry: Dict[str, float] = {g: 0.0 for g in gens}

    for g_idx, gkey in enumerate(group_keys):
        items = sorted(groups[gkey], key=lambda x: (int(x["length"]), str(x["aux_id"])))
        n_grp = len(items)
        if g_idx == len(group_keys) - 1:
            grp_q = {g: remaining_global[g] for g in gens}
        else:
            desired = {g: n_grp * norm_w[g] + carry[g] for g in gens}
            grp_q = {g: max(0, min(remaining_global[g], int(desired[g]))) for g in gens}
            diff = n_grp - sum(grp_q.values())
            if diff > 0:
                order = sorted(
                    gens,
                    key=lambda g: (-(desired[g] - grp_q[g]), -weights[g], g),
                )
                for g in order:
                    if diff <= 0:
                        break
                    if grp_q[g] < remaining_global[g]:
                        grp_q[g] += 1
                        diff -= 1
            elif diff < 0:
                order = sorted(
                    gens,
                    key=lambda g: ((desired[g] - grp_q[g]), weights[g], g),
                )
                for g in order:
                    if diff >= 0:
                        break
                    if grp_q[g] > 0:
                        grp_q[g] -= 1
                        diff += 1
            for g in gens:
                carry[g] = desired[g] - grp_q[g]
                remaining_global[g] -= grp_q[g]

        # Smooth weighted interleaving along length-sorted items
        placed = {g: 0 for g in gens}
        for item in items:
            best_g = min(
                (g for g in gens if placed[g] < grp_q[g]),
                key=lambda g: ((placed[g] + 0.5) / grp_q[g], -weights[g], g),
            )
            assigned[best_g].append(item)
            placed[best_g] += 1

    return assigned


def shard_entries_stratified(entries: Sequence[Dict], num_shards: int) -> List[List[Dict]]:
    """Split a cell's entries into `num_shards` balanced shards by round-robin over `(stratum, length, aux_id)`."""
    if num_shards <= 1:
        return [list(entries)]
    ordered = sorted(
        entries,
        key=lambda x: (
            STRATA_ORDER.index(x["stratum"]) if x["stratum"] in STRATA_ORDER else 99,
            int(x["length"]),
            str(x["aux_id"]),
        ),
    )
    shards: List[List[Dict]] = [[] for _ in range(num_shards)]
    for i, item in enumerate(ordered):
        shards[i % num_shards].append(item)
    return shards


def write_allocated_shards_and_summary(
    allocated: Dict[str, List[Dict]],
    out_dir: Path,
    merge_stats: Dict[str, int],
    qc_cache: Dict[str, Dict],
    esmfold_total: int,
    afdb_total: int,
) -> Path:
    """Emit `struct_<gen>_w71_<shard>.json` files and `w71_struct_allocation_summary.txt`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_alloc = sum(len(v) for v in allocated.values())

    lines: List[str] = [
        "Wave 7.1 Structure Pool & Weighted 6-Cell Allocation Summary",
        "=" * 76,
        f"AFDB input entries       : {afdb_total:,}",
        f"ESMFold candidate entries: {esmfold_total:,}",
        f"Merge stats              : {merge_stats}",
    ]
    if qc_cache:
        ef_pass = sum(1 for v in qc_cache.values() if v.get("valid"))
        ef_fail = len(qc_cache) - ef_pass
        reasons = Counter(str(v.get("reason", "unknown")) for v in qc_cache.values() if not v.get("valid"))
        lines.append(f"ESMFold QC cache         : total={len(qc_cache):,}, pass={ef_pass:,}, fail={ef_fail:,}, fail_reasons={dict(reasons)}")

    lines.extend([
        "",
        f"{'Cell':<16} | {'Target':>6} | {'Actual':>6} | {'Count':>5} | {'AFDB':>5} | {'ESMF':>5} | {'Shards':>6} | {'Len Q25/Med/Q75':>17}",
        "-" * 88,
    ])

    stratum_totals: Counter[str] = Counter()
    for gen_key, share, n_shards in STRUCT_ALLOC_SPECS:
        items = allocated.get(gen_key, [])
        shards = shard_entries_stratified(items, n_shards)
        for s_i, shard_items in enumerate(shards):
            sfx = SHARD_LETTERS[s_i]
            out_json = out_dir / f"struct_{gen_key}_w71_{sfx}.json"
            _atomic_write_json(out_json, shard_items)

        n_c = len(items)
        act_share = (n_c / total_alloc) if total_alloc > 0 else 0.0
        n_ef = sum(1 for e in items if str(e.get("pdb_src", "")).lower().startswith("esmfold"))
        n_af = n_c - n_ef
        if items:
            lens = np.array([int(e["length"]) for e in items], dtype=np.float32)
            q25, med, q75 = np.percentile(lens, [25, 50, 75])
            len_str = f"{q25:4.0f} / {med:4.0f} / {q75:4.0f}"
        else:
            len_str = "n/a"
        lines.append(
            f"{gen_key:<16} | {share:>6.2%} | {act_share:>6.2%} | {n_c:>5} | {n_af:>5} | {n_ef:>5} | {n_shards:>6} | {len_str:>17}"
        )
        for e in items:
            stratum_totals[str(e["stratum"])] += 1

    lines.append("-" * 88)
    lines.append(f"{'TOTAL':<16} | {1.0:>6.2%} | {1.0 if total_alloc else 0.0:>6.2%} | {total_alloc:>5}")
    lines.append("")
    lines.append("Per-Cell Stratum Breakdown:")
    present_strata = [s for s in STRATA_ORDER if stratum_totals[s] > 0] + sorted(
        s for s in stratum_totals if s not in STRATA_ORDER
    )
    hdr = f"  {'Cell':<16} | " + " | ".join(f"{st[:14]:>14}" for st in present_strata)
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for gen_key, _, _ in STRUCT_ALLOC_SPECS:
        st_c = Counter(str(e["stratum"]) for e in allocated.get(gen_key, []))
        row = f"  {gen_key:<16} | " + " | ".join(f"{st_c.get(st, 0):>14}" for st in present_strata)
        lines.append(row)

    summary_txt = "\n".join(lines) + "\n"
    summary_path = out_dir / "w71_struct_allocation_summary.txt"
    _atomic_write_text(summary_path, summary_txt)
    print("\n" + summary_txt)
    return summary_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Wave 7.1 ESMFold GPU Folding + Weighted Stratified 6-Cell Structure Allocator."
    )
    ap.add_argument(
        "--inputs-dir",
        type=Path,
        default=ROUND2_DIR / "inputs_cache" / "wave71",
        help="Directory containing afdb_ready_w71.json, esmfold_candidates_w71.json, and pdbs/",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for struct_<gen>_w71_<shard>.json & summary (default: --inputs-dir)",
    )
    ap.add_argument(
        "--cache-file",
        type=Path,
        default=None,
        help="Path to incremental ESMFold QC cache JSON (default: <inputs-dir>/.esmfold_qc_cache_w71.json)",
    )
    ap.add_argument("--model-id", type=str, default="facebook/esmfold_v1")
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--min-mean-plddt", type=float, default=70.0)
    ap.add_argument("--max-term-disorder", type=float, default=0.50)
    ap.add_argument(
        "--plddt-term-bypass",
        type=float,
        default=70.0,
        help="Bypass terminal disorder rejection when mean_plddt >= this value (default 70.0 matching Track 1A)",
    )
    ap.add_argument("--gpu-id", type=int, default=None, help="Pin CUDA_VISIBLE_DEVICES to a single GPU index")
    ap.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help="Number of GPU worker shards (0 = auto-launch across all visible CUDA GPUs)",
    )
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index when --num-shards > 0")
    ap.add_argument("--skip-esmfold", action="store_true", help="Skip GPU folding; merge existing cache + AFDB and allocate")
    ap.add_argument("--no-allocate", action="store_true", help="Run folding worker only; skip final shard allocation")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on ESMFold candidates (canary / smoke test)")
    ap.add_argument("--afdb-limit", type=int, default=0, help="Optional limit on AFDB ready entries (canary / smoke test)")
    ap.add_argument("--stratified-limit", action="store_true", help="Sample --limit/--afdb-limit evenly across strata & lengths")
    ap.add_argument("--allow-missing-pdbs", action="store_true", help="Skip on-disk PDB existence check (tests only)")
    args = ap.parse_args()

    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    inputs_dir = args.inputs_dir.resolve()
    out_dir = (args.out_dir or inputs_dir).resolve()
    cache_path = (args.cache_file or (inputs_dir / ".esmfold_qc_cache_w71.json")).resolve()

    afdb_json = inputs_dir / "afdb_ready_w71.json"
    esmfold_json = inputs_dir / "esmfold_candidates_w71.json"

    afdb_entries: List[Dict] = json.loads(afdb_json.read_text(encoding="utf-8")) if afdb_json.is_file() else []
    esmfold_candidates: List[Dict] = json.loads(esmfold_json.read_text(encoding="utf-8")) if esmfold_json.is_file() else []

    if args.limit > 0 and esmfold_candidates:
        esmfold_candidates = (
            select_stratified_candidates(esmfold_candidates, args.limit)
            if args.stratified_limit
            else esmfold_candidates[: args.limit]
        )
    if args.afdb_limit > 0 and afdb_entries:
        afdb_entries = (
            select_stratified_candidates(afdb_entries, args.afdb_limit)
            if args.stratified_limit
            else afdb_entries[: args.afdb_limit]
        )

    if not args.skip_esmfold and esmfold_candidates:
        if args.num_shards == 0:
            n_gpus = _detect_visible_gpu_count()
            if n_gpus > 1 and args.gpu_id is None:
                launch_multi_gpu_esmfold(args, n_gpus)
            else:
                run_esmfold_worker(
                    candidates=esmfold_candidates,
                    inputs_dir=inputs_dir,
                    cache_path=cache_path,
                    model_id=args.model_id,
                    chunk_size=args.chunk_size,
                    min_mean_plddt=args.min_mean_plddt,
                    max_term_disorder=args.max_term_disorder,
                    plddt_term_bypass=args.plddt_term_bypass,
                    num_shards=1,
                    shard_idx=0,
                )
        else:
            if not (0 <= args.shard_idx < args.num_shards):
                raise ValueError(f"Invalid --shard-idx {args.shard_idx} for --num-shards {args.num_shards}")
            run_esmfold_worker(
                candidates=esmfold_candidates,
                inputs_dir=inputs_dir,
                cache_path=cache_path,
                model_id=args.model_id,
                chunk_size=args.chunk_size,
                min_mean_plddt=args.min_mean_plddt,
                max_term_disorder=args.max_term_disorder,
                plddt_term_bypass=args.plddt_term_bypass,
                num_shards=args.num_shards,
                shard_idx=args.shard_idx,
            )

    if args.no_allocate:
        return

    qc_cache = load_qc_caches(cache_path)
    if qc_cache:
        _atomic_write_json(cache_path, qc_cache)

    merged, merge_stats = merge_valid_structures(
        afdb_entries=afdb_entries,
        esmfold_candidates=esmfold_candidates,
        qc_cache=qc_cache,
        inputs_dir=inputs_dir,
        min_mean_plddt=args.min_mean_plddt,
        verify_pdb_files=(not args.allow_missing_pdbs),
    )
    if not merged:
        raise RuntimeError(
            f"0 valid structures available after AFDB+ESMFold merge in {inputs_dir} (stats={merge_stats})"
        )

    allocated = allocate_structures_weighted_stratified(merged, weights=STRUCT_WEIGHTS)
    write_allocated_shards_and_summary(
        allocated=allocated,
        out_dir=out_dir,
        merge_stats=merge_stats,
        qc_cache=qc_cache,
        esmfold_total=len(esmfold_candidates),
        afdb_total=len(afdb_entries),
    )


if __name__ == "__main__":
    main()
