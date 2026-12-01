#!/usr/bin/env python3
"""Wave 4 protein sequence generators on continuous Q(L) draws and matched conditioning.

Models supported via --model:
  - poet2   : OpenProteinAI/PoET-2 (182M, poet-2.ckpt; base uncond / homolog / AFDB struct)
  - progen3 : Profluent-Bio/progen3-762m (MoE CLM+GLM; base uncond / 50% GLM infill)
  - dayhoff : microsoft/Dayhoff-170m-UR90 (uncond) & Dayhoff-3b-GR-HM-c (homolog)
  - lcplm   : Nugkta/bgcbench-lcplm (752M BiMamba-S MLM; strictly 50% masked-span infill)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA,
    CANONICAL_AA_STR,
    MAX_LEN,
    MIN_LEN,
    MemorizationFilter,
    get_afdb_pool,
    get_target_lengths_and_seed,
    is_valid_synthetic_seq,
    match_target_lengths,
    parse_fasta,
    pilot_seed_offset,
    resolve_input_path,
    resolve_or_fetch_afdb_pdb,
    sample_target_lengths,
    save_fasta,
    tag_header,
    window_sort,
)


def _resolve_lengths_and_seed(
    manifest: Dict,
    model_key: str,
    default_seed_base: int,
    target: int,
    pilot: bool,
    tag: str,
    cfg: Dict,
) -> Tuple[List[int], int]:
    """Return (target_lengths, seed), drawing fresh i.i.d. Q(L) lengths when requested or for w5_*/w55_* cells."""
    if pilot and (cfg.get("fresh_lengths") or str(tag).startswith(("w5_", "w55_"))):
        seeds = manifest.get("seeds") or {}
        base_seed = int(seeds[model_key]) if model_key in seeds else int(default_seed_base)
        seed = base_seed + pilot_seed_offset(tag)
        pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
        return sample_target_lengths(pmf, target, seed=seed + 31), seed
    return get_target_lengths_and_seed(manifest, model_key, default_seed_base, target, pilot, tag)

POET2_CKPT_URL = "https://zenodo.org/records/16815645/files/poet-2.ckpt?download=1"

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def _parse_pdb_backbone(pdb_path: Path, expected_seq: Optional[str] = None):
    """Extract N-CA-C coordinates (L, 3, 3), CA pLDDT (L,), and 1-letter sequence from chain A."""
    import numpy as np

    residues: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float]]] = {}
    res_order: List[Tuple[str, str]] = []
    res_names: Dict[Tuple[str, str], str] = {}
    target_chain: Optional[str] = None

    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            chain_id = line[21]
            if target_chain is None:
                target_chain = chain_id
            elif chain_id != target_chain:
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("N", "CA", "C"):
                continue
            alt_loc = line[16]
            if alt_loc not in (" ", "A"):
                continue
            res_name = line[17:20].strip()
            if res_name not in AA3_TO_1:
                continue
            res_seq = line[22:27].strip()
            key = (chain_id, res_seq)
            if key not in residues:
                residues[key] = {}
                res_order.append(key)
                res_names[key] = AA3_TO_1[res_name]
            if atom_name not in residues[key]:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bfac = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 100.0
                residues[key][atom_name] = (x, y, z, bfac)

    L = len(res_order)
    if L == 0:
        return None
    seq_chars = [res_names[k] for k in res_order]
    seq_str = "".join(seq_chars)
    if expected_seq and seq_str != expected_seq:
        return None

    atomx = np.full((L, 3, 3), np.nan, dtype=np.float32)
    plddt = np.full((L,), np.nan, dtype=np.float32)
    atom_idx = {"N": 0, "CA": 1, "C": 2}
    for i, k in enumerate(res_order):
        r = residues[k]
        for aname, idx in atom_idx.items():
            if aname in r:
                x, y, z, b = r[aname]
                atomx[i, idx] = (x, y, z)
                if aname == "CA":
                    plddt[i] = b
    return atomx, plddt, seq_str


def _ensure_poet2_ckpt(ckpt_path: Path) -> Path:
    if ckpt_path.is_file() and ckpt_path.stat().st_size > 100_000_000:
        return ckpt_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(f".ckpt.{os.getpid()}.tmp")
    print(f"[PoET-2] Downloading poet-2.ckpt from {POET2_CKPT_URL} -> {ckpt_path} ...")
    req = urllib.request.Request(POET2_CKPT_URL, headers={"User-Agent": "pangram-bio/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(ckpt_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return ckpt_path


def run_poet2(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    if protocol not in ("base", "homolog", "struct"):
        raise ValueError(f"PoET-2 supports --protocol base | homolog | struct (got '{protocol}')")

    temp = float(cfg.get("temp", 1.0))
    top_k = int(cfg.get("top_k", 0))
    top_p = float(cfg.get("top_p", 0.95))
    poet2_repo = cfg.get("poet2_repo")
    if poet2_repo and Path(poet2_repo).exists():
        src_dir = Path(poet2_repo) / "src"
        sys.path.insert(0, str(src_dir if src_dir.exists() else poet2_repo))

    if protocol == "struct":
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        try:
            import torch._dynamo
            torch._dynamo.config.disable = True
        except Exception:
            pass

    from poet_2.alphabet.sparse_uniref_cluster2 import Alphabet
    import poet_2.models.modules.embedding as _p2_emb
    import poet_2.models.modules.transformer_rotary as _p2_tr
    if getattr(_p2_emb, "apply_rotary_emb", None) is not None:
        _p2_emb.FLASH_ROTARY_AVAILABLE = True
        _p2_tr.FLASH_ROTARY_AVAILABLE = True
    from poet_2.models import poet_2_helpers as helpers

    out_names = {"base": "PoET-2.fasta", "homolog": "PoET-2_homolog.fasta", "struct": "PoET-2_struct.fasta"}
    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / out_names[protocol]
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[PoET-2] Already complete at {out_file}")
        return

    t0 = time.time()
    m_path = manifest.get("_manifest_path")
    target_lengths, seed = _resolve_lengths_and_seed(
        manifest, "PoET-2", 202613, target, pilot, tag, cfg
    )
    torch.manual_seed(seed)
    rng = random.Random(seed)
    ref_fasta = resolve_input_path(
        manifest.get("ref_memorization_fasta"), m_path, ("sprot_nonviral_50_500.fasta",)
    )
    mem_filter = MemorizationFilter(ref_fasta)

    ckpt_path = _ensure_poet2_ckpt(
        Path(cfg.get("poet2_ckpt") or os.path.expanduser("~/plm_gen/inputs/poet2/poet-2.ckpt"))
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Running PoET-2 ({ckpt_path.name}) protocol={protocol} T={temp} top_k={top_k} top_p={top_p} ===")
    model = helpers.load_model(path=ckpt_path, device=device)
    model.eval()
    alphabet = Alphabet()
    stop_tok = int(alphabet.stop_token)
    gap_tok = int(alphabet.gap_token)
    start_tok = int(alphabet.start_token)

    def decode_rows(
        seq_tensor, min_len: int = MIN_LEN, max_len: int = MAX_LEN, accept_gap_stop: bool = False
    ) -> List[str]:
        out: List[str] = []
        for row in seq_tensor.tolist():
            body = row[1:]  # skip leading '$' start_token
            end_positions = [body.index(stop_tok)] if stop_tok in body else []
            if accept_gap_stop and gap_tok in body:
                end_positions.append(body.index(gap_tok))
            if not end_positions:
                continue
            stop_idx = min(end_positions)
            toks = body[:stop_idx]
            if not (min_len <= len(toks) <= max_len):
                continue
            if any(t >= 20 or t < 0 for t in toks):
                continue
            s = "".join(chr(int(alphabet.chars[t])) for t in toks)
            if len(s) == len(toks) and all(c in CANONICAL_AA for c in s):
                out.append(s)
        return out

    candidates: List[Tuple[str, str]] = []
    seen = set()
    mem_hits = 0

    if protocol == "base":
        memory, _ = helpers.compute_memory(model=model, prompts=[[]])
        batch_size = 32
        goal = (
            max(int(target * 2.2), target + 220)
            if (pilot and target >= 300)
            else (max(int(target * 4.0), target + 400) if pilot else target * 4)
        )
        iters = 0
        max_iters = max(400, goal // 6)
        while len(candidates) < goal and iters < max_iters:
            iters += 1
            input_ids = torch.full((batch_size, 1), start_tok, dtype=torch.long, device=device)
            with torch.inference_mode():
                _, sequences, _, _ = model.generate(
                    input_ids=input_ids,
                    seqid=None,
                    memory=memory,
                    self_prompt=None,
                    plddt=None,
                    s3di=None,
                    atomx=None,
                    atomb=None,
                    ys_ref_values=None,
                    max_length=MAX_LEN + 2,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temp,
                    force_consistent=False,
                )
            for s in decode_rows(sequences):
                if not is_valid_synthetic_seq(s) or s in seen:
                    continue
                if mem_filter.is_memorized(s):
                    mem_hits += 1
                    continue
                seen.add(s)
                meta = f"model=PoET-2_182M protocol=base T={temp} topk={top_k} topp={top_p}"
                candidates.append((tag_header(meta, tag), s))
            if iters % 5 == 0 or len(candidates) >= goal:
                print(f"[PoET-2 base] Candidates={len(candidates)}/{goal} (mem={mem_hits}, {time.time() - t0:.1f}s)")

        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
        save_fasta(out_file, "PoET2", selected)
        print(f"[DONE] Saved {len(selected)} PoET-2 base sequences to {out_file}")
        return

    if protocol == "homolog":
        if cfg.get("clusters_json"):
            clusters_path = resolve_input_path(cfg["clusters_json"], m_path)
        else:
            clusters_path = resolve_input_path(
                manifest.get("protmamba_clusters_json"), m_path, ("protmamba_clusters.json",)
            )
        clusters_data = json.loads(Path(clusters_path).read_text(encoding="utf-8"))
        rng.shuffle(clusters_data)
        if pilot:
            cluster_goal = (
                max(int(target * 1.35), target + 120)
                if target >= 400
                else max(int(target * 1.8), target + 160)
            )
            cluster_goal = min(cluster_goal, len(clusters_data))
        else:
            cluster_goal = len(clusters_data)
        reps = 4

        for idx_c, item in enumerate(clusters_data):
            if len(candidates) >= cluster_goal:
                break
            cid = item["cluster_id"]
            homologs = [s for s in item["homologs"] if all(c in CANONICAL_AA for c in s)]
            rng.shuffle(homologs)
            packed: List[helpers.NamedInput] = []
            tok_budget = 0
            for s in homologs:
                if tok_budget + len(s) + 2 > 4096 and tok_budget >= 300:
                    break
                packed.append(helpers.NamedInput(s.encode()))
                tok_budget += len(s) + 2
            if not packed:
                continue

            memory, _ = helpers.compute_memory(model=model, prompts=[packed])
            input_ids = torch.full((reps, 1), start_tok, dtype=torch.long, device=device)
            with torch.inference_mode():
                _, sequences, _, _ = model.generate(
                    input_ids=input_ids,
                    seqid=None,
                    memory=memory,
                    self_prompt=None,
                    plddt=None,
                    s3di=None,
                    atomx=None,
                    atomb=None,
                    ys_ref_values=None,
                    max_length=MAX_LEN + 2,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temp,
                    force_consistent=False,
                )
            for s in decode_rows(sequences):
                if not is_valid_synthetic_seq(s) or s in seen:
                    continue
                if mem_filter.is_memorized(s):
                    mem_hits += 1
                    continue
                seen.add(s)
                meta = f"model=PoET-2_182M protocol=homolog ctx={cid} n_ctx={len(packed)} T={temp} topp={top_p}"
                candidates.append((tag_header(meta, tag), s))
                break

            if (idx_c + 1) % 25 == 0:
                print(
                    f"[PoET-2 homolog] Clusters {idx_c + 1}/{len(clusters_data)} -> "
                    f"{len(candidates)} candidates (mem={mem_hits}, {time.time() - t0:.1f}s)"
                )

        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="ctx=")
        save_fasta(out_file, "PoET2", selected)
        print(f"[DONE] Saved {len(selected)} PoET-2 homolog sequences to {out_file}")
        return

    # protocol == "struct" (AFDB monomer inverse folding)
    if cfg.get("afdb_json"):
        afdb_path = resolve_input_path(cfg["afdb_json"], m_path)
        if afdb_path is None or not Path(afdb_path).exists():
            raise FileNotFoundError(f"--afdb-json file not found: {cfg['afdb_json']}")
        pool = json.loads(Path(afdb_path).read_text(encoding="utf-8"))
        rng.shuffle(pool)
        print(f"[PoET-2 struct] Loaded {len(pool)} disjoint AFDB monomers from {Path(afdb_path).name}")
    else:
        pool = get_afdb_pool(manifest, "PoET-2", rng)
    if cfg.get("exclude_accs"):
        excl_path = resolve_input_path(cfg["exclude_accs"], m_path)
        if excl_path is None or not Path(excl_path).exists():
            raise FileNotFoundError(f"--exclude-accs file not found: {cfg['exclude_accs']}")
        excl_set = {
            line.strip().replace("AF-", "").strip()
            for line in Path(excl_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        before_n = len(pool)
        pool = [e for e in pool if str(e["acc"]).replace("AF-", "").strip() not in excl_set]
        print(f"[PoET-2 struct] Excluded {before_n - len(pool)} accessions ({len(pool)} remaining)")
    if pilot:
        used_p = set()
        matched_pool: List[Dict] = []
        by_len_p: Dict[int, List[int]] = {}
        for i_p, ep in enumerate(pool):
            by_len_p.setdefault(int(ep["length"]), []).append(i_p)
        for t_len in target_lengths:
            picked_i = None
            for d_l in range(0, 15):
                for cl in ([t_len] if d_l == 0 else [t_len - d_l, t_len + d_l]):
                    bkt = by_len_p.get(cl)
                    while bkt:
                        cand_i = bkt.pop()
                        if cand_i not in used_p:
                            picked_i = cand_i
                            break
                    if picked_i is not None:
                        break
                if picked_i is not None:
                    break
            if picked_i is not None:
                used_p.add(picked_i)
                matched_pool.append(pool[picked_i])
        reserve = [pool[i_p] for i_p in range(len(pool)) if i_p not in used_p]
        pool = matched_pool + reserve[: max(100, target)]
        prefetch_entries = []
        prefetch_seen = set()
        for e in pool[: min(len(pool), target + 80)]:
            acc_e = str(e["acc"])
            if acc_e not in prefetch_seen:
                prefetch_seen.add(acc_e)
                prefetch_entries.append(e)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            list(ex.map(lambda e: resolve_or_fetch_afdb_pdb(e, m_path, "PoET-2"), prefetch_entries))
    pilot_cap = target + 10
    accepted_accs = set()

    for idx_e, entry in enumerate(pool):
        if pilot and len(candidates) >= pilot_cap:
            break
        acc = entry["acc"]
        if acc in accepted_accs:
            continue
        pdb_p = resolve_or_fetch_afdb_pdb(entry, m_path, "PoET-2")
        if pdb_p is None:
            continue
        parsed = _parse_pdb_backbone(pdb_p, expected_seq=entry.get("native_seq"))
        if parsed is None:
            continue
        atomx, plddt, wt = parsed
        L = len(wt)
        if not (MIN_LEN <= L <= MAX_LEN):
            continue

        q = helpers.NamedInput(sequence=(b"X" * L), plddt=plddt, atomx=atomx).enforce()
        memory, ys_ref = helpers.compute_memory(model=model, prompts=[[q]])
        tok = helpers.tokenize_seqs([q], device=device)

        for _attempt in range(3):
            input_ids = torch.full((1, 1), start_tok, dtype=torch.long, device=device)
            with torch.inference_mode():
                _, sequences, _, _ = model.generate(
                    input_ids=input_ids,
                    seqid=None,
                    memory=memory,
                    self_prompt=tok["seqs"].squeeze(0),
                    plddt=tok["plddts"].squeeze(0),
                    s3di=tok["s3dis"].squeeze(0),
                    atomx=tok["atomxs"].squeeze(0),
                    atomb=tok["atombs"].squeeze(0),
                    ys_ref_values=ys_ref,
                    max_length=L + 2,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temp,
                    force_consistent=True,
                    fast=False,
                )
            decs = decode_rows(sequences, min_len=L, max_len=L, accept_gap_stop=True)
            if not decs:
                continue
            s = decs[0]
            rec = sum(a == b for a, b in zip(s, wt)) / L
            if rec >= 0.90 or not is_valid_synthetic_seq(s) or s in seen:
                continue
            if mem_filter.is_memorized(s):
                mem_hits += 1
                continue
            seen.add(s)
            accepted_accs.add(acc)
            meta = f"model=PoET-2_182M protocol=struct pdb=AF-{acc} T={temp} topp={top_p} rec={rec:.2f} target_L={L}"
            candidates.append((tag_header(meta, tag), s))
            break

        if (idx_e + 1) % 5 == 0:
            print(
                f"[PoET-2 struct] Processed {idx_e + 1}/{len(pool)} -> "
                f"{len(candidates)} valid (mem={mem_hits}, {time.time() - t0:.1f}s)"
            )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="pdb=")
    save_fasta(out_file, "PoET2", selected)
    print(f"[DONE] Saved {len(selected)} PoET-2 struct sequences to {out_file}")


def run_progen3(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    from copy import deepcopy
    import torch
    from progen3.generator import ProGen3Generator
    from progen3.modeling import ProGen3ForCausalLM

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    if protocol not in ("base", "infill"):
        raise ValueError(f"ProGen3 supports --protocol base or infill (got '{protocol}')")

    model_id = cfg.get("progen3_id") or "Profluent-Bio/progen3-762m"
    temps = cfg.get("temps") or [float(cfg.get("temp", 0.9))]
    top_p = float(cfg.get("top_p", 0.95))
    short_tag = model_id.split("/")[-1]

    out_file = (
        Path(cfg["pilot_out"])
        if pilot
        else out_dir / ("ProGen3_infill.fasta" if protocol == "infill" else "ProGen3.fasta")
    )
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProGen3] Already complete at {out_file}")
        return

    t0 = time.time()
    m_path = manifest.get("_manifest_path")
    target_lengths, seed = _resolve_lengths_and_seed(
        manifest, "ProGen3", 202614, target, pilot, tag, cfg
    )
    torch.manual_seed(seed)
    rng = random.Random(seed)

    ref_fasta = resolve_input_path(
        manifest.get("ref_memorization_fasta"), m_path, ("sprot_nonviral_50_500.fasta",)
    )
    mem_filter = MemorizationFilter(ref_fasta)
    print(f"=== Running ProGen3 ({model_id}) protocol={protocol} temps={temps} top_p={top_p} ===")

    model = ProGen3ForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    generator = ProGen3Generator(
        model=model,
        max_batch_tokens=32768,
        temperature=float(temps[0]),
        top_p=top_p,
    )

    candidates: List[Tuple[str, str]] = []
    seen = set()
    mem_hits = 0

    if protocol == "base":
        goal = (
            max(int(target * 3.2), target + 320)
            if (pilot and target >= 300)
            else (max(int(target * 4.0), target + 400) if pilot else target * 4)
        )
        per_call = 64
        max_calls = max(200, goal // 12)
        calls = 0
        while len(candidates) < goal and calls < max_calls:
            calls += 1
            t_val = float(rng.choice(temps))
            gc = deepcopy(generator.default_gen_config)
            gc.temperature = t_val
            gc.top_p = top_p
            for res in generator.generate(
                prompt="1",
                num_sequences=per_call,
                min_new_tokens=MIN_LEN,
                max_new_tokens=MAX_LEN,
                gen_config=gc,
            ):
                s = res.sequence
                if not s or not (MIN_LEN <= len(s) <= MAX_LEN):
                    continue
                if not is_valid_synthetic_seq(s) or s in seen:
                    continue
                if mem_filter.is_memorized(s):
                    mem_hits += 1
                    continue
                seen.add(s)
                meta = f"model={short_tag} protocol=base T={t_val} topp={top_p}"
                candidates.append((tag_header(meta, tag), s))
            if calls % 4 == 0 or len(candidates) >= goal:
                print(f"[ProGen3 base] Candidates={len(candidates)}/{goal} (mem={mem_hits}, {time.time() - t0:.1f}s)")

        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
        save_fasta(out_file, "ProGen3", selected)
        print(f"[DONE] Saved {len(selected)} ProGen3 base sequences to {out_file}")
        return

    # protocol == "infill": 50% middle-span GLM infilling on natural_disjoint_fasta
    nat_path = resolve_input_path(
        cfg.get("infill_fasta") or manifest.get("natural_disjoint_fasta"),
        m_path,
        ("Natural_SwissProt_Disjoint.fasta",),
    )
    donors = [
        (h.split()[0], s)
        for h, s in parse_fasta(nat_path)
        if MIN_LEN <= len(s) <= MAX_LEN and all(c in CANONICAL_AA for c in s)
    ]
    rng.shuffle(donors)
    pilot_cap = max(int(target * 1.8), target + 140)
    infill_frac = float(cfg.get("infill_frac", 0.5))

    for idx_d, (acc, seq) in enumerate(donors):
        if pilot and len(candidates) >= pilot_cap:
            break
        L = len(seq)
        M = max(20, int(round(infill_frac * L)))
        s_pos = (L - M) // 2
        e_pos = s_pos + M
        prompt = f"1{seq}[GLM]{s_pos}-{e_pos}-{M}"

        t_val = float(rng.choice(temps))
        gc = deepcopy(generator.default_gen_config)
        gc.temperature = t_val
        gc.top_p = top_p

        for res in generator.generate(
            prompt=prompt,
            num_sequences=4,
            min_new_tokens=max(10, int(0.8 * M)),
            max_new_tokens=int(1.25 * M) + 5,
            gen_config=gc,
        ):
            out = res.sequence
            if not out or out == seq or not (MIN_LEN <= len(out) <= MAX_LEN):
                continue
            if not is_valid_synthetic_seq(out) or out in seen:
                continue
            tail_len = L - e_pos
            gen_span = out[s_pos : len(out) - tail_len]
            if len(gen_span) >= 40 and mem_filter.is_memorized(gen_span):
                mem_hits += 1
                continue
            seen.add(out)
            meta = (
                f"model={short_tag} protocol=infill infill_frac={infill_frac} "
                f"src={acc} span={s_pos}:{e_pos} T={t_val} topp={top_p} target_L={len(out)}"
            )
            candidates.append((tag_header(meta, tag), out))
            break

        if (idx_d + 1) % 25 == 0:
            print(
                f"[ProGen3 infill] Donors {idx_d + 1}/{len(donors)} -> "
                f"{len(candidates)} valid (mem={mem_hits}, {time.time() - t0:.1f}s)"
            )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="src=")
    save_fasta(out_file, "ProGen3", selected)
    print(f"[DONE] Saved {len(selected)} ProGen3 infill sequences to {out_file}")


def run_dayhoff(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, SuppressTokensLogitsProcessor

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    if protocol not in ("base", "homolog"):
        raise ValueError(f"Dayhoff supports --protocol base or homolog (got '{protocol}')")

    default_id = (
        "microsoft/Dayhoff-3b-GR-HM-c" if protocol == "homolog" else "microsoft/Dayhoff-170m-UR90"
    )
    model_id = cfg.get("dayhoff_id") or default_id
    if protocol == "homolog" and "HM" not in model_id:
        raise ValueError(f"Dayhoff model '{model_id}' does not support homolog conditioning (need *-HM*).")

    temp = float(cfg.get("temp", 1.0))
    top_p = float(cfg.get("top_p", 1.0))
    min_p = float(cfg.get("min_p", 0.0))
    short_tag = model_id.split("/")[-1]

    out_file = (
        Path(cfg["pilot_out"])
        if pilot
        else out_dir / ("Dayhoff_homolog.fasta" if protocol == "homolog" else "Dayhoff.fasta")
    )
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[Dayhoff] Already complete at {out_file}")
        return

    t0 = time.time()
    m_path = manifest.get("_manifest_path")
    target_lengths, seed = _resolve_lengths_and_seed(
        manifest, "Dayhoff", 202615, target, pilot, tag, cfg
    )
    torch.manual_seed(seed)
    rng = random.Random(seed)

    ref_fasta = resolve_input_path(
        manifest.get("ref_memorization_fasta"), m_path, ("sprot_nonviral_50_500.fasta",)
    )
    mem_filter = MemorizationFilter(ref_fasta)
    print(f"=== Running Dayhoff ({model_id}) protocol={protocol} T={temp} top_p={top_p} min_p={min_p} ===")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        .cuda()
        .eval()
    )

    START = "@"
    STOP = "*"
    SEP = "/"
    START_UL = "{"

    def tok_id(ch: str) -> int:
        alphabet = getattr(tok, "alphabet", None)
        if alphabet is not None and ch in alphabet:
            return alphabet.index(ch)
        return int(tok.convert_tokens_to_ids(ch))

    eos_char = SEP if protocol == "homolog" else STOP
    eos_id = tok_id(eos_char)
    vocab_size = max(len(getattr(tok, "alphabet", None) or tok), int(getattr(model.config, "vocab_size", 0)))
    allowed_ids = {tok_id(aa) for aa in CANONICAL_AA_STR} | {eos_id}
    sup = SuppressTokensLogitsProcessor(
        [t for t in range(vocab_size) if t not in allowed_ids], device="cuda"
    )

    gen_kwargs = dict(
        do_sample=True,
        temperature=temp,
        min_new_tokens=MIN_LEN,
        max_new_tokens=MAX_LEN + 2,
        num_beams=1,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
        logits_processor=[sup],
        use_cache=True,
    )
    if top_p < 1.0:
        gen_kwargs["top_p"] = top_p
    if min_p > 0.0:
        gen_kwargs["min_p"] = min_p

    candidates: List[Tuple[str, str]] = []
    seen = set()
    mem_hits = 0

    if protocol == "base":
        prompt_ids = tok(START, return_tensors="pt", return_token_type_ids=False)["input_ids"].cuda()
        batch_size = 128 if "3b" not in model_id.lower() else 32
        prompt_batch = prompt_ids.repeat(batch_size, 1)
        prompt_len = prompt_batch.shape[1]
        goal = (
            max(int(target * 2.2), target + 220)
            if (pilot and target >= 300)
            else (max(int(target * 3.0), target + 300) if pilot else target * 4)
        )
        batch_idx = 0
        max_batches = max(300, goal // 16)

        while len(candidates) < goal and batch_idx < max_batches:
            batch_idx += 1
            with torch.no_grad():
                out = model.generate(prompt_batch, **gen_kwargs)
            for row in out[:, prompt_len:].tolist():
                if eos_id not in row:
                    continue
                stop_pos = row.index(eos_id)
                s = "".join(
                    ch for ch in tok.decode(row[:stop_pos], skip_special_tokens=False).replace(" ", "")
                    if ch in CANONICAL_AA
                )
                if len(s) != stop_pos or not (MIN_LEN <= len(s) <= MAX_LEN):
                    continue
                if not is_valid_synthetic_seq(s) or s in seen:
                    continue
                if mem_filter.is_memorized(s):
                    mem_hits += 1
                    continue
                seen.add(s)
                meta = f"model={short_tag} protocol=base T={temp} topp={top_p} minp={min_p}"
                candidates.append((tag_header(meta, tag), s))
            if batch_idx % 2 == 0 or len(candidates) >= goal:
                print(f"[Dayhoff base] Candidates={len(candidates)}/{goal} (mem={mem_hits}, {time.time() - t0:.1f}s)")

        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
        save_fasta(out_file, "Dayhoff", selected)
        print(f"[DONE] Saved {len(selected)} Dayhoff base sequences to {out_file}")
        return

    # protocol == "homolog" (left-padded batched cluster prompts)
    if cfg.get("clusters_json"):
        clusters_path = resolve_input_path(cfg["clusters_json"], m_path)
    else:
        clusters_path = resolve_input_path(
            manifest.get("protmamba_clusters_json"), m_path, ("protmamba_clusters.json",)
        )
    clusters_data = json.loads(Path(clusters_path).read_text(encoding="utf-8"))
    rng.shuffle(clusters_data)
    if pilot:
        cluster_goal = (
            max(int(target * 1.35), target + 120)
            if target >= 400
            else max(int(target * 1.8), target + 160)
        )
        cluster_goal = min(cluster_goal, len(clusters_data))
    else:
        cluster_goal = len(clusters_data)

    prepared: List[Tuple[str, int, str]] = []
    for item in clusters_data:
        cid = item["cluster_id"]
        homologs = [s for s in item["homologs"] if all(c in CANONICAL_AA for c in s)]
        rng.shuffle(homologs)
        packed: List[str] = []
        tok_budget = 0
        for s in homologs:
            if tok_budget + len(s) + 1 > 1850 and tok_budget >= 350:
                break
            packed.append(s)
            tok_budget += len(s) + 1
        if packed:
            prepared.append((cid, len(packed), START_UL + SEP.join(packed) + SEP))

    n_ret = 2 if (str(tag).startswith("w55_") or target >= 800) else 1
    gpu_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 24.0
    batch_size = (8 if gpu_gib < 34.0 else 16) if n_ret > 1 else (16 if gpu_gib < 34.0 else 24)
    prepared = window_sort(prepared, key=lambda x: len(x[2]), window_size=batch_size * 4, rng=rng)
    tok.padding_side = "left"
    pad_id = (
        int(tok.pad_token_id)
        if tok.pad_token_id is not None
        else int(getattr(model.config, "pad_token_id", eos_id) or eos_id)
    )
    homolog_gen_kwargs = {**gen_kwargs, "pad_token_id": pad_id}

    for b_start in range(0, len(prepared), batch_size):
        if len(candidates) >= cluster_goal:
            break
        chunk = prepared[b_start : b_start + batch_size]
        prompts_b = [p for _, _, p in chunk]
        enc = tok(prompts_b, return_tensors="pt", padding=True, return_token_type_ids=False)
        input_ids = enc["input_ids"].cuda()
        attn_mask = enc["attention_mask"].cuda()
        prompt_len = input_ids.shape[1]

        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attn_mask,
                num_return_sequences=n_ret,
                **homolog_gen_kwargs,
            )

        rows_post = out[:, prompt_len:].tolist()
        for idx_c, (cid, n_ctx, _) in enumerate(chunk):
            for row in rows_post[idx_c * n_ret : (idx_c + 1) * n_ret]:
                if eos_id not in row:
                    continue
                stop_pos = row.index(eos_id)
                s = "".join(
                    ch for ch in tok.decode(row[:stop_pos], skip_special_tokens=False).replace(" ", "")
                    if ch in CANONICAL_AA
                )
                if len(s) != stop_pos or not (MIN_LEN <= len(s) <= MAX_LEN):
                    continue
                if not is_valid_synthetic_seq(s) or s in seen:
                    continue
                if mem_filter.is_memorized(s):
                    mem_hits += 1
                    continue
                seen.add(s)
                meta = f"model={short_tag} protocol=homolog ctx={cid} n_ctx={n_ctx} T={temp} topp={top_p}"
                candidates.append((tag_header(meta, tag), s))
                break

        done_clusters = min(b_start + len(chunk), len(prepared))
        print(
            f"[Dayhoff homolog] Clusters {done_clusters}/{len(prepared)} -> "
            f"{len(candidates)} candidates (mem={mem_hits}, {time.time() - t0:.1f}s)"
        )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="ctx=")
    save_fasta(out_file, "Dayhoff", selected)
    print(f"[DONE] Saved {len(selected)} Dayhoff homolog sequences to {out_file}")


def run_lcplm(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "infill")
    if protocol != "infill":
        raise ValueError(f"LC-PLM only supports --protocol infill (bidirectional MLM, got '{protocol}')")

    model_id = cfg.get("lcplm_id") or "Nugkta/bgcbench-lcplm"
    tok_id = cfg.get("lcplm_tok_id") or "facebook/esm2_t6_8M_UR50D"
    temp = float(cfg.get("temp", 1.0))
    top_p = float(cfg.get("top_p", 0.95))
    steps = max(1, int(cfg.get("lcplm_steps", 16)))
    infill_frac = float(cfg.get("infill_frac", 0.5))
    mask_mode = cfg.get("mask_mode", "span")
    short_tag = model_id.split("/")[-1]

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "LC-PLM_infill.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[LC-PLM] Already complete at {out_file}")
        return

    t0 = time.time()
    m_path = manifest.get("_manifest_path")
    target_lengths, seed = _resolve_lengths_and_seed(
        manifest, "LC-PLM", 202616, target, pilot, tag, cfg
    )
    torch.manual_seed(seed)
    rng = random.Random(seed)

    ref_fasta = resolve_input_path(
        manifest.get("ref_memorization_fasta"), m_path, ("sprot_nonviral_50_500.fasta",)
    )
    mem_filter = MemorizationFilter(ref_fasta)
    nat_path = resolve_input_path(
        cfg.get("infill_fasta") or manifest.get("natural_disjoint_fasta"),
        m_path,
        ("Natural_SwissProt_Disjoint.fasta",),
    )

    print(
        f"=== Running LC-PLM ({model_id}) protocol=infill mask_mode={mask_mode} "
        f"frac={infill_frac} steps={steps} T={temp} top_p={top_p} (batch_size=1, zero-pad) ==="
    )
    tokenizer = AutoTokenizer.from_pretrained(tok_id)
    model = (
        AutoModelForMaskedLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )

    mask_token_id = int(tokenizer.mask_token_id)
    canon_ids = [int(tokenizer.convert_tokens_to_ids(c)) for c in CANONICAL_AA_STR]
    canon_ids_t = torch.tensor(canon_ids, dtype=torch.long, device="cuda")

    donors = [
        (h.split()[0], s)
        for h, s in parse_fasta(nat_path)
        if MIN_LEN <= len(s) <= MAX_LEN and all(c in CANONICAL_AA for c in s)
    ]
    rng.shuffle(donors)
    pilot_cap = max(int(target * 1.8), target + 140)
    candidates: List[Tuple[str, str]] = []
    seen = set()
    mem_hits = 0

    for idx_d, (acc, seq) in enumerate(donors):
        if pilot and len(candidates) >= pilot_cap:
            break
        L = len(seq)
        k_mask = max(10, int(round(infill_frac * L)))
        if mask_mode == "span":
            s_pos = (L - k_mask) // 2
            mask_positions = list(range(s_pos, s_pos + k_mask))
        else:
            mask_positions = sorted(rng.sample(range(L), k_mask))

        # Batch size strictly 1: BiMambaWrapper flips hidden_states along dim=1 ignoring padding masks
        enc = tokenizer(seq, return_tensors="pt", add_special_tokens=True)
        base_ids = enc["input_ids"].cuda()  # [1, L + 2]
        if base_ids.shape[1] != L + 2:
            continue

        for attempt in range(2):
            cur_ids = base_ids.clone()
            # Residue p maps to token position p + 1
            rem_tok_pos = [p + 1 for p in mask_positions]
            cur_ids[0, rem_tok_pos] = mask_token_id

            n_steps = min(steps, len(rem_tok_pos))
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for st in range(n_steps):
                    logits = model(input_ids=cur_ids).logits[0].float()  # [L+2, V]
                    sub_logits = logits[rem_tok_pos][:, canon_ids_t] / temp  # [R, 20]
                    if top_p < 1.0:
                        sorted_l, sorted_i = torch.sort(sub_logits, descending=True, dim=-1)
                        cum_p = torch.cumsum(torch.softmax(sorted_l, dim=-1), dim=-1)
                        rm = cum_p > top_p
                        rm[:, 1:] = rm[:, :-1].clone()
                        rm[:, 0] = False
                        filtered = sorted_l.masked_fill(rm, float("-inf"))
                        probs_sorted = torch.softmax(filtered, dim=-1)
                        rel = torch.multinomial(probs_sorted, num_samples=1)
                        chosen_local = sorted_i.gather(-1, rel).squeeze(-1)
                    else:
                        probs = torch.softmax(sub_logits, dim=-1)
                        chosen_local = torch.multinomial(probs, num_samples=1).squeeze(-1)

                    log_probs = torch.log_softmax(sub_logits, dim=-1)
                    conf = log_probs.gather(-1, chosen_local.unsqueeze(-1)).squeeze(-1)
                    chosen_tok_ids = canon_ids_t[chosen_local]

                    k_commit = math.ceil(len(rem_tok_pos) / (n_steps - st))
                    top_idx = torch.topk(conf, k=min(k_commit, len(rem_tok_pos))).indices.tolist()
                    commit_set = set()
                    for j in top_idx:
                        tp = rem_tok_pos[j]
                        cur_ids[0, tp] = chosen_tok_ids[j]
                        commit_set.add(tp)
                    rem_tok_pos = [tp for tp in rem_tok_pos if tp not in commit_set]
                    if not rem_tok_pos:
                        break

            out_seq = "".join(tokenizer.decode(cur_ids[0], skip_special_tokens=True).split()).upper()
            if len(out_seq) != L or out_seq == seq or not is_valid_synthetic_seq(out_seq) or out_seq in seen:
                continue
            gen_span = "".join(out_seq[p] for p in mask_positions)
            if len(gen_span) >= 40 and mem_filter.is_memorized(gen_span):
                mem_hits += 1
                continue
            seen.add(out_seq)
            meta = (
                f"model={short_tag} protocol=infill mask={mask_mode} frac={infill_frac} "
                f"steps={n_steps} src={acc} T={temp} topp={top_p} target_L={L}"
            )
            candidates.append((tag_header(meta, tag), out_seq))
            break

        if (idx_d + 1) % 25 == 0:
            print(
                f"[LC-PLM] Donors {idx_d + 1}/{len(donors)} -> "
                f"{len(candidates)} valid (mem={mem_hits}, {time.time() - t0:.1f}s)"
            )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="src=")
    save_fasta(out_file, "LCPLM", selected)
    print(f"[DONE] Saved {len(selected)} LC-PLM infill sequences to {out_file}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["poet2", "progen3", "dayhoff", "lcplm"])
    ap.add_argument("--manifest", default=os.path.expanduser("~/plm_gen/inputs_round2/manifest.json"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/plm_gen/sequences_round2"))
    # Model checkpoints / IDs
    ap.add_argument("--poet2-repo", default=os.path.expanduser("~/plm_gen/repos/PoET-2"))
    ap.add_argument("--poet2-ckpt", default=os.path.expanduser("~/plm_gen/inputs/poet2/poet-2.ckpt"))
    ap.add_argument("--progen3-id", default="Profluent-Bio/progen3-762m")
    ap.add_argument("--dayhoff-id", default=None)
    ap.add_argument("--lcplm-id", default="Nugkta/bgcbench-lcplm")
    ap.add_argument("--lcplm-tok-id", default="facebook/esm2_t6_8M_UR50D")
    # Pilot & sampling options
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pilot-out", default=None)
    ap.add_argument("--pilot-n", type=int, default=200)
    ap.add_argument("--pilot-tag", default="")
    ap.add_argument("--protocol", default=None, choices=["base", "homolog", "struct", "infill"])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--temps", nargs="+", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--infill-frac", type=float, default=0.5)
    ap.add_argument("--infill-fasta", default=None)
    ap.add_argument("--mask-mode", default="span", choices=["span", "random"])
    ap.add_argument("--lcplm-steps", type=int, default=16)
    ap.add_argument("--clusters-json", default=None)
    ap.add_argument("--afdb-json", default=None)
    ap.add_argument("--exclude-accs", default=None)
    ap.add_argument("--fresh-lengths", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest["_manifest_path"] = args.manifest
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    default_protocol = "infill" if args.model == "lcplm" else "base"
    cfg: Dict = {
        "pilot": args.pilot,
        "pilot_out": args.pilot_out,
        "pilot_n": args.pilot_n,
        "pilot_tag": args.pilot_tag,
        "protocol": args.protocol or default_protocol,
        "temp": args.temp,
        "temps": args.temps,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "min_p": args.min_p,
        "infill_frac": args.infill_frac,
        "infill_fasta": args.infill_fasta,
        "mask_mode": args.mask_mode,
        "lcplm_steps": args.lcplm_steps,
        "poet2_repo": args.poet2_repo,
        "poet2_ckpt": args.poet2_ckpt,
        "progen3_id": args.progen3_id,
        "dayhoff_id": args.dayhoff_id,
        "lcplm_id": args.lcplm_id,
        "lcplm_tok_id": args.lcplm_tok_id,
        "clusters_json": args.clusters_json,
        "afdb_json": args.afdb_json,
        "exclude_accs": args.exclude_accs,
        "fresh_lengths": args.fresh_lengths,
    }

    if args.model == "poet2":
        run_poet2(manifest, out_dir, cfg=cfg)
    elif args.model == "progen3":
        run_progen3(manifest, out_dir, cfg=cfg)
    elif args.model == "dayhoff":
        run_dayhoff(manifest, out_dir, cfg=cfg)
    elif args.model == "lcplm":
        run_lcplm(manifest, out_dir, cfg=cfg)


if __name__ == "__main__":
    main()
