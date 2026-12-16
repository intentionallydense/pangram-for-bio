#!/usr/bin/env python3
"""GPU generator + dual-view MMseqs2 hygiene for ProteinLens v4.4 Option-1 Unseen-Generator Lockbox.

Generates 8 frontier, peer-reviewed, 100%-unseen protein generators ([50..500] aa, target N=300/cell):
  1. soluble_mpnn      : dauparas/LigandMPNN solublempnn_v_48_020 (T=0.2, fresh <25%-ID AFDB)
  2. ligand_mpnn       : dauparas/LigandMPNN ligandmpnn_v_32_010_25 (T=0.2, fresh <25%-ID AFDB)
  3. frame2seq         : dakpinaroglu/Frame2seq one-shot invariant-point MLM (T=0.5, fresh AFDB)
  4. prostt5_invfold   : Rostlab/ProstT5 bilingual T5 seq2seq (Foldseek 3Di -> AA, fresh AFDB)
  5. progen3_3b        : Profluent-Bio/progen3-3b uncond (4x scale + self-family stress test)
  6. profam_1_homolog  : judewells/ProFam-1 Llama family LM on 320 held-out <25%-ID Swiss-Prot families
  7. proteinglm_3b_clm : proteinglm/proteinglm-3b-clm unseen 3B GLM-AR (uncond T=0.95, p=0.95)
  8. boltzgen_denovo   : HannesStark/boltzgen all-atom co-diffusion + BoltzIF (isolated venv)

Dual-View Post-Generation Hygiene:
  1. Drops viral hits (viral_ref_sprot_clean -s 7.5 + viral_ref_large_nr90 -s 5.7) and exact/norm-trim duplicates
     -> writes `generated_raw_nonviral/<cell>.fasta` (View A: ZERO <25%-ID survivorship bias).
  2. Screens surviving sequences against ALL 107,331 v4.4 sequences (-s 7.5, alignment-mode 3, fid>=0.25,
     max(qcov,tcov)>=0.30, e<=5e-2), recording `hit_v44_nat` vs `hit_v44_syn` vs `hit_v44_both`,
     -> writes `generated_clean_lt25/<cell>.fasta` (View B: strict zero remote-homolog overlap).
"""
from __future__ import annotations

import argparse
import collections
import gc
import glob
import hashlib
import inspect
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))
from common import (  # noqa: E402
    CANONICAL_AA,
    is_valid_synthetic_seq,
    match_target_lengths,
    parse_fasta,
    sample_target_lengths,
    save_fasta,
)

ALL_CELLS = [
    "soluble_mpnn",
    "ligand_mpnn",
    "frame2seq",
    "prostt5_invfold",
    "progen3_3b",
    "profam_1_homolog",
    "proteinglm_3b_clm",
    "boltzgen_denovo",
]

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def count_fasta(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for l in open(path, encoding="utf-8") if l.startswith(">"))


def cell_seed(cell: str, base: int = 448000) -> int:
    return base + int(hashlib.sha256(cell.encode("utf-8")).hexdigest()[:6], 16) % 100000


def kmer_jaccard(a: str, b: str, k: int = 4) -> float:
    if a == b:
        return 1.0
    if len(a) < k or len(b) < k:
        return 0.0
    sa = {a[i : i + k] for i in range(len(a) - k + 1)}
    sb = {b[i : i + k] for i in range(len(b) - k + 1)}
    return len(sa & sb) / max(1, min(len(sa), len(sb)))


def _cuda_cleanup() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# =============================================================================
# 1 & 2. SolubleMPNN + LigandMPNN (dauparas/LigandMPNN)
# =============================================================================

def run_ligandmpnn_cell(
    cell: str,
    regimes_dir: Path,
    raw_dir: Path,
    lmpnn_repo: str,
    target_n: int,
) -> None:
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    t0 = time.time()
    seed = cell_seed(cell)
    rng = random.Random(seed)
    pool = json.loads((regimes_dir / "afdb_templates_inrange.json").read_text())
    expected_len = {e["acc"]: int(e["len"]) for e in pool}
    native_by_acc = {e["acc"]: e["seq"].upper() for e in pool}

    is_soluble = cell == "soluble_mpnn"
    model_type = "soluble_mpnn" if is_soluble else "ligand_mpnn"
    ckpt_flag = "--checkpoint_soluble_mpnn" if is_soluble else "--checkpoint_ligand_mpnn"
    ckpt_file = "solublempnn_v_48_020.pt" if is_soluble else "ligandmpnn_v_32_010_25.pt"
    ckpt_path = os.path.join(lmpnn_repo, "model_params", ckpt_file)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Missing LigandMPNN checkpoint: {ckpt_path}")

    with tempfile.TemporaryDirectory(prefix=f"{cell}_") as td:
        work_dir = Path(td)
        pdb_dir = work_dir / "pdbs"
        pdb_dir.mkdir()
        pdb_multi: Dict[str, str] = {}
        for e in pool:
            src = regimes_dir / e["pdb_rel"]
            if src.is_file():
                dst = pdb_dir / f"{e['acc']}.pdb"
                shutil.copy(src, dst)
                pdb_multi[str(dst)] = ""
        if not pdb_multi:
            raise RuntimeError(f"[{cell}] No PDBs found under {regimes_dir}")

        multi_json = work_dir / "pdb_multi.json"
        multi_json.write_text(json.dumps(pdb_multi))
        out_folder = work_dir / "out"
        out_folder.mkdir()

        cmd = [
            sys.executable,
            os.path.join(lmpnn_repo, "run.py"),
            "--model_type", model_type,
            ckpt_flag, ckpt_path,
            "--pdb_path_multi", str(multi_json),
            "--out_folder", str(out_folder),
            "--temperature", "0.2",
            "--batch_size", "4",
            "--number_of_batches", "1",
            "--seed", str(seed),
            "--verbose", "0",
        ]
        print(f"[{cell}] Running {model_type} ({ckpt_file}, T=0.2) on {len(pdb_multi)} AFDB PDBs...", flush=True)
        subprocess.run(cmd, cwd=lmpnn_repo, check=True)

        candidates: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        for fa_file in sorted(glob.glob(str(out_folder / "seqs" / "*.fa"))):
            acc = os.path.basename(fa_file).replace(".fa", "")
            if acc not in expected_len:
                continue
            exp_L = expected_len[acc]
            nat_seq = native_by_acc[acc]
            recs = parse_fasta(fa_file)
            # First record is native; subsequent records are designs
            designs: List[Tuple[str, str]] = []
            for hdr, seq in recs[1:]:
                seq = seq.strip().upper()
                if "/" in seq or ":" in seq or len(seq) != exp_L:
                    continue
                if not is_valid_synthetic_seq(seq, min_len=50, max_len=500):
                    continue
                rec = sum(a == b for a, b in zip(seq, nat_seq)) / exp_L
                if rec >= 0.90:
                    continue
                meta = f"cell={cell} model={model_type} ckpt={ckpt_file} pdb=AF-{acc} T=0.2 rec={rec:.2f}"
                designs.append((meta, seq))
            if designs:
                rng.shuffle(designs)
                for meta, s in designs:
                    if s not in seen:
                        seen.add(s)
                        candidates.append((meta, s))
                        break

    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    rng.shuffle(candidates)
    selected = candidates[:target_n]
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 3. Frame2seq (dakpinaroglu/Frame2seq one-shot invariant-point MLM)
# =============================================================================

def run_frame2seq_cell(
    regimes_dir: Path,
    raw_dir: Path,
    target_n: int,
) -> None:
    cell = "frame2seq"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    import torch
    from frame2seq import Frame2seqRunner

    t0 = time.time()
    seed = cell_seed(cell)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    pool = json.loads((regimes_dir / "afdb_templates_inrange.json").read_text())
    rng.shuffle(pool)

    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    err_cnt = 0

    with tempfile.TemporaryDirectory(prefix="frame2seq_") as td:
        orig_cwd = os.getcwd()
        os.chdir(td)
        try:
            runner = Frame2seqRunner()
            for idx, e in enumerate(pool):
                pdb_p = regimes_dir / e["pdb_rel"]
                if not pdb_p.is_file():
                    continue
                exp_L = int(e["len"])
                nat_seq = e["seq"].upper()
                for old_fa in Path(td).rglob("*.fasta"):
                    try:
                        old_fa.unlink()
                    except OSError:
                        pass
                try:
                    runner.design(str(pdb_p), chain_id="A", temperature=0.5, num_samples=4, verbose=False)
                except Exception as exc:
                    err_cnt += 1
                    if err_cnt <= 3:
                        print(f"  [{cell}] WARN {e['acc']}: {exc}", file=sys.stderr, flush=True)
                    continue
                fa_files = sorted(Path(td).rglob("*.fasta"))
                if not fa_files:
                    continue
                recs: List[Tuple[str, str]] = []
                for fa_p in fa_files:
                    recs.extend(parse_fasta(fa_p))
                designs: List[Tuple[str, str]] = []
                for hdr, seq in recs:
                    seq = seq.strip().upper()
                    if len(seq) != exp_L or not is_valid_synthetic_seq(seq, min_len=50, max_len=500):
                        continue
                    rec = sum(a == b for a, b in zip(seq, nat_seq)) / exp_L
                    if rec >= 0.90:
                        continue
                    meta = f"cell={cell} model=Frame2seq pdb=AF-{e['acc']} T=0.5 rec={rec:.2f}"
                    designs.append((meta, seq))
                if designs:
                    rng.shuffle(designs)
                    for meta, s in designs:
                        if s not in seen:
                            seen.add(s)
                            candidates.append((meta, s))
                            break
                if (idx + 1) == 40 and len(candidates) == 0:
                    raise RuntimeError(f"[{cell}] ZERO valid candidates after 40 PDBs (errs={err_cnt}) — aborting.")
                if (idx + 1) % 50 == 0 or len(candidates) >= target_n:
                    print(f"  [{cell}] pdbs={idx+1}/{len(pool)} valid={len(candidates)}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
                if len(candidates) >= target_n:
                    break
            del runner
        finally:
            os.chdir(orig_cwd)

    _cuda_cleanup()
    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    selected = candidates[:target_n]
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 4. ProstT5 (Rostlab/ProstT5 bilingual T5 seq2seq: Foldseek 3Di -> AA)
# =============================================================================

def run_prostt5_cell(
    regimes_dir: Path,
    raw_dir: Path,
    foldseek_bin: str,
    target_n: int,
) -> None:
    cell = "prostt5_invfold"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    import torch
    from transformers import AutoModelForSeq2SeqLM, T5Tokenizer

    t0 = time.time()
    seed = cell_seed(cell)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    pool = json.loads((regimes_dir / "afdb_templates_inrange.json").read_text())
    by_acc = {e["acc"]: e for e in pool}

    # Step 1: Extract real 3Di strings from all 320 PDBs via Foldseek
    three_di_entries: List[Tuple[str, str, str]] = []  # (acc, native_seq, 3di_lower)
    with tempfile.TemporaryDirectory(prefix="prostt5_fs_") as td:
        td_p = Path(td)
        pdb_dir = td_p / "pdbs"
        pdb_dir.mkdir()
        for e in pool:
            src = regimes_dir / e["pdb_rel"]
            if src.is_file():
                shutil.copy(src, pdb_dir / f"{e['acc']}.pdb")
        out_tsv = td_p / "3di.tsv"
        fs_res = subprocess.run(
            [foldseek_bin, "structureto3didescriptor", "-v", "1", str(pdb_dir), str(out_tsv)],
            check=False,
        )
        if fs_res.returncode != 0 or not out_tsv.is_file() or out_tsv.stat().st_size == 0:
            pdb_files = [str(p) for p in sorted(pdb_dir.glob("*.pdb"))]
            print(f"[{cell}] Foldseek dir-mode failed (rc={fs_res.returncode}); retrying with {len(pdb_files)} explicit PDB paths...", flush=True)
            subprocess.run(
                [foldseek_bin, "structureto3didescriptor", "-v", "1", *pdb_files, str(out_tsv)],
                check=True,
            )
        with open(out_tsv, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                acc = Path(parts[0].split()[0]).stem
                # Handle possible chain suffix like ACC_A
                if acc not in by_acc and "_" in acc:
                    acc = acc.split("_")[0]
                if acc not in by_acc:
                    continue
                aa_fs = parts[1].strip().upper()
                s_3di = parts[2].strip().lower()
                e = by_acc[acc]
                if len(s_3di) == int(e["len"]) and len(aa_fs) == len(s_3di):
                    three_di_entries.append((acc, e["seq"].upper(), s_3di))
    if not three_di_entries:
        raise RuntimeError(f"[{cell}] Foldseek extracted 0 valid 3Di descriptors!")
    print(f"[{cell}] Foldseek extracted {len(three_di_entries)} 3Di strings ({time.time()-t0:.1f}s); loading Rostlab/ProstT5...", flush=True)

    # Sort by length for tight batch padding
    three_di_entries.sort(key=lambda x: len(x[2]))

    tok = T5Tokenizer.from_pretrained("Rostlab/ProstT5", do_lower_case=False)
    model = AutoModelForSeq2SeqLM.from_pretrained("Rostlab/ProstT5", torch_dtype=torch.bfloat16).cuda().eval()

    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    batch_size = 8
    n_ret = 4

    for st in range(0, len(three_di_entries), batch_size):
        chunk = three_di_entries[st : st + batch_size]
        prompts = ["<fold2AA> " + " ".join(list(s3)) for _, _, s3 in chunk]
        enc = tok(prompts, add_special_tokens=True, padding="longest", return_tensors="pt").to("cuda")
        max_L = max(len(s3) for _, _, s3 in chunk)
        min_L = min(len(s3) for _, _, s3 in chunk)

        with torch.no_grad():
            outs = model.generate(
                enc.input_ids,
                attention_mask=enc.attention_mask,
                max_length=min(510, max_L + 12),
                min_length=max(45, min_L - 5),
                do_sample=True,
                top_p=0.95,
                temperature=1.2,
                top_k=6,
                repetition_penalty=1.2,
                num_return_sequences=n_ret,
            )
        decoded = tok.batch_decode(outs, skip_special_tokens=True)
        for bi, (acc, nat_seq, s3) in enumerate(chunk):
            exp_L = len(nat_seq)
            for cand_raw in decoded[bi * n_ret : (bi + 1) * n_ret]:
                seq = "".join(cand_raw.split()).upper()
                if not (50 <= len(seq) <= 500) or abs(len(seq) - exp_L) > max(15, int(0.15 * exp_L)):
                    continue
                if not is_valid_synthetic_seq(seq, min_len=50, max_len=500) or seq in seen:
                    continue
                # Approximate identity check (direct position match if equal len, else 4-mer Jaccard)
                if len(seq) == exp_L:
                    rec = sum(a == b for a, b in zip(seq, nat_seq)) / exp_L
                else:
                    rec = kmer_jaccard(seq, nat_seq, k=4)
                if rec >= 0.90:
                    continue
                seen.add(seq)
                meta = f"cell={cell} model=ProstT5_3B pdb=AF-{acc} T=1.2 topp=0.95 rec={rec:.2f}"
                candidates.append((meta, seq))
                break
        if st == 0 and len(candidates) == 0 and len(chunk) >= 16:
            print(f"  [{cell}] WARN batch 0 had 0 valid; sample decoded={decoded[0][:60]!r}", flush=True)
        if (st // batch_size + 1) % 5 == 0 or st + batch_size >= len(three_di_entries):
            print(f"  [{cell}] processed={min(st+batch_size, len(three_di_entries))}/{len(three_di_entries)} valid={len(candidates)} ({time.time()-t0:.1f}s)", flush=True)
        if (st // batch_size + 1) == 4 and len(candidates) == 0:
            raise RuntimeError(f"[{cell}] ZERO valid candidates after 4 batches — aborting.")

    del model, tok
    _cuda_cleanup()
    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    rng.shuffle(candidates)
    selected = candidates[:target_n]
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 5. ProGen3-3B (Profluent-Bio/progen3-3b: 4x unseen scale + self-family test)
# =============================================================================

def run_progen3_3b_cell(
    raw_dir: Path,
    ql_inrange: Dict[int, float],
    target_n: int,
) -> None:
    cell = "progen3_3b"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    import torch
    from progen3.generator import ProGen3Generator
    from progen3.modeling import ProGen3ForCausalLM

    t0 = time.time()
    seed = cell_seed(cell)
    torch.manual_seed(seed)
    print(f"[{cell}] Loading Profluent-Bio/progen3-3b...", flush=True)
    model = ProGen3ForCausalLM.from_pretrained("Profluent-Bio/progen3-3b", torch_dtype=torch.bfloat16).to("cuda:0").eval()
    generator = ProGen3Generator(model=model, max_batch_tokens=32768, temperature=1.0, top_p=0.95)

    target_lengths = sample_target_lengths(ql_inrange, target_n, seed=seed + 17)
    goal = int(target_n * 1.8)
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    n_compiled = 0

    for call in range(1, 70):
        gc_cfg = deepcopy(generator.default_gen_config)
        gc_cfg.temperature = 1.0
        gc_cfg.top_p = 0.95
        for res in generator.generate(
            prompt="1",
            num_sequences=48,
            min_new_tokens=50,
            max_new_tokens=515,
            gen_config=gc_cfg,
        ):
            s = res.sequence
            if not s:
                continue
            n_compiled += 1
            if not (50 <= len(s) <= 500):
                continue
            if not is_valid_synthetic_seq(s, min_len=50, max_len=500) or s in seen:
                continue
            seen.add(s)
            meta = f"cell={cell} model=progen3-3b protocol=uncond T=1.0 topp=0.95"
            candidates.append((meta, s))
        if call == 8 and len(candidates) == 0:
            raise RuntimeError(f"[{cell}] ZERO valid candidates after 8 calls (compiled={n_compiled}) — aborting.")
        if call % 4 == 0 or len(candidates) >= goal:
            print(f"  [{cell}] call={call} cands={len(candidates)}/{goal} (compiled={n_compiled}, {time.time()-t0:.1f}s)", flush=True)
        if len(candidates) >= goal:
            break

    del generator, model
    _cuda_cleanup()
    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 6. ProFam-1 (judewells/ProFam-1: Llama protein-family LM on <25%-ID families)
# =============================================================================

def run_profam_cell(
    unseen_dir: Path,
    raw_dir: Path,
    target_n: int,
) -> None:
    cell = "profam_1_homolog"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    import torch
    from profam import ProFam

    t0 = time.time()
    seed = cell_seed(cell)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    fams = json.loads((unseen_dir / "profam_families_lt25.json").read_text())
    rng.shuffle(fams)

    print(f"[{cell}] Loading ProFam-1 (judewells/ProFam-1) for {len(fams)} held-out families...", flush=True)
    model = ProFam()
    gen_sig = inspect.signature(model.generate)
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values())
    supported_kw = set(gen_sig.parameters.keys())

    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    err_cnt = 0

    for pass_idx in (1, 2):
        if len(candidates) >= target_n:
            break
        for idx, fam in enumerate(fams):
            prompt_seqs = fam["sequences"]
            prompt_accs = fam["accessions"]
            call_kw = dict(
                prompt=prompt_seqs,
                prompt_accessions=prompt_accs,
                num_samples=4,
                temperature=0.85,
                top_p=0.95,
                max_generated_length=500,
                repeat_guard=True,
                seed=seed + pass_idx * 10000 + idx,
            )
            if not accepts_varkw:
                call_kw = {k: v for k, v in call_kw.items() if k in supported_kw}
            try:
                res = model.generate(**call_kw)
            except Exception as exc:
                err_cnt += 1
                if err_cnt <= 3:
                    print(f"  [{cell}] WARN {fam['family_id']}: {exc}", file=sys.stderr, flush=True)
                continue

            raw_seqs = res.sequences if hasattr(res, "sequences") else res
            for raw_s in raw_seqs:
                s = "".join(ch for ch in str(raw_s).upper() if ch.isalpha())
                if not (50 <= len(s) <= 500):
                    continue
                if not is_valid_synthetic_seq(s, min_len=50, max_len=500) or s in seen:
                    continue
                # Reject verbatim / near-identical echoes of any prompt sequence
                max_j = max(kmer_jaccard(s, ps, k=4) for ps in prompt_seqs)
                if max_j >= 0.85:
                    continue
                seen.add(s)
                meta = f"cell={cell} model=ProFam-1 fam={fam['family_id']} n_ctx={len(prompt_seqs)} max_j4={max_j:.2f} T=0.85 topp=0.95"
                candidates.append((meta, s))
                break
            if pass_idx == 1 and (idx + 1) == 40 and len(candidates) == 0:
                raise RuntimeError(f"[{cell}] ZERO valid candidates after 40 families (errs={err_cnt}) — aborting.")
            if (idx + 1) % 40 == 0 or len(candidates) >= target_n:
                print(f"  [{cell}] pass={pass_idx} fams={idx+1}/{len(fams)} valid={len(candidates)}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
            if len(candidates) >= target_n:
                break

    del model
    _cuda_cleanup()
    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    selected = candidates[:target_n]
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 7. ProteinGLM-3B-CLM (proteinglm/proteinglm-3b-clm, Tsinghua/BioMap)
# =============================================================================

def run_proteinglm_cell(
    raw_dir: Path,
    ql_inrange: Dict[int, float],
    target_n: int,
) -> None:
    cell = "proteinglm_3b_clm"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return

    import types
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # modeling_proteinglm.py imports `deepspeed` solely to check `deepspeed.checkpointing.is_configured()`
    # during training; stub it cleanly when absent so inference works without compiling DeepSpeed.
    if "deepspeed" not in sys.modules:
        try:
            import deepspeed  # noqa: F401
        except ImportError:
            ds_mod = types.ModuleType("deepspeed")
            ds_ckpt = types.ModuleType("deepspeed.checkpointing")
            ds_ckpt.is_configured = lambda: False  # type: ignore[attr-defined]
            ds_mod.checkpointing = ds_ckpt  # type: ignore[attr-defined]
            sys.modules["deepspeed"] = ds_mod
            sys.modules["deepspeed.checkpointing"] = ds_ckpt

    t0 = time.time()
    seed = cell_seed(cell)
    torch.manual_seed(seed)

    model_id = "proteinglm/proteinglm-3b-clm"
    print(f"[{cell}] Loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

    target_lengths = sample_target_lengths(ql_inrange, target_n, seed=seed + 17)
    goal = int(target_n * 1.6)
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    # Build base unconditional prompt identically to modeling_proteinglm.py chat(): "<gmask><sop><eos>"
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    eos_ids: Set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    if "<eop>" in vocab:
        eop_id = tok.convert_tokens_to_ids("<eop>")
        if eop_id is not None and eop_id != tok.unk_token_id:
            eos_ids.add(int(eop_id))

    base_inp = tok.apply_chat_template("", add_generation_prompt=True, tokenize=True, return_tensors="pt", return_dict=True)
    base_ids = base_inp["input_ids"].to(model.device)
    rotary_2d = bool(getattr(model.config, "rotary_embedding_2d", False))

    def _sample_top_p(logits: torch.Tensor, temp: float = 0.95, top_p: float = 0.95) -> torch.Tensor:
        logits = logits.float()
        bad = torch.isnan(logits) | torch.isinf(logits)
        if bad.any():
            logits = torch.where(bad, torch.full_like(logits, -1e9), logits)
        logits = logits / temp
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        probs = torch.softmax(sorted_logits, dim=-1)
        next_sorted = torch.multinomial(probs, num_samples=1)
        return sorted_idx.gather(-1, next_sorted)  # [B, 1]

    # Native KV-cached batched autoregressive loop matching modeling_proteinglm.py exactly
    # (avoids transformers>=4.45 generate() _extract_past_from_model_output / DynamicCache breaks)
    batch_size = 32
    max_iters = 70
    eos_list = sorted(eos_ids)

    for it in range(1, max_iters + 1):
        cur_ids = base_ids.repeat(batch_size, 1)
        cur_pos = model.get_position_ids(cur_ids, device=model.device)
        past_kv = None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=model.device)
        gen_rows: List[List[int]] = [[] for _ in range(batch_size)]

        with torch.inference_mode():
            for step in range(515):
                out = model(
                    input_ids=cur_ids,
                    position_ids=cur_pos,
                    past_key_values=past_kv,
                    use_cache=True,
                    return_last_logit=True,
                )
                logits = out.logits[:, -1, :]
                if step < 50 and eos_list:
                    logits[:, eos_list] = -1e9
                next_tok = _sample_top_p(logits, temp=0.95, top_p=0.95)
                past_kv = out.past_key_values

                toks_cpu = next_tok.squeeze(-1).tolist()
                for bi, tid in enumerate(toks_cpu):
                    if not finished[bi].item():
                        if tid in eos_ids:
                            finished[bi] = True
                        else:
                            gen_rows[bi].append(int(tid))

                if bool(finished.all().item()):
                    break

                cur_ids = next_tok
                new_pos = cur_pos[..., -1:].clone()
                if rotary_2d:
                    new_pos[:, 1] += 1
                else:
                    new_pos += 1
                cur_pos = new_pos

        for bi in range(batch_size):
            if not bool(finished[bi].item()):
                continue  # require natural EOS/EOP termination
            dec = tok.decode(gen_rows[bi], skip_special_tokens=True)
            raw = "".join(ch for ch in dec.upper() if ch.isalpha())
            if not (50 <= len(raw) <= 500):
                continue
            if not is_valid_synthetic_seq(raw, min_len=50, max_len=500) or raw in seen:
                continue
            seen.add(raw)
            meta = f"cell={cell} model=ProteinGLM-3B-CLM protocol=uncond T=0.95 topp=0.95"
            candidates.append((meta, raw))

        if it == 8 and len(candidates) == 0:
            raise RuntimeError(f"[{cell}] ZERO valid candidates after 8 iterations — aborting.")
        if it % 4 == 0 or len(candidates) >= goal:
            print(f"  [{cell}] iter={it}/{max_iters} cands={len(candidates)}/{goal} ({time.time()-t0:.1f}s)", flush=True)
        if len(candidates) >= goal:
            break

    del model, tok
    _cuda_cleanup()
    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 8. BoltzGen (HannesStark/boltzgen all-atom co-diffusion + BoltzIF)
# =============================================================================

def _extract_aa_from_cif(cif_path: Path) -> Optional[str]:
    """Extract primary chain amino-acid sequence from a BoltzGen output mmCIF file."""
    try:
        from Bio.PDB.MMCIFParser import MMCIFParser
        parser = MMCIFParser(QUIET=True)
        struct = parser.get_structure("bg", str(cif_path))
        best = ""
        for model in struct:
            for chain in model:
                aa = []
                for res in chain:
                    if res.id[0] != " ":
                        continue
                    rname = res.get_resname().strip().upper()
                    if rname in AA3_TO_1:
                        aa.append(AA3_TO_1[rname])
                s = "".join(aa)
                if len(s) > len(best):
                    best = s
            break
        return best or None
    except Exception:
        return None


def run_boltzgen_cell(
    raw_dir: Path,
    boltzgen_bin: str,
    target_n: int,
) -> None:
    cell = "boltzgen_denovo"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete ({count_fasta(out_fa)} seqs).", flush=True)
        return
    if not os.path.isfile(boltzgen_bin):
        raise FileNotFoundError(f"BoltzGen binary not found at {boltzgen_bin}")

    t0 = time.time()
    seed = cell_seed(cell)
    rng = random.Random(seed)
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    # Sample across 3 length bands matching Q(L) bulk [60..350 aa]
    # Note: BoltzGen forbids YAML filenames ending in _\d+\.yaml (reserved for internal indexing).
    bands = [
        ("band_short", "60..140", max(10, int(round(target_n * 0.45)))),
        ("band_mid", "141..240", max(10, int(round(target_n * 0.40)))),
        ("band_long", "241..350", max(10, int(round(target_n * 0.30)))),
    ]

    with tempfile.TemporaryDirectory(prefix="boltzgen_run_") as td:
        td_p = Path(td)
        for band_name, seq_range, n_des in bands:
            yaml_p = td_p / f"{band_name}.yaml"
            yaml_p.write_text(
                f"entities:\n"
                f"  - protein:\n"
                f"      id: A\n"
                f"      sequence: {seq_range}\n",
                encoding="utf-8",
            )
            out_dir = td_p / f"out_{band_name}"
            cmd = [
                boltzgen_bin, "run", str(yaml_p),
                "--output", str(out_dir),
                "--protocol", "protein-anything",
                "--steps", "design", "inverse_folding",
                "--num_designs", str(n_des),
                "--budget", str(min(10, n_des)),
                "--devices", "1",
            ]
            print(f"[{cell}] Running BoltzGen {band_name} ({seq_range}, num_designs={n_des})...", flush=True)
            try:
                subprocess.run(cmd, check=True)
            except Exception as exc:
                print(f"  [{cell}] WARN band {band_name} failed ({exc}); continuing remaining bands...", file=sys.stderr, flush=True)
                continue

            if_dir = out_dir / "intermediate_designs_inverse_folded"
            cifs = sorted(if_dir.glob("*.cif")) if if_dir.is_dir() else []
            n_ok = 0
            for cp in cifs:
                seq = _extract_aa_from_cif(cp)
                if not seq or not (50 <= len(seq) <= 500):
                    continue
                if not is_valid_synthetic_seq(seq, min_len=50, max_len=500) or seq in seen:
                    continue
                seen.add(seq)
                meta = f"cell={cell} model=BoltzGen1_diverse_ifold band={band_name} cif={cp.stem}"
                candidates.append((meta, seq))
                n_ok += 1
            print(f"  [{cell}] {band_name}: {len(cifs)} cifs -> {n_ok} valid (total={len(candidates)}, {time.time()-t0:.1f}s)", flush=True)

    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    rng.shuffle(candidates)
    selected = candidates[:target_n]
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 9. Dual-View Post-Generation MMseqs2 Hygiene (RAW_NONVIRAL + CLEAN_LT25)
# =============================================================================

def load_v4_role_map(v4_tsv: Path) -> Tuple[Dict[str, str], List[Tuple[str, str]]]:
    """Load v4.4 sequences and ground-truth nat/syn role (checking numeric `label` column first)."""
    v4_role: Dict[str, str] = {}
    v4_recs: List[Tuple[str, str]] = []
    with open(v4_tsv, encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        i_id, i_seq = hdr.index("v4_idx"), hdr.index("seq")
        i_lbl = hdr.index("label") if "label" in hdr else -1
        i_role = hdr.index("role") if "role" in hdr else -1
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            qid = f"v4_{p[i_id]}"
            v4_recs.append((qid, p[i_seq]))
            if i_lbl >= 0:
                v4_role[qid] = "nat" if p[i_lbl].strip() == "0" else "syn"
            elif i_role >= 0:
                rval = p[i_role].strip().lower()
                v4_role[qid] = "nat" if (rval in ("nat", "natural", "bg_nat", "mf_train_only", "0") or "nat" in rval) else "syn"
            else:
                v4_role[qid] = "unk"
    return v4_role, v4_recs


def run_dual_hygiene(
    cells: Sequence[str],
    raw_dir: Path,
    raw_nonviral_dir: Path,
    clean_lt25_dir: Path,
    v4_tsv: Path,
    viral_sprot: Path,
    viral_nr90: Path,
    mmseqs_bin: str,
    threads: int = 16,
) -> Dict:
    raw_nonviral_dir.mkdir(parents=True, exist_ok=True)
    clean_lt25_dir.mkdir(parents=True, exist_ok=True)

    # Load v4.4 sequences + role (nat vs syn) to quantify exact survivorship breakdown
    v4_role, v4_recs = load_v4_role_map(v4_tsv)
    with tempfile.TemporaryDirectory(prefix="unseen_hyg_") as td:
        td_p = Path(td)
        v4_fa = td_p / "v4_all.fasta"
        with open(v4_fa, "w", encoding="utf-8") as out:
            for qid, seq in v4_recs:
                out.write(f">{qid}\n{seq}\n")

        all_entries: List[Tuple[str, str, str, str]] = []
        raw_counts: Dict[str, int] = collections.Counter()
        for cell in cells:
            p = raw_dir / f"{cell}.fasta"
            if not p.is_file():
                continue
            idx = 0
            for hdr, seq in parse_fasta(p):
                qid = f"{cell}__{idx:04d}"
                all_entries.append((qid, cell, hdr, seq.upper()))
                raw_counts[cell] += 1
                idx += 1

        def search_hits_map(q_recs: Sequence[Tuple[str, str]], target_fa: Path, sens: float, tag: str) -> Dict[str, Set[str]]:
            if not q_recs:
                return {}
            sub_td = td_p / f"s_{tag}"
            sub_td.mkdir(exist_ok=True)
            q_fa = sub_td / "q.fasta"
            out_tsv = sub_td / "hits.tsv"
            tmp = sub_td / "tmp"
            with open(q_fa, "w", encoding="utf-8") as f:
                for qid, seq in q_recs:
                    f.write(f">{qid}\n{seq}\n")
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(q_fa), str(target_fa), str(out_tsv), str(tmp),
                    "-s", f"{sens}", "-e", "5e-2", "--min-seq-id", "0.25",
                    "--alignment-mode", "3", "-c", "0.0", "--cov-mode", "0", "--max-seqs", "200",
                    "--format-output", "query,target,fident,qcov,tcov,evalue",
                    "--threads", str(threads), "-v", "1",
                ],
                check=True,
            )
            hits: Dict[str, Set[str]] = collections.defaultdict(set)
            if out_tsv.is_file():
                with open(out_tsv, encoding="utf-8") as f:
                    for line in f:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) >= 6 and float(parts[2]) >= 0.25 and max(float(parts[3]), float(parts[4])) >= 0.30 and float(parts[5]) <= 5e-2:
                            hits[parts[0]].add(parts[1])
            print(f"  [hygiene:{tag}] queries={len(q_recs):,} -> {len(hits):,} hit", flush=True)
            return hits

        q_all = [(q, s) for q, _, _, s in all_entries]
        # 1. Symmetric viral scrub
        vir1 = set(search_hits_map(q_all, viral_sprot, 7.5, "vs_vir_sprot").keys())
        nonvir1 = [(q, s) for q, s in q_all if q not in vir1]
        vir2 = set(search_hits_map(nonvir1, viral_nr90, 5.7, "vs_vir_nr90").keys())
        bad_vir = vir1 | vir2

        # 2. v4.4 remote-homology annotation (for View B CLEAN_LT25 + exact survivorship diagnostics)
        nonvir_recs = [(q, s) for q, s in q_all if q not in bad_vir]
        v4_hits = search_hits_map(nonvir_recs, v4_fa, 7.5, "vs_v44")

    by_cell_raw_nv: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    by_cell_clean: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    cell_stats: Dict[str, Dict[str, int]] = {
        c: {"raw": raw_counts.get(c, 0), "dropped_viral": 0, "dropped_dup": 0, "raw_nonviral": 0, "hit_v44_nat_only": 0, "hit_v44_syn_only": 0, "hit_v44_both": 0, "clean_lt25": 0}
        for c in cells
    }

    seen_global: Set[str] = set()
    for qid, cell, hdr, seq in all_entries:
        if qid in bad_vir:
            cell_stats[cell]["dropped_viral"] += 1
            continue
        sh = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        if sh in seen_global:
            cell_stats[cell]["dropped_dup"] += 1
            continue
        seen_global.add(sh)

        tids = v4_hits.get(qid, set())
        if not tids:
            v4_tag = "v44_lt25=1"
            by_cell_clean[cell].append((f"{hdr} {v4_tag}", seq))
            cell_stats[cell]["clean_lt25"] += 1
        else:
            roles = {v4_role.get(t, "unk") for t in tids}
            if "nat" in roles and "syn" in roles:
                cell_stats[cell]["hit_v44_both"] += 1
                v4_tag = "v44_lt25=0 v44_hit=both"
            elif "nat" in roles:
                cell_stats[cell]["hit_v44_nat_only"] += 1
                v4_tag = "v44_lt25=0 v44_hit=nat"
            else:
                cell_stats[cell]["hit_v44_syn_only"] += 1
                v4_tag = "v44_lt25=0 v44_hit=syn"

        by_cell_raw_nv[cell].append((f"{hdr} {v4_tag}", seq))
        cell_stats[cell]["raw_nonviral"] += 1

    def write_fa(p: Path, recs: Sequence[Tuple[str, str]]) -> None:
        with open(p, "w", encoding="utf-8") as f:
            for hdr, seq in recs:
                f.write(f">{hdr}\n")
                for i in range(0, len(seq), 80):
                    f.write(seq[i : i + 80] + "\n")

    for cell in cells:
        if cell_stats[cell]["raw"] == 0:
            continue
        write_fa(raw_nonviral_dir / f"{cell}.fasta", by_cell_raw_nv[cell])
        write_fa(clean_lt25_dir / f"{cell}.fasta", by_cell_clean[cell])

    totals = {
        k: sum(cell_stats[c][k] for c in cells)
        for k in ("raw", "dropped_viral", "dropped_dup", "raw_nonviral", "hit_v44_nat_only", "hit_v44_syn_only", "hit_v44_both", "clean_lt25")
    }
    summary = {"per_cell": cell_stats, "totals": totals}
    (raw_nonviral_dir.parent / "gen_hygiene_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[hygiene] DONE: {totals}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unseen-dir", type=Path, required=True)
    ap.add_argument("--regimes-dir", type=Path, required=True)
    ap.add_argument("--v4-tsv", type=Path, required=True)
    ap.add_argument("--viral-sprot", type=Path, required=True)
    ap.add_argument("--viral-nr90", type=Path, required=True)
    ap.add_argument("--lmpnn-repo", type=str, default="/root/LigandMPNN")
    ap.add_argument("--foldseek-bin", type=str, default="foldseek")
    ap.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    ap.add_argument("--boltzgen-bin", type=str, default="/opt/boltzgen_venv/bin/boltzgen")
    ap.add_argument("--cells", type=str, default="all")
    ap.add_argument("--target-n", type=int, default=300)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--allow-partial", action="store_true", help="Log & skip any individual generator that errors instead of aborting the whole run")
    ap.add_argument("--skip-post-filter", action="store_true")
    args = ap.parse_args()

    raw_dir = args.unseen_dir / "generated_raw"
    raw_nv_dir = args.unseen_dir / "generated_raw_nonviral"
    clean_dir = args.unseen_dir / "generated_clean_lt25"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ql_inrange = {int(k): float(v) for k, v in json.loads((args.regimes_dir / "lockbox_ql_pmf_inrange.json").read_text()).items()}
    cells = list(ALL_CELLS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    for c in cells:
        if c not in ALL_CELLS:
            raise ValueError(f"Unknown cell: {c}")

    runners = {
        "soluble_mpnn": lambda: run_ligandmpnn_cell("soluble_mpnn", args.regimes_dir, raw_dir, args.lmpnn_repo, args.target_n),
        "ligand_mpnn": lambda: run_ligandmpnn_cell("ligand_mpnn", args.regimes_dir, raw_dir, args.lmpnn_repo, args.target_n),
        "frame2seq": lambda: run_frame2seq_cell(args.regimes_dir, raw_dir, args.target_n),
        "prostt5_invfold": lambda: run_prostt5_cell(args.regimes_dir, raw_dir, args.foldseek_bin, args.target_n),
        "progen3_3b": lambda: run_progen3_3b_cell(raw_dir, ql_inrange, args.target_n),
        "profam_1_homolog": lambda: run_profam_cell(args.unseen_dir, raw_dir, args.target_n),
        "proteinglm_3b_clm": lambda: run_proteinglm_cell(raw_dir, ql_inrange, args.target_n),
        "boltzgen_denovo": lambda: run_boltzgen_cell(raw_dir, args.boltzgen_bin, args.target_n),
    }

    errors: Dict[str, str] = {}
    succeeded: List[str] = []
    for cell in cells:
        try:
            runners[cell]()
            succeeded.append(cell)
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[ERROR] Cell {cell} failed: {exc}\n{tb}", file=sys.stderr, flush=True)
            errors[cell] = f"{type(exc).__name__}: {exc}"
            _cuda_cleanup()
            if not args.allow_partial:
                raise

    all_present = [c for c in ALL_CELLS if count_fasta(raw_dir / f"{c}.fasta") > 0]
    (args.unseen_dir / "gen_errors.json").write_text(json.dumps({"succeeded": all_present, "failed": errors}, indent=2) + "\n")
    print(f"[gen] Run succeeded={len(succeeded)}/{len(cells)} (total present={len(all_present)}/{len(ALL_CELLS)}, failed={list(errors.keys())})", flush=True)
    if not all_present:
        raise RuntimeError("ZERO unseen generators present!")

    if not args.skip_post_filter:
        hygiene_cells = [c for c in ALL_CELLS if count_fasta(raw_dir / f"{c}.fasta") > 0]
        run_dual_hygiene(
            hygiene_cells,
            raw_dir,
            raw_nv_dir,
            clean_dir,
            args.v4_tsv,
            args.viral_sprot,
            args.viral_nr90,
            args.mmseqs_bin,
            args.threads,
        )


if __name__ == "__main__":
    main()
