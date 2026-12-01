#!/usr/bin/env python3
"""Wave-7 1:1 Matched-Natural Conditional Protein Sequence Generator (Exact Waves 1-6 Parity).

Generates one clean, valid synthetic counterpart per 0:1 unpaired `AuxNatV26_*` natural target
in a Wave-7 input JSON shard (produced by `round2/build_wave7_matched_nat_inputs.py`), using
the **exact** sampling protocols and hyperparameters from Waves 1-6 across all 9 conditioned cells:

  Structure inverse folding (6 cells; `rec < 0.90`, exact Waves 1-6 protocols & temperature sets):
    - `proteinmpnn`     : ProteinMPNN v_48_020, `T="0.2 0.3 0.4"`, `num_seq=4`, uniform random design pick
    - `saprot`          : SaProt-650M AF2 IF, `protocol="base"` (1-pass, 6 draws), uniform `T in {0.3, 0.5, 0.8}`
    - `esm_if1`         : ESM-IF1 142M GVP-Transformer, uniform `T in {0.3, 0.5, 0.7}`
    - `esm3`            : ESM-3 Open 1.4B (`esm3_sm_open_v1`), `steps=min(L,64)`, `cosine`,
                          Pass 1 `T in {0.5, 0.7, 0.8}`, fallback `T in {0.9, 1.0, 1.1}`
    - `dplm2_invfold`   : DPLM-2 650M, `steps=300`, fixed `annealing@2.0:0.1`, `stochastic1.0`
    - `poet2_struct`    : PoET-2 182M `struct`, fixed `T=1.0`, `top_p=0.95`, `force_consistent=True`

  Homolog conditioning (3 cells; exact Waves 4-6 fixed `(T, top_p)`, unbiased first-valid pick):
    - `protmamba`       : ProtMamba 107M, fixed `T=0.92`, `top_p=0.95`, length-sorted homolog prompt
    - `dayhoff_homolog` : Dayhoff-3B-GR-HM-c, fixed `T=1.0`, `top_p=0.95`, shuffled homolog prompt
    - `poet2_homolog`   : PoET-2 182M `homolog`, fixed `T=1.0`, `top_p=0.95`, shuffled homolog prompt

All Waves 1-6 `gen_*_models.py` scripts and FASTAs remain completely untouched.
Includes incremental `.ckpt.tsv` checkpointing & seamless resume on preemption, plus standardized
`len=<L>` FASTA headers matching `common.save_fasta`.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROUND2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND2_DIR))
from common import (  # noqa: E402
    CANONICAL_AA,
    CANONICAL_AA_STR,
    MAX_LEN,
    MIN_LEN,
    MemorizationFilter,
    is_valid_synthetic_seq,
    pilot_seed_offset,
    resolve_input_path,
    window_sort,
)

AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}

POET2_CKPT_URL = "https://zenodo.org/records/16815645/files/poet-2.ckpt?download=1"


def seq_sha256(seq: str) -> str:
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def banded_nw_identity(s1: str, s2: str, band: int = 32) -> float:
    """Fast NumPy banded Needleman-Wunsch global sequence identity (match=+2, mismatch=-1, gap=-4).

    Returns `matches / max(len(s1), len(s2))` in `[0.0, 1.0]`.
    """
    n, m = len(s1), len(s2)
    if n == 0 or m == 0:
        return 0.0
    if s1 == s2:
        return 1.0
    if abs(n - m) > max(band, int(0.55 * max(n, m))):
        return 0.0
    b = max(band, abs(n - m) + 12)
    a1 = np.frombuffer(s1.encode("ascii"), dtype=np.uint8)
    a2 = np.frombuffer(s2.encode("ascii"), dtype=np.uint8)
    neg_inf = -1_000_000
    width = 2 * b + 1
    dp = np.full(width, neg_inf, dtype=np.int32)
    mc = np.zeros(width, dtype=np.int32)

    offs0 = np.arange(b, min(width, m + b + 1))
    dp[offs0] = -4 * (offs0 - b)
    offsets = np.arange(width, dtype=np.int32) - b

    for i in range(1, n + 1):
        j = i + offsets
        valid = (j >= 0) & (j <= m)
        in_seq = (j >= 1) & (j <= m)
        eq = np.zeros(width, dtype=np.int32)
        eq[in_seq] = (a1[i - 1] == a2[j[in_seq] - 1]).astype(np.int32)

        diag_sc = np.where(in_seq, dp + np.where(eq == 1, 2, -1), neg_inf)
        diag_mc = np.where(in_seq, mc + eq, 0)

        up_sc = np.full(width, neg_inf, dtype=np.int32)
        up_mc = np.zeros(width, dtype=np.int32)
        up_sc[:-1] = dp[1:] - 4
        up_mc[:-1] = mc[1:]

        take_up = up_sc > diag_sc
        cur_sc = np.where(take_up, up_sc, diag_sc)
        cur_mc = np.where(take_up, up_mc, diag_mc)

        if i <= b:
            cur_sc[b - i] = -4 * i
            cur_mc[b - i] = 0

        sc_l = cur_sc.tolist()
        mc_l = cur_mc.tolist()
        lo = max(1, b - i + 1)
        hi = min(width, m - i + b + 1)
        for k in range(lo, hi):
            cand = sc_l[k - 1] - 4
            if cand > sc_l[k]:
                sc_l[k] = cand
                mc_l[k] = mc_l[k - 1]
        dp = np.where(valid, np.array(sc_l, dtype=np.int32), neg_inf)
        mc = np.where(valid, np.array(mc_l, dtype=np.int32), 0)

    end_off = m - n + b
    if 0 <= end_off < width and dp[end_off] > neg_inf // 2:
        return float(mc[end_off]) / float(max(n, m))
    return 0.0


def evaluate_homolog_candidate(
    cand: str,
    target_nat: str,
    siblings: Sequence[str],
    min_id: float = 0.25,
    max_id: float = 0.90,
    min_cov_ratio: float = 0.50,
    mem_filter: Optional[MemorizationFilter] = None,
    seen_seqs: Optional[set] = None,
) -> Tuple[str, float]:
    """Evaluate a homolog-conditioned synthetic candidate without mid-band cherry-picking.

    Checks:
      - `MIN_LEN <= len(cand) <= MAX_LEN`, `is_valid_synthetic_seq`, non-duplicate, non-memorized
      - Length ratio compatible with `min(qcov, tcov) >= 0.50` (`min(L_c, L_n) / max(L_c, L_n) >= min_cov_ratio`)
      - `min_id <= id(cand, target_nat) < max_id` and `< max_id` vs every prompt sibling.
    """
    if not cand or not (MIN_LEN <= len(cand) <= MAX_LEN):
        return "invalid", 0.0
    if not is_valid_synthetic_seq(cand, max_run=9):
        return "invalid", 0.0
    if seen_seqs is not None and cand in seen_seqs:
        return "invalid", 0.0
    if cand == target_nat:
        return "too_close", 1.0

    l_nat = len(target_nat)
    if min(len(cand), l_nat) / max(len(cand), l_nat) < min_cov_ratio:
        return "too_far", 0.0

    if mem_filter is not None and mem_filter.is_memorized(cand):
        return "too_close", 1.0

    tid = banded_nw_identity(cand, target_nat)
    if tid >= max_id:
        return "too_close", tid
    if tid < min_id:
        return "too_far", tid

    for sib in siblings:
        if sib == target_nat:
            continue
        if cand == sib:
            return "too_close", tid
        if min(len(cand), len(sib)) / max(len(cand), len(sib)) >= max_id - 0.02:
            sid = banded_nw_identity(cand, sib)
            if sid >= max_id:
                return "too_close", tid

    return "ok", tid


def parse_foldseek_3di_fasta(fasta_path: Path) -> Dict[str, str]:
    """Parse Foldseek `convert2fasta` 3Di FASTA mapping `aux_id -> lowercase 3Di string`."""
    struc_map: Dict[str, str] = {}
    hdr: Optional[str] = None
    chunks: List[str] = []

    def _clean_key(raw_h: str) -> str:
        tok = raw_h.split()[0]
        tok = tok.replace(".pdb", "")
        if tok.endswith("_A"):
            tok = tok[:-2]
        return tok

    with fasta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if hdr is not None:
                    struc_map[_clean_key(hdr)] = "".join(chunks).lower()
                hdr = s[1:]
                chunks = []
            else:
                chunks.append(s)
        if hdr is not None:
            struc_map[_clean_key(hdr)] = "".join(chunks).lower()
    return struc_map


def extract_foldseek_3di_map(foldseek_bin: str, pdb_files: Sequence[Path]) -> Dict[str, str]:
    """Extract 3Di strings for a batch of single-chain PDB files using Foldseek."""
    fs = shutil.which(foldseek_bin) or foldseek_bin
    if not fs or not Path(fs).is_file():
        raise FileNotFoundError(f"foldseek binary not found: {foldseek_bin}")
    with tempfile.TemporaryDirectory(prefix="w7_foldseek_") as td_s:
        td = Path(td_s)
        pdb_dir = td / "pdbs"
        pdb_dir.mkdir(parents=True, exist_ok=True)
        for p in pdb_files:
            if p.is_file():
                os.symlink(p.resolve(), pdb_dir / p.name)
        db = td / "pdbdb"
        ss_h = td / "ss_db"
        subprocess.run([str(fs), "createdb", str(pdb_dir), str(db), "-v", "0"], check=True)
        subprocess.run([str(fs), "lndb", f"{db}_h", f"{ss_h}_h"], check=True)
        for ext in ("", ".dbtype", ".index"):
            src = Path(f"{db}_ss{ext}")
            dst = Path(f"{ss_h}{ext}")
            if src.exists():
                shutil.copy2(src, dst)
        fasta_3di = td / "saprot_3di.fasta"
        subprocess.run([str(fs), "convert2fasta", str(ss_h), str(fasta_3di), "-v", "0"], check=True)
        return parse_foldseek_3di_fasta(fasta_3di)


def load_checkpoint(ckpt_path: Path) -> Tuple[Dict[str, Tuple[str, str]], set]:
    """Load previously accepted `(aux_id -> (header_meta, seq))` from incremental checkpoint TSV."""
    accepted: Dict[str, Tuple[str, str]] = {}
    seen_seqs: set = set()
    if not ckpt_path.is_file():
        return accepted, seen_seqs
    with ckpt_path.open("r", encoding="utf-8") as fh:
        rd = csv.reader(fh, delimiter="\t")
        for row in rd:
            if len(row) < 3 or row[0] == "aux_id":
                continue
            aid, meta, seq = row[0], row[1], row[2]
            if aid and seq and is_valid_synthetic_seq(seq) and aid not in accepted:
                accepted[aid] = (meta, seq)
                seen_seqs.add(seq)
    return accepted, seen_seqs


def append_checkpoint(ckpt_path: Path, rows: Sequence[Tuple[str, str, str]]) -> None:
    if not rows:
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not ckpt_path.is_file() or ckpt_path.stat().st_size == 0
    with ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        if need_hdr:
            w.writerow(["aux_id", "meta", "seq"])
        for aid, meta, seq in rows:
            w.writerow([aid, meta, seq])


def write_final_fasta(
    out_fasta: Path,
    prefix: str,
    target_order: Sequence[str],
    accepted: Dict[str, Tuple[str, str]],
) -> int:
    """Write deduplicated FASTA in deterministic target order with `len=<L>` header parity."""
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_fasta.with_suffix(f".fasta.{os.getpid()}.tmp")
    written = 0
    with tmp_p.open("w", encoding="utf-8", newline="\n") as fh:
        for aid in target_order:
            rec = accepted.get(aid)
            if rec is None:
                continue
            meta, seq = rec
            meta_clean = re.sub(r"\s+len=\d+\s*$", "", meta.strip())
            written += 1
            fh.write(f">{prefix}_{written:05d} {meta_clean} len={len(seq)}\n{seq}\n")
    tmp_p.replace(out_fasta)
    return written


def _parse_pdb_backbone(pdb_path: Path, expected_seq: Optional[str] = None):
    """Extract N-CA-C coordinates (L, 3, 3), CA pLDDT (L,), and 1-letter sequence from chain A."""
    residues: Dict[Tuple[str, str], Dict[str, Tuple[float, float, float, float]]] = {}
    res_order: List[Tuple[str, str]] = []
    res_names: Dict[Tuple[str, str], str] = {}
    target_chain: Optional[str] = None

    with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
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
    seq_str = "".join(res_names[k] for k in res_order)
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


def _sample_top_p(logits, top_p: float = 0.95):
    import torch

    if top_p >= 1.0:
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_remove = cum_probs > top_p
    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
    sorted_remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
    probs = torch.softmax(sorted_logits, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    return sorted_indices.gather(-1, sampled)


def _ensure_poet2_ckpt(ckpt_path: Path) -> Path:
    import urllib.request

    if ckpt_path.is_file() and ckpt_path.stat().st_size > 100_000_000:
        return ckpt_path
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(f".ckpt.{os.getpid()}.tmp")
    print(f"[PoET-2] Downloading poet-2.ckpt -> {ckpt_path} ...")
    req = urllib.request.Request(POET2_CKPT_URL, headers={"User-Agent": "pangram-bio-w7/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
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


# ---------------------------------------------------------------------------
# Backend 1: ProtMamba (Waves 4-6 parity: T=0.92, top_p=0.95, length-sorted homologs)
# ---------------------------------------------------------------------------
def run_w7_protmamba(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    weights_bin: Path,
    temp: float,
    top_p: float,
    min_id: float,
    max_id: float,
    max_retries: int,
    seed: int,
    max_new_tokens: int = 520,
) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.mamba.modeling_mamba import MambaBlock, MambaConfig, MambaRMSNorm

    AA_TO_ID = {
        "<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3,
        "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11,
        "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18, "Y": 19,
        "M": 20, "H": 21, "W": 22, "C": 23, "X": 24, "B": 25, "U": 26, "Z": 27,
        "O": 28, ".": 29, "-": 30, "<null_1>": 31, "<mask>": 32,
        "<mask-1>": 33, "<mask-2>": 34, "<mask-3>": 35, "<mask-4>": 36, "<mask-5>": 37,
    }
    ID_TO_AA = {v: k for k, v in AA_TO_ID.items()}
    CANONICAL_IDS = sorted([AA_TO_ID[c] for c in CANONICAL_AA])
    cls_id = AA_TO_ID["<cls>"]

    class ProtMambaFast(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = MambaConfig(
                vocab_size=40,
                hidden_size=1024,
                state_size=16,
                num_hidden_layers=16,
                conv_kernel=4,
                expand=2,
                time_step_rank=64,
                residual_in_fp32=False,
            )
            self.embedding = nn.Embedding(40, 512)
            self.position_embedding = nn.Embedding(2048, 512)
            self.layers = nn.ModuleList([MambaBlock(self.config, layer_idx=i) for i in range(16)])
            self.norm_f = MambaRMSNorm(1024, eps=1e-5)
            self.lm_head = nn.Linear(512, 40, bias=False)

        def load_protmamba_weights(self, bin_path: str) -> None:
            sd = torch.load(bin_path, map_location="cpu")
            new_sd = {k.replace("backbone.", "").replace("ckpt_layer.", ""): v for k, v in sd.items()}
            self.load_state_dict(new_sd, strict=True)

        def init_states(self, batch_size: int, device: str = "cuda"):
            conv_states = [torch.zeros(batch_size, 2048, 4, device=device, dtype=torch.bfloat16) for _ in range(16)]
            ssm_states = [torch.zeros(batch_size, 2048, 16, device=device, dtype=torch.float32) for _ in range(16)]
            return conv_states, ssm_states

        def step_token(self, input_id, pos_id, conv_states, ssm_states, active_mask=None):
            x = torch.cat([self.embedding(input_id), self.position_embedding(pos_id)], dim=-1)
            for l_idx, block in enumerate(self.layers):
                residual = x
                h = block.norm(x)
                mixer = block.mixer
                proj = mixer.in_proj(h[:, 0, :])
                hs, gate = proj.chunk(2, dim=-1)

                old_c = conv_states[l_idx]
                new_c = torch.cat([old_c[:, :, 1:], hs.unsqueeze(-1)], dim=-1)
                if active_mask is not None:
                    new_c = torch.where(active_mask[:, None, None], new_c, old_c)
                conv_states[l_idx] = new_c

                conv_out = torch.sum(new_c * mixer.conv1d.weight[:, 0, :], dim=-1) + mixer.conv1d.bias
                hs_act = F.silu(conv_out)

                ssm_params = mixer.x_proj(hs_act)
                dt, B_param, C_param = torch.split(ssm_params, [64, 16, 16], dim=-1)
                dt = F.softplus(mixer.dt_proj(dt)).float()

                A = -torch.exp(mixer.A_log.float())
                dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))
                dB_u = (dt * hs_act.float()).unsqueeze(-1) * B_param.float().unsqueeze(1)

                old_s = ssm_states[l_idx]
                new_s = old_s * dA + dB_u
                if active_mask is not None:
                    new_s = torch.where(active_mask[:, None, None], new_s, old_s)
                ssm_states[l_idx] = new_s

                y = torch.matmul(new_s.to(torch.bfloat16), C_param.unsqueeze(-1)).squeeze(-1)
                y = (y + hs_act * mixer.D.unsqueeze(0)) * F.silu(gate)
                out = mixer.out_proj(y).unsqueeze(1)
                x = residual + out

            x = self.norm_f(x)
            return self.lm_head(x[:, 0, :512])

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(
        f"[W7-ProtMamba] Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} "
        f"(T={temp}, top_p={top_p}, max_new_tokens={max_new_tokens})"
    )
    if not pending:
        n_w = write_final_fasta(out_fasta, "ProtMamba", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} ProtMamba sequences -> {out_fasta}")
        return

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ProtMambaFast()
    model.load_protmamba_weights(str(weights_bin))
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()

    allowed_mask = torch.full((40,), float("-inf"), device="cuda")
    allowed_mask[CANONICAL_IDS] = 0.0
    allowed_with_cls = allowed_mask.clone()
    allowed_with_cls[cls_id] = 0.0

    def encode_entry(item: Dict) -> Tuple[List[int], List[int], int]:
        # Match Waves 4-6 `gen_ar_models.py:run_protmamba`: length-sorted homologs up to 1850 tokens,
        # always ensuring `target_nat` fits in the packed prompt.
        target_nat = str(item.get("nat_seq") or item.get("native_seq") or "")
        raw_homs = [str(s) for s in item.get("homologs", [target_nat]) if all(c in CANONICAL_AA for c in str(s))]
        sibs = sorted([s for s in raw_homs if s != target_nat], key=len)
        budget = max(0, 1850 - (len(target_nat) + 2))
        chosen_sibs: List[str] = []
        used = 0
        for s in sibs:
            if used + len(s) + 1 <= budget:
                chosen_sibs.append(s)
                used += len(s) + 1
        packed = sorted(chosen_sibs + [target_nat], key=len)
        toks: List[int] = []
        pos: List[int] = []
        for s in packed:
            seq_t = [cls_id] + [AA_TO_ID[c] for c in s if c in AA_TO_ID]
            toks.extend(seq_t)
            pos.extend(range(len(seq_t)))
        toks.append(cls_id)
        pos.append(0)
        return toks, pos, len(packed)

    batch_size = 32
    max_new_tokens = max(MIN_LEN + 20, int(max_new_tokens))

    for pass_idx in range(max_retries + 1):
        if not pending:
            break
        next_pending: List[Dict] = []
        pass_reasons: Counter[str] = Counter()
        enc_list = [(item, *encode_entry(item)) for item in pending]
        enc_list = window_sort(enc_list, key=lambda x: len(x[1]), window_size=batch_size * 4, rng=rng)
        reps = 3
        print(f"[W7-ProtMamba] Pass {pass_idx + 1}/{max_retries + 1}: {len(pending)} targets at fixed T={temp:.2f}, top_p={top_p}")

        for b_start in range(0, len(enc_list), batch_size):
            chunk = enc_list[b_start : b_start + batch_size]
            B = len(chunk)
            max_p = max(len(c[1]) for c in chunk)
            p_toks = torch.full((B, max_p), AA_TO_ID["<pad>"], dtype=torch.long, device="cuda")
            p_pos = torch.zeros((B, max_p), dtype=torch.long, device="cuda")
            p_mask = torch.zeros((B, max_p), dtype=torch.bool, device="cuda")
            for bi, (_, toks, pos, _) in enumerate(chunk):
                L_p = len(toks)
                offset = max_p - L_p
                p_toks[bi, offset:] = torch.tensor(toks, dtype=torch.long, device="cuda")
                p_pos[bi, offset:] = torch.tensor(pos, dtype=torch.long, device="cuda").clamp(0, 2047)
                p_mask[bi, offset:] = True

            with torch.no_grad():
                conv_s, ssm_s = model.init_states(B, device="cuda")
                logits_b = None
                for step in range(max_p):
                    logits_b = model.step_token(
                        p_toks[:, step : step + 1],
                        p_pos[:, step : step + 1],
                        conv_s,
                        ssm_s,
                        active_mask=p_mask[:, step],
                    )

                conv_s = [c.repeat_interleave(reps, dim=0).contiguous() for c in conv_s]
                ssm_s = [s.repeat_interleave(reps, dim=0).contiguous() for s in ssm_s]
                logits = logits_b.repeat_interleave(reps, dim=0)
                B_exp = B * reps

                gen_ids: List[List[int]] = [[] for _ in range(B_exp)]
                finished = torch.zeros(B_exp, dtype=torch.bool, device="cuda")
                for g_step in range(1, max_new_tokens + 1):
                    step_logits = logits.float() / temp
                    step_logits = step_logits + (allowed_with_cls if g_step > MIN_LEN else allowed_mask)
                    nxt = _sample_top_p(step_logits, top_p=top_p).squeeze(-1)
                    nxt_cpu = nxt.tolist()
                    for bi_e in range(B_exp):
                        if not finished[bi_e]:
                            tid = nxt_cpu[bi_e]
                            if tid == cls_id:
                                finished[bi_e] = True
                            else:
                                gen_ids[bi_e].append(tid)
                    if bool(finished.all()):
                        break
                    pos_t = torch.full((B_exp, 1), min(g_step, 2047), dtype=torch.long, device="cuda")
                    logits = model.step_token(
                        nxt.unsqueeze(1), pos_t, conv_s, ssm_s, active_mask=(~finished)
                    )

            ckpt_rows: List[Tuple[str, str, str]] = []
            for bi, (item, _, _, n_ctx) in enumerate(chunk):
                aid = item["aux_id"]
                chosen_seq = None
                chosen_id = 0.0
                fail_statuses: List[str] = []
                rep_order = list(range(reps))
                rng.shuffle(rep_order)
                for r_i in rep_order:
                    bi_e = bi * reps + r_i
                    if not bool(finished[bi_e]):
                        fail_statuses.append("non_eos")
                        continue
                    seq = "".join(ID_TO_AA[t] for t in gen_ids[bi_e] if t in ID_TO_AA)
                    target_nat_i = str(item.get("nat_seq") or item.get("native_seq") or "")
                    st_eval, approx_id = evaluate_homolog_candidate(
                        seq,
                        target_nat=target_nat_i,
                        siblings=item.get("homologs", []),
                        min_id=min_id,
                        max_id=max_id,
                        mem_filter=mem_filter,
                        seen_seqs=seen_seqs,
                    )
                    if st_eval == "ok":
                        chosen_seq = seq
                        chosen_id = approx_id
                        break
                    fail_statuses.append(st_eval)

                if chosen_seq is not None:
                    seen_seqs.add(chosen_seq)
                    span_tok = f" span={item['span']}" if item.get("span") else ""
                    nat_sha = str(item.get("nat_seq_sha256") or seq_sha256(str(item.get("nat_seq") or item.get("native_seq") or "")))
                    meta = (
                        f"model=ProtMamba-Long-foundation ctx={aid} aux_id={aid} "
                        f"stratum={item['stratum']}{span_tok} nat_sha256={nat_sha[:16]} "
                        f"n_ctx={n_ctx} approx_id={chosen_id:.3f} T={temp} topp={top_p} "
                        f"cell={cell_tag}"
                    )
                    accepted[aid] = (meta, chosen_seq)
                    ckpt_rows.append((aid, meta, chosen_seq))
                else:
                    reason = Counter(fail_statuses).most_common(1)[0][0] if fail_statuses else "invalid"
                    pass_reasons[reason] += 1
                    next_pending.append(item)

            append_checkpoint(ckpt_path, ckpt_rows)
            if ((b_start // batch_size) + 1) % 5 == 0 or b_start + B >= len(enc_list):
                print(
                    f"  [ProtMamba p{pass_idx + 1}] {min(b_start + B, len(enc_list))}/{len(enc_list)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )
        print(f"  [ProtMamba p{pass_idx + 1}] remaining={len(next_pending)} reasons={dict(pass_reasons)}")
        pending = next_pending

    n_w = write_final_fasta(out_fasta, "ProtMamba", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) ProtMamba seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 2: Dayhoff-3B-GR-HM-c (Waves 4-6 parity: T=1.0, top_p=0.95, shuffled homologs)
# ---------------------------------------------------------------------------
def run_w7_dayhoff_homolog(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    dayhoff_id: str,
    temp: float,
    top_p: float,
    min_id: float,
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, SuppressTokensLogitsProcessor

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    short_tag = dayhoff_id.split("/")[-1]
    print(f"[W7-Dayhoff] ({dayhoff_id}) Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (T={temp}, top_p={top_p})")
    if not pending:
        n_w = write_final_fasta(out_fasta, "Dayhoff", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} Dayhoff sequences -> {out_fasta}")
        return

    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(dayhoff_id, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(dayhoff_id, torch_dtype=torch.bfloat16, trust_remote_code=True)
        .cuda()
        .eval()
    )

    SEP = "/"
    START_UL = "{"

    def tok_id(ch: str) -> int:
        alphabet = getattr(tok, "alphabet", None)
        if alphabet is not None and ch in alphabet:
            return alphabet.index(ch)
        return int(tok.convert_tokens_to_ids(ch))

    eos_id = tok_id(SEP)
    vocab_size = max(len(getattr(tok, "alphabet", None) or tok), int(getattr(model.config, "vocab_size", 0)))
    allowed_ids = {tok_id(aa) for aa in CANONICAL_AA_STR} | {eos_id}
    sup = SuppressTokensLogitsProcessor([t for t in range(vocab_size) if t not in allowed_ids], device="cuda")

    tok.padding_side = "left"
    pad_id = (
        int(tok.pad_token_id)
        if tok.pad_token_id is not None
        else int(getattr(model.config, "pad_token_id", eos_id) or eos_id)
    )
    raw_gpu_gib = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 24.0
    workers_per_gpu = max(1, int(os.environ.get("W7_WORKERS_PER_GPU", "1")))
    gpu_gib = raw_gpu_gib / float(workers_per_gpu)

    def build_prompt(item: Dict) -> Tuple[str, int]:
        # Match Waves 4-6 `gen_wave4_models.py:run_dayhoff`: shuffled homologs up to 1850 tokens,
        # always guaranteeing `target_nat` is in the packed set.
        target_nat = str(item["nat_seq"])
        sibs = [str(s) for s in item.get("homologs", [target_nat]) if str(s) != target_nat and all(c in CANONICAL_AA for c in str(s))]
        rng.shuffle(sibs)
        budget = max(0, 1850 - (len(target_nat) + 2))
        chosen_sibs: List[str] = []
        used = 0
        for s in sibs:
            if used + len(s) + 1 <= budget:
                chosen_sibs.append(s)
                used += len(s) + 1
        packed = chosen_sibs + [target_nat]
        rng.shuffle(packed)
        return START_UL + SEP.join(packed) + SEP, len(packed)

    gen_kwargs = dict(
        do_sample=True,
        temperature=temp,
        min_new_tokens=MIN_LEN,
        max_new_tokens=MAX_LEN + 2,
        num_beams=1,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        logits_processor=[sup],
        use_cache=True,
    )
    if top_p < 1.0:
        gen_kwargs["top_p"] = top_p

    for pass_idx in range(max_retries + 1):
        if not pending:
            break
        n_ret = 2
        batch_size = 8 if gpu_gib < 34.0 else 16
        next_pending: List[Dict] = []
        pass_reasons: Counter[str] = Counter()
        prepared = [(item, *build_prompt(item)) for item in pending]
        prepared = window_sort(prepared, key=lambda x: len(x[1]), window_size=batch_size * 4, rng=rng)
        print(f"[W7-Dayhoff] Pass {pass_idx + 1}/{max_retries + 1}: {len(pending)} targets at fixed T={temp}, top_p={top_p}")

        for b_start in range(0, len(prepared), batch_size):
            chunk = prepared[b_start : b_start + batch_size]
            prompts_b = [p for _, p, _ in chunk]
            enc = tok(prompts_b, return_tensors="pt", padding=True, return_token_type_ids=False)
            input_ids = enc["input_ids"].cuda()
            attn_mask = enc["attention_mask"].cuda()
            prompt_len = input_ids.shape[1]

            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    attention_mask=attn_mask,
                    num_return_sequences=n_ret,
                    **gen_kwargs,
                )

            rows_post = out[:, prompt_len:].tolist()
            ckpt_rows: List[Tuple[str, str, str]] = []
            for idx_c, (item, _, n_ctx) in enumerate(chunk):
                aid = item["aux_id"]
                chosen_seq = None
                chosen_id = 0.0
                fail_statuses: List[str] = []
                for row in rows_post[idx_c * n_ret : (idx_c + 1) * n_ret]:
                    if eos_id not in row:
                        fail_statuses.append("non_eos")
                        continue
                    stop_pos = row.index(eos_id)
                    s = "".join(
                        ch
                        for ch in tok.decode(row[:stop_pos], skip_special_tokens=False).replace(" ", "")
                        if ch in CANONICAL_AA
                    )
                    if len(s) != stop_pos:
                        fail_statuses.append("invalid")
                        continue
                    st_eval, fid = evaluate_homolog_candidate(
                        s,
                        target_nat=item["nat_seq"],
                        siblings=item.get("homologs", []),
                        min_id=min_id,
                        max_id=max_id,
                        mem_filter=mem_filter,
                        seen_seqs=seen_seqs,
                    )
                    if st_eval == "ok":
                        chosen_seq = s
                        chosen_id = fid
                        break
                    fail_statuses.append(st_eval)

                if chosen_seq is not None:
                    seen_seqs.add(chosen_seq)
                    span_tok = f" span={item['span']}" if item.get("span") else ""
                    meta = (
                        f"model={short_tag} protocol=homolog ctx={aid} aux_id={aid} "
                        f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                        f"n_ctx={n_ctx} approx_id={chosen_id:.3f} T={temp} topp={top_p} "
                        f"cell={cell_tag}"
                    )
                    accepted[aid] = (meta, chosen_seq)
                    ckpt_rows.append((aid, meta, chosen_seq))
                else:
                    reason = Counter(fail_statuses).most_common(1)[0][0] if fail_statuses else "invalid"
                    pass_reasons[reason] += 1
                    next_pending.append(item)

            append_checkpoint(ckpt_path, ckpt_rows)
            if ((b_start // batch_size) + 1) % 4 == 0 or b_start + len(chunk) >= len(prepared):
                print(
                    f"  [Dayhoff p{pass_idx + 1}] {min(b_start + len(chunk), len(prepared))}/{len(prepared)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )
        print(f"  [Dayhoff p{pass_idx + 1}] remaining={len(next_pending)} reasons={dict(pass_reasons)}")
        pending = next_pending

    n_w = write_final_fasta(out_fasta, "Dayhoff", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) Dayhoff seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 3 & 4: PoET-2 homolog & struct (Waves 4-6 parity: T=1.0, top_p=0.95)
# ---------------------------------------------------------------------------
def run_w7_poet2(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    protocol: str,
    mem_filter: MemorizationFilter,
    poet2_repo: Path,
    poet2_ckpt: Path,
    pdb_root: Optional[Path],
    temp: float,
    top_p: float,
    min_id: float,
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import torch

    if poet2_repo.exists():
        src_dir = poet2_repo / "src"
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

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(f"[W7-PoET2:{protocol}] Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (T={temp}, top_p={top_p})")
    if not pending:
        n_w = write_final_fasta(out_fasta, "PoET2", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} PoET-2 {protocol} sequences -> {out_fasta}")
        return

    torch.manual_seed(seed)
    rng = random.Random(seed)
    ckpt_p = _ensure_poet2_ckpt(poet2_ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = helpers.load_model(path=ckpt_p, device=device)
    model.eval()
    alphabet = Alphabet()
    stop_tok = int(alphabet.stop_token)
    gap_tok = int(alphabet.gap_token)
    start_tok = int(alphabet.start_token)

    def decode_rows(seq_tensor, min_len: int = MIN_LEN, max_len: int = MAX_LEN, accept_gap_stop: bool = False) -> List[str]:
        out: List[str] = []
        for row in seq_tensor.tolist():
            body = row[1:]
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

    if protocol == "homolog":
        reps = 4
        for idx_c, item in enumerate(pending, 1):
            aid = item["aux_id"]
            target_nat = str(item["nat_seq"])
            sibs = [str(s) for s in item.get("homologs", [target_nat]) if str(s) != target_nat and all(c in CANONICAL_AA for c in str(s))]
            rng.shuffle(sibs)
            packed: List[helpers.NamedInput] = [helpers.NamedInput(target_nat.encode())]
            tok_budget = len(target_nat) + 2
            for s in sibs:
                if tok_budget + len(s) + 2 > 4096:
                    break
                packed.append(helpers.NamedInput(s.encode()))
                tok_budget += len(s) + 2
            rng.shuffle(packed)

            memory, _ = helpers.compute_memory(model=model, prompts=[packed])
            chosen_seq = None
            chosen_id = 0.0

            for _att in range(max_retries + 1):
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
                        top_k=0,
                        top_p=top_p,
                        temperature=temp,
                        force_consistent=False,
                    )
                for s in decode_rows(sequences):
                    st_eval, fid = evaluate_homolog_candidate(
                        s,
                        target_nat=target_nat,
                        siblings=item.get("homologs", []),
                        min_id=min_id,
                        max_id=max_id,
                        mem_filter=mem_filter,
                        seen_seqs=seen_seqs,
                    )
                    if st_eval == "ok":
                        chosen_seq = s
                        chosen_id = fid
                        break
                if chosen_seq is not None:
                    break

            if chosen_seq is not None:
                seen_seqs.add(chosen_seq)
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model=PoET-2_182M protocol=homolog ctx={aid} aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"n_ctx={len(packed)} approx_id={chosen_id:.3f} T={temp} topp={top_p} "
                    f"cell={cell_tag}"
                )
                accepted[aid] = (meta, chosen_seq)
                append_checkpoint(ckpt_path, [(aid, meta, chosen_seq)])

            if idx_c % 25 == 0 or idx_c == len(pending):
                print(
                    f"  [PoET2 homolog] {idx_c}/{len(pending)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )
    else:
        # protocol == "struct" (Waves 4-6 parity: fixed T=1.0, top_p=0.95, force_consistent=True, rec < 0.90)
        assert pdb_root is not None
        for idx_e, item in enumerate(pending, 1):
            aid = item["aux_id"]
            acc = item["acc"]
            pdb_p = pdb_root / item["pdb_relpath"]
            if not pdb_p.is_file():
                continue
            parsed = _parse_pdb_backbone(pdb_p, expected_seq=item.get("native_seq"))
            if parsed is None:
                continue
            atomx, plddt, wt = parsed
            L = len(wt)
            if not (MIN_LEN <= L <= MAX_LEN):
                continue

            q = helpers.NamedInput(sequence=(b"X" * L), plddt=plddt, atomx=atomx).enforce()
            memory, ys_ref = helpers.compute_memory(model=model, prompts=[[q]])
            tok = helpers.tokenize_seqs([q], device=device)

            chosen_seq = None
            chosen_rec = 0.0
            for _att in range(max_retries + 1):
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
                        top_k=0,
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
                if rec >= max_id or not is_valid_synthetic_seq(s) or s in seen_seqs:
                    continue
                if mem_filter.is_memorized(s):
                    continue
                chosen_seq = s
                chosen_rec = rec
                break

            if chosen_seq is not None:
                seen_seqs.add(chosen_seq)
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model=PoET-2_182M protocol=struct pdb=AF-{acc} aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"T={temp} topp={top_p} rec={chosen_rec:.2f} target_L={L} cell={cell_tag}"
                )
                accepted[aid] = (meta, chosen_seq)
                append_checkpoint(ckpt_path, [(aid, meta, chosen_seq)])

            if idx_e % 15 == 0 or idx_e == len(pending):
                print(
                    f"  [PoET2 struct] {idx_e}/{len(pending)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )

    n_w = write_final_fasta(out_fasta, "PoET2", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) PoET-2 {protocol} seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 5: ESM-IF1 (Round 2 & Wave 5.5 parity: uniform T in {0.3, 0.5, 0.7}, rec < 0.90)
# ---------------------------------------------------------------------------
def run_w7_esm_if1(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    pdb_root: Path,
    temps: Sequence[float],
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import esm
    import esm.inverse_folding
    import torch
    import torch.nn.functional as F
    from esm.inverse_folding.util import CoordBatchConverter

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(f"[W7-ESM-IF1] Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (temps={list(temps)})")
    if not pending:
        n_w = write_final_fasta(out_fasta, "ESM-IF1", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} ESM-IF1 sequences -> {out_fasta}")
        return

    rng = random.Random(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model, _ = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.cuda().eval()

    loaded: List[Tuple[Dict, np.ndarray, str]] = []
    load_errors = 0
    for item in pending:
        pdb_p = pdb_root / item["pdb_relpath"]
        if not pdb_p.is_file():
            load_errors += 1
            continue
        try:
            struct = esm.inverse_folding.util.load_structure(str(pdb_p))
            coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(struct)
            if len(coords) == int(item["length"]) and native_seq == item["native_seq"]:
                loaded.append((item, coords, native_seq))
            else:
                load_errors += 1
        except Exception as exc:
            load_errors += 1
            if load_errors <= 5:
                print(f"[W7-ESM-IF1] WARN failed loading {item['aux_id']} ({pdb_p}): {exc}", file=sys.stderr)
    print(f"[W7-ESM-IF1] Loaded {len(loaded)}/{len(pending)} clean backbone coordinate tensors (errors={load_errors}).")
    if not loaded:
        raise RuntimeError("ESM-IF1 loaded 0 valid structures")

    loaded = window_sort(loaded, key=lambda x: len(x[1]), window_size=64, rng=rng)
    dictionary = model.decoder.dictionary
    batch_converter = CoordBatchConverter(dictionary)
    mask_idx = dictionary.get_idx("<mask>")
    cath_idx = dictionary.get_idx("<cath>")
    valid_ids = [dictionary.get_idx(c) for c in CANONICAL_AA if c in dictionary.tok_to_idx]

    batch_size = 16
    n_attempts = max(4, max_retries + 2)

    for b_start in range(0, len(loaded), batch_size):
        chunk = loaded[b_start : b_start + batch_size]
        B = len(chunk)
        max_L = max(len(c[1]) for c in chunk)
        # Match `gen_structure_models.py:run_esm_if1`: draw per-monomer temperature uniformly from [0.3, 0.5, 0.7]
        cur_temps = [float(rng.choice(temps)) for _ in range(B)]
        done_b = [False] * B

        batch_coords, confidence, _, _, padding_mask = batch_converter(
            [(c[1], None, None) for c in chunk], device="cuda"
        )
        with torch.no_grad():
            full_encoder_out = model.encoder(batch_coords, padding_mask, confidence)

        ckpt_rows: List[Tuple[str, str, str]] = []
        for _att in range(n_attempts):
            rem_idx = [bi for bi in range(B) if not done_b[bi]]
            if not rem_idx:
                break
            if len(rem_idx) == B:
                sub_chunk = chunk
                sub_enc = full_encoder_out
                sub_max_L = max_L
            else:
                sub_chunk = [chunk[bi] for bi in rem_idx]
                sub_max_L = max(len(c[1]) for c in sub_chunk)
                sub_coords, sub_conf, _, _, sub_pad = batch_converter(
                    [(c[1], None, None) for c in sub_chunk], device="cuda"
                )
                with torch.no_grad():
                    sub_enc = model.encoder(sub_coords, sub_pad, sub_conf)

            B_sub = len(rem_idx)
            batch_temps = torch.tensor([cur_temps[bi] for bi in rem_idx], device="cuda", dtype=torch.float32)
            sampled_tokens = torch.full((B_sub, 1 + sub_max_L), mask_idx, dtype=torch.long, device="cuda")
            sampled_tokens[:, 0] = cath_idx
            incremental_state: Dict = {}
            with torch.no_grad():
                for i in range(1, sub_max_L + 1):
                    logits, _ = model.decoder(
                        sampled_tokens[:, :i],
                        sub_enc,
                        incremental_state=incremental_state,
                    )
                    step_logits = logits[:, :, -1].float() / batch_temps.unsqueeze(-1)
                    mask = torch.full_like(step_logits, float("-inf"))
                    mask[:, valid_ids] = step_logits[:, valid_ids]
                    probs = F.softmax(mask, dim=-1)
                    sampled_tokens[:, i] = torch.multinomial(probs, 1).squeeze(-1)

            rows = sampled_tokens[:, 1:].tolist()
            for sub_i, bi in enumerate(rem_idx):
                item, coords, native_seq = chunk[bi]
                L_b = len(coords)
                seq_str = "".join(dictionary.get_tok(tid) for tid in rows[sub_i][:L_b])
                if len(seq_str) != L_b or any(c not in CANONICAL_AA for c in seq_str):
                    continue
                rec = sum(a == b for a, b in zip(seq_str, native_seq)) / L_b
                if rec >= max_id or not is_valid_synthetic_seq(seq_str) or seq_str in seen_seqs:
                    continue
                if mem_filter.is_memorized(seq_str):
                    continue
                done_b[bi] = True
                seen_seqs.add(seq_str)
                aid = item["aux_id"]
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model=esm_if1_142M pdb=AF-{item['acc']} aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"T={cur_temps[bi]:.1f} rec={rec:.2f} target_L={L_b} cell={cell_tag}"
                )
                accepted[aid] = (meta, seq_str)
                ckpt_rows.append((aid, meta, seq_str))

        append_checkpoint(ckpt_path, ckpt_rows)
        if ((b_start // batch_size) + 1) % 8 == 0 or b_start + B >= len(loaded):
            print(
                f"  [ESM-IF1] {min(b_start + B, len(loaded))}/{len(loaded)} -> "
                f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
            )

    n_w = write_final_fasta(out_fasta, "ESM-IF1", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) ESM-IF1 seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 6: ESM-3 Open (Round 2 parity: esm3_sm_open_v1, steps=min(L,64), cosine,
#            Pass 1 T in {0.5, 0.7, 0.8}, fallback T in {0.9, 1.0, 1.1}, rec < 0.90)
# ---------------------------------------------------------------------------
def run_w7_esm3(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    pdb_root: Path,
    temps: Sequence[float],
    esm3_steps: int,
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import torch
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, GenerationConfig

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(f"[W7-ESM-3_Open] Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (temps={list(temps)})")
    if not pending:
        n_w = write_final_fasta(out_fasta, "ESM-3_Open", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} ESM-3_Open sequences -> {out_fasta}")
        return

    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda").eval()

    loaded: List[Tuple[Dict, object, str]] = []
    load_errors = 0
    for item in pending:
        pdb_p = pdb_root / item["pdb_relpath"]
        if not pdb_p.is_file():
            load_errors += 1
            continue
        try:
            prot = ESMProtein.from_pdb(str(pdb_p))
            wt = prot.sequence or str(item["native_seq"])
            if len(wt) == int(item["length"]) and wt == item["native_seq"] and prot.coordinates is not None:
                loaded.append((item, prot.coordinates, wt))
            else:
                load_errors += 1
        except Exception as exc:
            load_errors += 1
            if load_errors <= 5:
                print(f"[W7-ESM-3_Open] WARN failed loading {item['aux_id']} ({pdb_p}): {exc}", file=sys.stderr)
    print(f"[W7-ESM-3_Open] Loaded {len(loaded)}/{len(pending)} structure prompts (errors={load_errors}).")
    if not loaded:
        raise RuntimeError("ESM-3_Open loaded 0 valid structures")

    loaded = window_sort(loaded, key=lambda x: len(x[2]), window_size=64, rng=rng)
    batch_size = 4

    for pass_num in range(max_retries + 1):
        remaining = [row for row in loaded if row[0]["aux_id"] not in accepted]
        if not remaining:
            break
        # Match Round 2 `gen_structure_models.py:run_esm3`: Pass 1 [0.5, 0.7, 0.8], Pass 2+ [0.9, 1.0, 1.1]
        pass_temps = list(temps) if pass_num == 0 else [0.9, 1.0, 1.1]
        print(f"[W7-ESM-3_Open] Pass {pass_num + 1}/{max_retries + 1}: {len(remaining)} targets, temps={pass_temps}")

        for start in range(0, len(remaining), batch_size):
            chunk = remaining[start : start + batch_size]
            prompts, configs, meta_info = [], [], []
            for item, coords, wt in chunk:
                L = len(wt)
                steps = min(L, esm3_steps) if esm3_steps > 0 else min(L, 64)
                temp = float(rng.choice(pass_temps))
                prompts.append(ESMProtein(coordinates=coords, sequence="_" * L))
                configs.append(GenerationConfig(track="sequence", num_steps=steps, temperature=temp, schedule="cosine"))
                meta_info.append((item, L, steps, temp, wt))

            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs = model.batch_generate(prompts, configs)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                outs = []
                for p_one, c_one in zip(prompts, configs):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outs.append(model.batch_generate([p_one], [c_one])[0])

            ckpt_rows: List[Tuple[str, str, str]] = []
            for out_p, (item, L, steps, temp, wt) in zip(outs, meta_info):
                aid = item["aux_id"]
                if aid in accepted:
                    continue
                s = (getattr(out_p, "sequence", "") or "").upper()
                if len(s) != L or any(c not in CANONICAL_AA for c in s):
                    continue
                rec = sum(a == b for a, b in zip(s, wt)) / L
                if rec >= max_id or not is_valid_synthetic_seq(s) or s in seen_seqs:
                    continue
                if mem_filter.is_memorized(s):
                    continue
                seen_seqs.add(s)
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model=esm3_sm_open_v1 pdb=AF-{item['acc']} aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"steps={steps} T={temp} rec={rec:.2f} target_L={L} cell={cell_tag}"
                )
                accepted[aid] = (meta, s)
                ckpt_rows.append((aid, meta, s))

            append_checkpoint(ckpt_path, ckpt_rows)
            if ((start // batch_size) + 1) % 6 == 0 or start + batch_size >= len(remaining):
                print(
                    f"  [ESM-3_Open p{pass_num + 1}] {min(start + batch_size, len(remaining))}/{len(remaining)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )

    n_w = write_final_fasta(out_fasta, "ESM-3_Open", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) ESM-3_Open seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 7: ProteinMPNN (Round 2 parity: v_48_020, T="0.2 0.3 0.4", uniform pick, rec < 0.90)
# ---------------------------------------------------------------------------
def run_w7_proteinmpnn(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    pdb_root: Path,
    mpnn_repo: Path,
    variant: str,
    sampling_temp: str,
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(f"[W7-ProteinMPNN] ({variant}) Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (temps='{sampling_temp}')")
    if not pending:
        n_w = write_final_fasta(out_fasta, "ProteinMPNN", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} ProteinMPNN sequences -> {out_fasta}")
        return

    rng = random.Random(seed)
    item_by_aid = {e["aux_id"]: e for e in entries}

    for pass_idx in range(max_retries + 1):
        if not pending:
            break
        with tempfile.TemporaryDirectory(prefix=f"w7_mpnn_p{pass_idx}_") as td_s:
            work_dir = Path(td_s)
            pdb_dir = work_dir / "pdbs"
            pdb_dir.mkdir(parents=True, exist_ok=True)
            linked = 0
            for item in pending:
                src_p = pdb_root / item["pdb_relpath"]
                if src_p.is_file():
                    os.symlink(src_p.resolve(), pdb_dir / f"{item['aux_id']}.pdb")
                    linked += 1
            if linked == 0:
                break
            jsonl_path = work_dir / "parsed_pdbs.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    str(mpnn_repo / "helper_scripts" / "parse_multiple_chains.py"),
                    f"--input_path={pdb_dir}",
                    f"--output_path={jsonl_path}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(mpnn_repo / "protein_mpnn_run.py"),
                    "--jsonl_path", str(jsonl_path),
                    "--out_folder", str(work_dir),
                    "--model_name", variant,
                    "--num_seq_per_target", "4",
                    "--sampling_temp", sampling_temp,
                    "--backbone_noise", "0.0",
                    "--seed", str(seed + pass_idx * 97),
                    "--batch_size", "2",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )

            ckpt_rows: List[Tuple[str, str, str]] = []
            for fa_file in sorted(glob.glob(str(work_dir / "seqs" / "*.fa"))):
                aid = Path(fa_file).stem
                item = item_by_aid.get(aid)
                if item is None or aid in accepted:
                    continue
                wt = str(item["native_seq"])
                exp_L = len(wt)
                lines = [l.strip() for l in Path(fa_file).read_text(encoding="utf-8").splitlines() if l.strip()]
                per_target_designs: List[Tuple[str, str, float, str]] = []
                for i in range(2, len(lines) - 1, 2):
                    hdr = lines[i][1:]
                    raw_seq = lines[i + 1].strip().upper()
                    if "/" in raw_seq or len(raw_seq) != exp_L or any(c not in CANONICAL_AA for c in raw_seq):
                        continue
                    if not is_valid_synthetic_seq(raw_seq) or raw_seq in seen_seqs:
                        continue
                    if mem_filter.is_memorized(raw_seq):
                        continue
                    rec = sum(a == b for a, b in zip(raw_seq, wt)) / exp_L
                    if rec >= max_id:
                        continue
                    m_t = re.search(r"T=([0-9.]+)", hdr)
                    m_sc = re.search(r"score=([0-9.]+)", hdr)
                    t_val = m_t.group(1) if m_t else "0.2"
                    sc_val = m_sc.group(1) if m_sc else "0.0"
                    per_target_designs.append((t_val, sc_val, rec, raw_seq))
                if per_target_designs:
                    # Match Round 2 `gen_structure_models.py:run_mpnn`: uniform shuffle across T={0.2, 0.3, 0.4}
                    rng.shuffle(per_target_designs)
                    t_val, sc_val, rec, best_seq = per_target_designs[0]
                    seen_seqs.add(best_seq)
                    span_tok = f" span={item['span']}" if item.get("span") else ""
                    meta = (
                        f"model=ProteinMPNN_{variant} pdb=AF-{item['acc']} aux_id={aid} "
                        f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                        f"T={t_val} score={sc_val} seq_recovery={rec:.2f} bb_noise=0.0 target_L={exp_L} cell={cell_tag}"
                    )
                    accepted[aid] = (meta, best_seq)
                    ckpt_rows.append((aid, meta, best_seq))

            append_checkpoint(ckpt_path, ckpt_rows)
            pending = [e for e in pending if e["aux_id"] not in accepted]
            print(
                f"  [ProteinMPNN p{pass_idx + 1} T='{sampling_temp}'] accepted={len(accepted)}/{len(entries)} "
                f"remaining={len(pending)} ({time.time() - t0:.1f}s)"
            )

    n_w = write_final_fasta(out_fasta, "ProteinMPNN", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) ProteinMPNN seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 8: SaProt-650M (Round 2 parity: protocol="base" 1-pass, T in {0.3, 0.5, 0.8}, rec < 0.90)
# ---------------------------------------------------------------------------
def run_w7_saprot(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    pdb_root: Path,
    foldseek_bin: str,
    temps: Sequence[float],
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import torch
    from transformers import EsmForMaskedLM, EsmTokenizer

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    print(f"[W7-SaProt] Total={len(entries)}, resumed={len(accepted)}, pending={len(pending)} (protocol=base, temps={list(temps)})")
    if not pending:
        n_w = write_final_fasta(out_fasta, "Saprot", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} SaProt sequences -> {out_fasta}")
        return

    pdb_files = [pdb_root / e["pdb_relpath"] for e in pending if (pdb_root / e["pdb_relpath"]).is_file()]
    struc_3di_map = extract_foldseek_3di_map(foldseek_bin, pdb_files)
    print(f"[W7-SaProt] Extracted {len(struc_3di_map):,}/{len(pdb_files):,} Foldseek 3Di strings ({time.time() - t0:.1f}s)")

    rng = random.Random(seed)
    torch.manual_seed(seed)
    model_name = "westlake-repl/SaProt_650M_AF2_inverse_folding"
    tok = EsmTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda().eval()

    vocab = tok.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    valid_token_ids = [tid for tid, tstr in id_to_tok.items() if len(tstr) == 2 and tstr[0] in CANONICAL_AA]
    valid_mask = torch.full((len(vocab),), float("-inf"), device="cuda")
    valid_mask[valid_token_ids] = 0.0

    def predict_logits(sa_seq: str):
        inputs = {k: v.cuda() for k, v in tok(sa_seq, return_tensors="pt").items()}
        with torch.no_grad():
            return model(**inputs).logits[0, 1:-1].float() + valid_mask.unsqueeze(0)

    ckpt_buf: List[Tuple[str, str, str]] = []

    for idx_e, item in enumerate(pending, 1):
        aid = item["aux_id"]
        wt = str(item["native_seq"])
        L = len(wt)
        struc_seq = struc_3di_map.get(aid, "")
        if len(struc_seq) != L:
            continue

        # Match Round 2 `gen_structure_models.py:run_saprot`: 1-pass masked forward `#s#s...`,
        # uniform draw from [0.3, 0.5, 0.8], 6 multinomial draws per attempt, `rec < 0.90`.
        logits = predict_logits("".join(f"#{s}" for s in struc_seq))
        for _att in range(max_retries + 1):
            chosen_temp = float(rng.choice(temps))
            probs = torch.softmax(logits / chosen_temp, dim=-1)
            draws = torch.multinomial(probs, 6, replacement=True).permute(1, 0).tolist()
            matched = False
            for row in draws:
                pred_aa = "".join(id_to_tok[t][0] for t in row if id_to_tok[t][0] in CANONICAL_AA)
                if len(pred_aa) != L or pred_aa in seen_seqs:
                    continue
                rec = sum(a == b for a, b in zip(pred_aa, wt)) / L
                if rec >= max_id or not is_valid_synthetic_seq(pred_aa):
                    continue
                if mem_filter.is_memorized(pred_aa):
                    continue
                seen_seqs.add(pred_aa)
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model=SaProt_650M_AF2_IF pdb=AF-{item['acc']} chain=AF-{item['acc']}_A aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"T={chosen_temp} rec={rec:.2f} target_L={L} cell={cell_tag}"
                )
                accepted[aid] = (meta, pred_aa)
                ckpt_buf.append((aid, meta, pred_aa))
                matched = True
                break
            if matched:
                break

        if len(ckpt_buf) >= 25 or idx_e == len(pending):
            append_checkpoint(ckpt_path, ckpt_buf)
            ckpt_buf.clear()
        if idx_e % 100 == 0 or idx_e == len(pending):
            print(f"  [SaProt] {idx_e}/{len(pending)} -> accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)")

    n_w = write_final_fasta(out_fasta, "Saprot", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) SaProt seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


# ---------------------------------------------------------------------------
# Backend 9: DPLM-2 650M Inverse Folding (Wave 4 parity: steps=300, fixed annealing@2.0:0.1, rec < 0.90)
# ---------------------------------------------------------------------------
def run_w7_dplm2_invfold(
    entries: List[Dict],
    out_fasta: Path,
    cell_tag: str,
    mem_filter: MemorizationFilter,
    pdb_root: Path,
    dplm_src: Path,
    dplm2_id: str,
    steps: int,
    sampling_strategy: str,
    temp: float,
    max_id: float,
    max_retries: int,
    seed: int,
) -> None:
    import torch

    t0 = time.time()
    ckpt_path = out_fasta.with_suffix(".ckpt.tsv")
    accepted, seen_seqs = load_checkpoint(ckpt_path)
    target_order = [e["aux_id"] for e in entries]
    pending = [e for e in entries if e["aux_id"] not in accepted]
    short_tag = dplm2_id.split("/")[-1]
    print(
        f"[W7-DPLM2-IF] ({dplm2_id}) Total={len(entries)}, resumed={len(accepted)}, "
        f"pending={len(pending)} (steps={steps}, sampling={sampling_strategy})"
    )
    if not pending:
        n_w = write_final_fasta(out_fasta, "DPLM2", target_order, accepted)
        print(f"[DONE] Wrote {n_w}/{len(entries)} DPLM-2 invfold sequences -> {out_fasta}")
        return

    sys.path.insert(0, str(dplm_src))
    openfold_path = dplm_src.parent / "vendor" / "openfold"
    if openfold_path.exists():
        sys.path.insert(0, str(openfold_path))
    if "imp" not in sys.modules:
        sys.modules["imp"] = types.ModuleType("imp")
    try:
        import attn_core_inplace_cuda  # noqa: F401
    except ImportError:
        _ac_mod = types.ModuleType("attn_core_inplace_cuda")
        _ac_mod.forward_ = lambda logits, _r, _c: logits.copy_(torch.softmax(logits.float(), dim=-1).to(logits.dtype))
        _ac_mod.backward_ = lambda *a, **kw: None
        sys.modules["attn_core_inplace_cuda"] = _ac_mod

    from byprot.models.dplm2.dplm2 import MultimodalDiffusionProteinLanguageModel as DPLM2
    from byprot.datamodules.pdb_dataset import utils as du
    from byprot.datamodules.pdb_dataset.pdb_datamodule import collate_fn
    from byprot.utils import recursive_to

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DPLM2.from_pretrained(dplm2_id).to(device="cuda", dtype=torch.bfloat16).eval()
    try:
        from peft.peft_model import PeftModel
        if isinstance(model.net, PeftModel):
            model.net = model.net.merge_and_unload()
    except Exception:
        pass

    tokenizer = model.tokenizer
    if not hasattr(tokenizer, "unk_token"):
        tokenizer.__dict__["unk_token"] = getattr(tokenizer, "aa_unk_token", None) or "<unk_aa>"
    struct_cls_tok = tokenizer.struct_cls_token or "<cls_struct>"
    struct_eos_tok = tokenizer.struct_eos_token or "<eos_struct>"
    aa_cls_tok = tokenizer.aa_cls_token or "<cls_aa>"
    aa_eos_tok = tokenizer.aa_eos_token or "<eos_aa>"
    aa_mask_tok = tokenizer.aa_mask_token or "<mask_aa>"
    struct_tok = model.struct_tokenizer
    device = model.device

    loaded: List[Tuple[Dict, str, str, int]] = []
    load_errors = 0
    for item in pending:
        pdb_p = pdb_root / item["pdb_relpath"]
        if not pdb_p.is_file():
            load_errors += 1
            continue
        try:
            raw_chain_feats, _ = du.process_pdb_file(str(pdb_p))
            feats = struct_tok.process_chain(raw_chain_feats)
            batch = recursive_to(collate_fn([feats]), device)
            with torch.no_grad():
                struct_ids = struct_tok.tokenize(
                    batch["all_atom_positions"], batch["res_mask"], batch["seq_length"]
                )
            struct_seq = struct_tok.struct_ids_to_seq(struct_ids.cpu().tolist()[0])
            struct_str = "".join(struct_seq.split(","))
            wt = du.aatype_to_seq(batch["aatype"].cpu().tolist()[0])
            if len(wt) == int(item["length"]) and wt == item["native_seq"] and struct_str:
                loaded.append((item, struct_str, wt, len(wt)))
            else:
                load_errors += 1
        except Exception as exc:
            load_errors += 1
            if load_errors <= 5:
                print(f"[W7-DPLM2-IF] WARN failed tokenizing {item['aux_id']} ({pdb_p}): {exc}", file=sys.stderr)
            continue
    print(f"[W7-DPLM2-IF] Tokenized {len(loaded)}/{len(pending)} structures (errors={load_errors}, {time.time() - t0:.1f}s)")
    if not loaded:
        raise RuntimeError("DPLM-2 invfold tokenized 0 valid structures")

    batch_size = 16
    rem_loaded = window_sort(loaded, key=lambda x: x[3], window_size=batch_size * 4, rng=rng)

    for pass_idx in range(max_retries + 1):
        if not rem_loaded:
            break
        next_rem: List[Tuple[Dict, str, str, int]] = []
        print(f"[W7-DPLM2-IF] Pass {pass_idx + 1}/{max_retries + 1}: {len(rem_loaded)} targets (steps={steps}, sampling={sampling_strategy})")
        for start in range(0, len(rem_loaded), batch_size):
            chunk = rem_loaded[start : start + batch_size]
            struct_strs = [struct_cls_tok + s_str + struct_eos_tok for _, s_str, _, _ in chunk]
            aa_strs = [aa_cls_tok + (aa_mask_tok * L_b) + aa_eos_tok for _, _, _, L_b in chunk]
            b_struct = tokenizer.batch_encode_plus(struct_strs, add_special_tokens=False, padding="longest", return_tensors="pt")
            b_aa = tokenizer.batch_encode_plus(aa_strs, add_special_tokens=False, padding="longest", return_tensors="pt")
            input_tokens = torch.concat([b_struct["input_ids"], b_aa["input_ids"]], dim=1).to(device)
            partial_mask = model.get_modality_type(input_tokens) == model.struct_type

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model.generate(
                    input_tokens=input_tokens,
                    max_iter=steps,
                    temperature=temp,
                    partial_masks=partial_mask,
                    unmasking_strategy="stochastic1.0",
                    sampling_strategy=sampling_strategy,
                )
            _, aatype_tokens = outputs["output_tokens"].chunk(2, dim=-1)
            decoded = tokenizer.batch_decode(aatype_tokens, skip_special_tokens=True)

            ckpt_rows: List[Tuple[str, str, str]] = []
            for d, (item, s_str, wt, L_b) in zip(decoded, chunk):
                aid = item["aux_id"]
                raw = "".join(d.split()).upper()
                if len(raw) != L_b or any(c not in CANONICAL_AA for c in raw):
                    next_rem.append((item, s_str, wt, L_b))
                    continue
                rec = sum(a == b for a, b in zip(raw, wt)) / L_b
                if rec >= max_id or not is_valid_synthetic_seq(raw, max_run=9, min_entropy=2.85) or raw in seen_seqs:
                    next_rem.append((item, s_str, wt, L_b))
                    continue
                if mem_filter.is_memorized(raw):
                    next_rem.append((item, s_str, wt, L_b))
                    continue
                seen_seqs.add(raw)
                span_tok = f" span={item['span']}" if item.get("span") else ""
                meta = (
                    f"model={short_tag} protocol=invfold pdb=AF-{item['acc']} aux_id={aid} "
                    f"stratum={item['stratum']}{span_tok} nat_sha256={item['nat_seq_sha256'][:16]} "
                    f"steps={steps} sampling={sampling_strategy} rec={rec:.2f} target_L={L_b} cell={cell_tag}"
                )
                accepted[aid] = (meta, raw)
                ckpt_rows.append((aid, meta, raw))
            append_checkpoint(ckpt_path, ckpt_rows)
            if ((start // batch_size) + 1) % 5 == 0 or start + batch_size >= len(rem_loaded):
                print(
                    f"  [DPLM2-IF p{pass_idx + 1}] {min(start + batch_size, len(rem_loaded))}/{len(rem_loaded)} -> "
                    f"accepted={len(accepted)}/{len(entries)} ({time.time() - t0:.1f}s)"
                )
        rem_loaded = next_rem

    n_w = write_final_fasta(out_fasta, "DPLM2", target_order, accepted)
    print(f"[DONE] Saved {n_w}/{len(entries)} ({100.0 * n_w / max(1, len(entries)):.1f}%) DPLM-2 invfold seqs -> {out_fasta} ({time.time() - t0:.1f}s)")


CANARY_STRATA_ORDER = (
    "DarkMatter_Metagenomic",
    "Post2021_Temporal",
    "Excised_Domains",
    "Pre2021_InDist",
)


def select_stratified_entries(entries: List[Dict], limit: int) -> List[Dict]:
    """Deterministically sample `limit` entries spanning all present strata, length quantiles, and sibling regimes."""
    if limit <= 0 or len(entries) <= limit:
        return list(entries)

    by_stratum: Dict[str, List[Dict]] = {}
    for e in entries:
        st = str(e.get("stratum") or "Unknown")
        by_stratum.setdefault(st, []).append(e)

    ordered_strata = [s for s in CANARY_STRATA_ORDER if s in by_stratum] + sorted(
        s for s in by_stratum if s not in CANARY_STRATA_ORDER
    )
    n_st = len(ordered_strata)
    quotas: Dict[str, int] = {}
    base_q, rem_q = divmod(limit, n_st)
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
            key=lambda x: (int(x.get("length") or len(x.get("nat_seq") or x.get("native_seq") or "")), str(x.get("aux_id") or "")),
        )
        k = quotas[st]
        if k <= 0:
            continue
        if k >= len(pool):
            selected.extend(pool)
            continue
        if k == 1:
            idxs = [len(pool) // 2]
        else:
            idxs = []
            used = set()
            for j in range(k):
                cand_idx = int(round(j * (len(pool) - 1) / (k - 1)))
                while cand_idx in used and cand_idx + 1 < len(pool):
                    cand_idx += 1
                while cand_idx in used and cand_idx - 1 >= 0:
                    cand_idx -= 1
                used.add(cand_idx)
                idxs.append(cand_idx)
            idxs.sort()

        picks = [pool[idx] for idx in idxs]
        # For homolog shards, ensure both 1-seq (target-only) and >=2-seq (multi-sibling) prompts are tested when available
        if k >= 2 and any("homologs" in x for x in pool):
            has_single = any(len(x.get("homologs") or []) <= 1 for x in picks)
            has_multi = any(len(x.get("homologs") or []) >= 2 for x in picks)
            picked_ids = {x.get("aux_id") for x in picks}
            if not has_multi:
                multi_cands = [x for x in pool if len(x.get("homologs") or []) >= 2 and x.get("aux_id") not in picked_ids]
                if multi_cands:
                    picks[-1] = multi_cands[len(multi_cands) // 2]
            elif not has_single:
                single_cands = [x for x in pool if len(x.get("homologs") or []) <= 1 and x.get("aux_id") not in picked_ids]
                if single_cands:
                    picks[0] = single_cands[len(single_cands) // 2]
        selected.extend(picks)
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave-7 1:1 Matched-Natural Conditional Sequence Generator (9 Waves 1-6 cells).")
    ap.add_argument(
        "--model",
        required=True,
        choices=(
            "proteinmpnn",
            "saprot",
            "esm_if1",
            "esm3",
            "dplm2_invfold",
            "poet2_struct",
            "protmamba",
            "dayhoff_homolog",
            "poet2_homolog",
        ),
    )
    ap.add_argument("--input-json", type=Path, required=True, help="Wave-7 shard JSON produced by build_wave7_matched_nat_inputs.py")
    ap.add_argument("--out-fasta", type=Path, required=True)
    ap.add_argument("--cell-tag", type=str, required=True, help="Canonical wave-7 cell tag (e.g. w7_poet2_homolog)")
    ap.add_argument("--manifest", type=Path, default=None, help="Optional manifest.json for ref_memorization_fasta resolution")
    ap.add_argument("--ref-mem-fasta", type=Path, default=None, help="Explicit Swiss-Prot memorization filter FASTA")
    ap.add_argument("--pdb-root", type=Path, default=None, help="Root directory containing `pdbs/<aux_id>.pdb`")
    ap.add_argument("--protmamba-weights", type=Path, default=ROUND2_DIR / "inputs_cache" / "protmamba_pytorch_model.bin")
    ap.add_argument(
        "--protmamba-max-new-tokens",
        type=int,
        default=520,
        help="Max generated tokens per ProtMamba trajectory (default 520 for Wave 7 parity; Wave 7.1 passes 600)",
    )
    ap.add_argument("--dayhoff-id", type=str, default="microsoft/Dayhoff-3b-GR-HM-c")
    ap.add_argument("--poet2-repo", type=Path, default=Path(os.path.expanduser("~/plm_gen/repos/PoET-2")))
    ap.add_argument("--poet2-ckpt", type=Path, default=Path(os.path.expanduser("~/plm_gen/inputs/poet2/poet-2.ckpt")))
    ap.add_argument("--mpnn-repo", type=Path, default=Path(os.path.expanduser("~/plm_gen/repos/ProteinMPNN")))
    ap.add_argument("--mpnn-variant", type=str, default="v_48_020")
    ap.add_argument("--mpnn-sampling-temp", nargs="+", default=["0.2", "0.3", "0.4"])
    ap.add_argument("--foldseek-bin", type=str, default="foldseek")
    ap.add_argument("--esm3-steps", type=int, default=0, help="0 -> min(L, 64) matching Round 2")
    ap.add_argument("--dplm-src", type=Path, default=Path(os.path.expanduser("~/plm_gen/repos/dplm/src")))
    ap.add_argument("--dplm2-id", type=str, default="airkingbd/dplm2_650m")
    ap.add_argument("--dplm2-steps", type=int, default=300)
    ap.add_argument("--dplm2-sampling-strategy", type=str, default="annealing@2.0:0.1")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--temps", nargs="+", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-id", type=float, default=None)
    ap.add_argument("--max-id", type=float, default=None)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026707)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of targets to process (smoke test)")
    ap.add_argument(
        "--stratified-limit",
        action="store_true",
        help="When --limit > 0, sample evenly across all 4 strata, length quantiles, and sibling regimes",
    )
    args = ap.parse_args()

    entries = json.loads(args.input_json.read_text(encoding="utf-8"))
    if args.limit > 0:
        entries = select_stratified_entries(entries, args.limit) if args.stratified_limit else entries[: args.limit]
    if not entries:
        args.out_fasta.parent.mkdir(parents=True, exist_ok=True)
        args.out_fasta.write_text("", encoding="utf-8")
        print(f"[W7] Empty input shard {args.input_json}; wrote empty FASTA -> {args.out_fasta}")
        return

    ref_mem = args.ref_mem_fasta
    if ref_mem is None and args.manifest is not None and args.manifest.is_file():
        m_data = json.loads(args.manifest.read_text(encoding="utf-8"))
        ref_mem = resolve_input_path(
            m_data.get("ref_memorization_fasta"),
            args.manifest,
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    if ref_mem is None:
        ref_mem = resolve_input_path(
            None,
            args.input_json.parent,
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    mem_filter = MemorizationFilter(ref_mem if (ref_mem is not None and Path(ref_mem).is_file()) else None)
    shard_seed = int(args.seed) + pilot_seed_offset(args.input_json.stem)
    pdb_root = args.pdb_root or args.input_json.parent

    if args.model == "proteinmpnn":
        run_w7_proteinmpnn(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            pdb_root=pdb_root,
            mpnn_repo=args.mpnn_repo,
            variant=args.mpnn_variant,
            sampling_temp=" ".join(str(x) for x in args.mpnn_sampling_temp),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "saprot":
        run_w7_saprot(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            pdb_root=pdb_root,
            foldseek_bin=args.foldseek_bin,
            temps=args.temps or [0.3, 0.5, 0.8],
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "esm_if1":
        run_w7_esm_if1(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            pdb_root=pdb_root,
            temps=args.temps or [0.3, 0.5, 0.7],
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "esm3":
        run_w7_esm3(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            pdb_root=pdb_root,
            temps=args.temps or [0.5, 0.7, 0.8],
            esm3_steps=int(args.esm3_steps),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "dplm2_invfold":
        run_w7_dplm2_invfold(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            pdb_root=pdb_root,
            dplm_src=args.dplm_src,
            dplm2_id=args.dplm2_id,
            steps=int(args.dplm2_steps),
            sampling_strategy=args.dplm2_sampling_strategy,
            temp=float(args.temp if args.temp is not None else 1.0),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "poet2_struct":
        run_w7_poet2(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            protocol="struct",
            mem_filter=mem_filter,
            poet2_repo=args.poet2_repo,
            poet2_ckpt=args.poet2_ckpt,
            pdb_root=pdb_root,
            temp=float(args.temp if args.temp is not None else 1.0),
            top_p=float(args.top_p),
            min_id=0.0,
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "protmamba":
        w_bin = resolve_input_path(args.protmamba_weights, args.manifest, ("protmamba_pytorch_model.bin",))
        if w_bin is None or not Path(w_bin).is_file():
            raise FileNotFoundError(f"ProtMamba weights not found: {args.protmamba_weights}")
        run_w7_protmamba(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            weights_bin=Path(w_bin),
            temp=float(args.temp if args.temp is not None else 0.92),
            top_p=float(args.top_p),
            min_id=float(args.min_id if args.min_id is not None else 0.25),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
            max_new_tokens=int(args.protmamba_max_new_tokens),
        )
    elif args.model == "dayhoff_homolog":
        run_w7_dayhoff_homolog(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            mem_filter=mem_filter,
            dayhoff_id=args.dayhoff_id,
            temp=float(args.temp if args.temp is not None else 1.0),
            top_p=float(args.top_p),
            min_id=float(args.min_id if args.min_id is not None else 0.25),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )
    elif args.model == "poet2_homolog":
        run_w7_poet2(
            entries=entries,
            out_fasta=args.out_fasta,
            cell_tag=args.cell_tag,
            protocol="homolog",
            mem_filter=mem_filter,
            poet2_repo=args.poet2_repo,
            poet2_ckpt=args.poet2_ckpt,
            pdb_root=None,
            temp=float(args.temp if args.temp is not None else 1.0),
            top_p=float(args.top_p),
            min_id=float(args.min_id if args.min_id is not None else 0.25),
            max_id=float(args.max_id if args.max_id is not None else 0.90),
            max_retries=int(args.max_retries),
            seed=shard_seed,
        )


if __name__ == "__main__":
    main()
