#!/usr/bin/env python3
"""GPU generator + post-generation MMseqs2 hygiene for ProteinLens v4.4 Option-3 Lockbox.

Generates 16 fresh held-out synthetic cells (strictly resumable per cell):
  Track 2 — Held-Out Decoding & Conditioning Regimes ([50..500] aa, target N=300/cell):
    1. progen3_762m_lowT       : ProGen3-762M uncond T=0.75, top_p=0.90
    2. progen3_762m_highT      : ProGen3-762M uncond T=1.15, top_p=0.98
    3. progen3_762m_prefix50   : ProGen3-762M 50% N-terminal CLM continuation on clean <25%-ID donors
    4. progen2_large_lowT      : ProGen2-large uncond T=0.75, top_p=0.90
    5. progen2_large_highT     : ProGen2-large uncond T=1.15, top_p=0.98
    6. rita_xl_lowT            : RITA-XL uncond T=0.75, top_p=0.90
    7. dplm_650m_fewsteps      : DPLM-650M uncond steps=25 (coarse/fast discrete diffusion)
    8. mpnn_fresh_t01          : ProteinMPNN v_48_020 T=0.1 on fresh <25%-ID AFDB monomers (rec<0.90)
    9. mpnn_fresh_partial50    : ProteinMPNN v_48_020 T=0.2, 50% native positions fixed (fresh AFDB)
   10. esm_if1_fresh_t02       : ESM-IF1 142M T=0.2 on fresh <25%-ID AFDB monomers (rec<0.90)

  Track 3 — >500 aa Length Extrapolation ([501..950] aa, target N=300/cell):
   11. long_progen3_762m       : ProGen3-762M uncond T=1.0, top_p=0.95, natural EOS in [501..950]
   12. long_progen2_large      : ProGen2-large uncond T=1.0, top_p=0.95, natural EOS in [501..950]
   13. long_protgpt2           : ProtGPT2 uncond T=1.0, top_k=950, rep_pen=1.2, natural EOS in [501..950]
   14. long_dplm_650m          : DPLM-650M uncond steps=150 on Q(L) in [501..950]
   15. long_mpnn_struct        : ProteinMPNN v_48_020 T in {0.2, 0.3} on fresh [501..950] AFDB (rec<0.90)
   16. long_esm_if1_struct     : ESM-IF1 142M T in {0.3, 0.5} on fresh [501..950] AFDB (rec<0.90)

Post-generation hygiene:
  Filters all 16 cells via MMseqs2 (--alignment-mode 3, fid>=0.25, max(qcov,tcov)>=0.30, e<=5e-2)
  against ALL 107,331 v4.4 sequences + viral_ref_sprot_clean + viral_ref_large_nr90, writing clean
  FASTAs to `<out_dir>/generated_clean/<cell>.fasta` and `gen_hygiene_summary.json`.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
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
    window_sort,
)
from construct_normalizer import normalize_construct_seq  # noqa: E402

ALL_CELLS = [
    # Track 2: Held-Out Regimes [50..500]
    "progen3_762m_lowT",
    "progen3_762m_highT",
    "progen3_762m_prefix50",
    "progen2_large_lowT",
    "progen2_large_highT",
    "rita_xl_lowT",
    "dplm_650m_fewsteps",
    "mpnn_fresh_t01",
    "mpnn_fresh_partial50",
    "esm_if1_fresh_t02",
    # Track 3: >500 aa Length Extrapolation [501..950]
    "long_progen3_762m",
    "long_progen2_large",
    "long_protgpt2",
    "long_dplm_650m",
    "long_mpnn_struct",
    "long_esm_if1_struct",
]


def count_fasta(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for l in open(path, encoding="utf-8") if l.startswith(">"))


def cell_seed(cell: str, base: int = 447000) -> int:
    return base + int(hashlib.sha256(cell.encode("utf-8")).hexdigest()[:6], 16) % 100000


def _sample_top_p(logits, top_p: float):
    import torch

    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove = cum > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    p = torch.softmax(sorted_logits, dim=-1)
    sampled_rel = torch.multinomial(p, 1)
    return sorted_idx.gather(-1, sampled_rel).squeeze(-1)


def _apply_window_rep_penalty(logits, history, penalty: float = 1.15, window: int = 35):
    import torch

    if penalty <= 1.0 or history.shape[1] == 0:
        return
    recent = history[:, -window:]
    B = logits.shape[0]
    for b in range(B):
        u = torch.unique(recent[b])
        scores = logits[b, u]
        logits[b, u] = torch.where(scores > 0, scores / penalty, scores * penalty)


# =============================================================================
# 1. ProGen3-762M (lowT, highT, prefix50, long)
# =============================================================================

def run_progen3_cells(
    cells: Sequence[str],
    lockbox_dir: Path,
    raw_dir: Path,
    ql_inrange: Dict[int, float],
    ql_long: Dict[int, float],
    target_n: int,
) -> None:
    import torch
    from progen3.generator import ProGen3Generator
    from progen3.modeling import ProGen3ForCausalLM

    todo = [c for c in cells if count_fasta(raw_dir / f"{c}.fasta") < target_n]
    if not todo:
        print("[ProGen3] All requested cells already complete.", flush=True)
        return

    model_id = "Profluent-Bio/progen3-762m"
    print(f"[ProGen3] Loading {model_id} for {todo}...", flush=True)
    model = ProGen3ForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    generator = ProGen3Generator(model=model, max_batch_tokens=65536, temperature=1.0, top_p=0.95)

    for cell in todo:
        t0 = time.time()
        seed = cell_seed(cell)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        out_fa = raw_dir / f"{cell}.fasta"

        if cell == "progen3_762m_prefix50":
            donors = list(parse_fasta(lockbox_dir / "infill_donors_inrange.fasta"))
            rng.shuffle(donors)
            candidates: List[Tuple[str, str]] = []
            seen: Set[str] = set()
            for pass_idx in (1, 2):
                if len(candidates) >= target_n:
                    break
                for idx_d, (hdr, seq) in enumerate(donors):
                    acc = hdr.split()[0]
                    L = len(seq)
                    prefix_len = L // 2
                    rem_len = L - prefix_len
                    prefix = seq[:prefix_len]
                    prompt = f"1{prefix}"
                    gc = deepcopy(generator.default_gen_config)
                    gc.temperature = 1.0
                    gc.top_p = 0.95
                    min_new = max(20, int(round(0.50 * rem_len)))
                    max_new = min(500 - prefix_len + 15, int(round(1.60 * rem_len)) + 30)
                    if max_new < min_new:
                        max_new = min_new + 10
                    for res in generator.generate(
                        prompt=prompt,
                        num_sequences=8,
                        min_new_tokens=min_new,
                        max_new_tokens=max_new,
                        gen_config=gc,
                    ):
                        out = res.sequence
                        if not out or not out.startswith(prefix) or out == seq:
                            continue
                        if not (50 <= len(out) <= 500):
                            continue
                        cont_frac = (len(out) - prefix_len) / len(out)
                        if not (0.30 <= cont_frac <= 0.70):
                            continue
                        if not is_valid_synthetic_seq(out, min_len=50, max_len=500) or out in seen:
                            continue
                        seen.add(out)
                        meta = (
                            f"cell={cell} model=progen3-762m protocol=prefix50 src={acc} "
                            f"prefix_len={prefix_len} cont_frac={cont_frac:.2f} T=1.0 topp=0.95"
                        )
                        candidates.append((meta, out))
                        break
                    if pass_idx == 1 and (idx_d + 1) == 40 and len(candidates) == 0:
                        raise RuntimeError(f"[{cell}] ZERO valid candidates after 40 donors — aborting.")
                    if (idx_d + 1) % 40 == 0 or len(candidates) >= target_n:
                        print(f"  [{cell}] pass={pass_idx} donors={idx_d+1}/{len(donors)} valid={len(candidates)} ({time.time()-t0:.1f}s)", flush=True)
                    if len(candidates) >= target_n:
                        break
            if not candidates:
                raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
            selected = candidates[:target_n]
            save_fasta(out_fa, cell, selected)
            print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)
            continue

        # Unconditional cells: lowT, highT, or long
        is_long = cell == "long_progen3_762m"
        min_l, max_l = (501, 950) if is_long else (50, 500)
        temp = 0.75 if cell == "progen3_762m_lowT" else (1.15 if cell == "progen3_762m_highT" else 1.0)
        top_p = 0.90 if cell == "progen3_762m_lowT" else (0.98 if cell == "progen3_762m_highT" else 0.95)
        pmf = ql_long if is_long else ql_inrange
        target_lengths = sample_target_lengths(pmf, target_n, seed=seed + 17)
        goal = int(target_n * 1.40) if is_long else int(target_n * 2.0)
        per_call = 64
        max_calls = 120 if is_long else 80

        candidates = []
        seen = set()
        n_compiled = 0
        n_inrange = 0
        for call in range(1, max_calls + 1):
            gc = deepcopy(generator.default_gen_config)
            gc.temperature = temp
            gc.top_p = top_p
            # Natural EOS sampling: min_new_tokens=50 (no artificial EOS suppression!), max_new_tokens=max_l+15
            for res in generator.generate(
                prompt="1",
                num_sequences=per_call,
                min_new_tokens=50,
                max_new_tokens=max_l + 15,
                gen_config=gc,
            ):
                s = res.sequence
                if not s:
                    continue
                n_compiled += 1
                if not (min_l <= len(s) <= max_l):
                    continue
                n_inrange += 1
                if not is_valid_synthetic_seq(s, min_len=min_l, max_len=max_l) or s in seen:
                    continue
                seen.add(s)
                meta = f"cell={cell} model=progen3-762m protocol=uncond T={temp} topp={top_p}"
                candidates.append((meta, s))
            if call == 10 and len(candidates) == 0:
                raise RuntimeError(f"[{cell}] ZERO valid candidates after 10 calls (compiled={n_compiled}, inrange={n_inrange}) — aborting.")
            if call % 5 == 0 or len(candidates) >= goal:
                print(f"  [{cell}] call={call}/{max_calls} cands={len(candidates)}/{goal} (compiled={n_compiled}, inrange={n_inrange}, {time.time()-t0:.1f}s)", flush=True)
            if len(candidates) >= goal:
                break

        if not candidates:
            raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
        save_fasta(out_fa, cell, selected)
        print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)

    del generator, model
    torch.cuda.empty_cache()


# =============================================================================
# 2. ProGen2-large (lowT, highT, long)
# =============================================================================

def run_progen2_cells(
    cells: Sequence[str],
    raw_dir: Path,
    ql_inrange: Dict[int, float],
    ql_long: Dict[int, float],
    target_n: int,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    todo = [c for c in cells if count_fasta(raw_dir / f"{c}.fasta") < target_n]
    if not todo:
        print("[ProGen2] All requested cells already complete.", flush=True)
        return

    model_id = "hugohrban/progen2-large"
    print(f"[ProGen2] Loading {model_id} for {todo}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

    def tok_id(ch: str) -> int:
        enc = tok.encode(ch)
        return enc.ids[0] if hasattr(enc, "ids") else enc[0]

    bos_id = tok_id("1")
    eos_id = tok_id("2")
    stop_ids = [eos_id, bos_id]
    canonical_ids = sorted([tok_id(c) for c in CANONICAL_AA])
    id_to_aa = {tok_id(c): c for c in CANONICAL_AA}

    num_heads = model.config.n_head
    head_dim = model.config.embed_dim // num_heads
    rot_dim = model.config.rotary_dim or head_dim
    num_layers = len(model.transformer.h)

    def rotate_every_two(x):
        return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    for cell in todo:
        t0 = time.time()
        seed = cell_seed(cell)
        torch.manual_seed(seed)
        out_fa = raw_dir / f"{cell}.fasta"

        is_long = cell == "long_progen2_large"
        min_l, max_l = (501, 950) if is_long else (50, 500)
        max_steps = 970 if is_long else 520
        temp = 0.75 if cell == "progen2_large_lowT" else (1.15 if cell == "progen2_large_highT" else 1.0)
        top_p = 0.90 if cell == "progen2_large_lowT" else (0.98 if cell == "progen2_large_highT" else 0.95)
        rep_pen = 1.0 if is_long else 1.15
        log_rep = math.log(max(1.0, rep_pen)) * 2.5

        pmf = ql_long if is_long else ql_inrange
        target_lengths = sample_target_lengths(pmf, target_n, seed=seed + 17)
        batch_size = 64 if is_long else 96
        goal = int(target_n * 1.40) if is_long else int(target_n * 1.45)
        max_batches = 180 if is_long else 240

        inv_freq = 1.0 / (10000 ** (torch.arange(0, rot_dim, 2, device="cuda", dtype=torch.float32) / rot_dim))
        t_pos = torch.arange(max_steps + 16, device="cuda", dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
        sin_all = freqs.sin().repeat_interleave(2, dim=-1).to(torch.bfloat16)[None, None, :, :]
        cos_all = freqs.cos().repeat_interleave(2, dim=-1).to(torch.bfloat16)[None, None, :, :]

        k_caches = torch.empty((num_layers, batch_size, num_heads, max_steps, head_dim), device="cuda", dtype=torch.bfloat16)
        v_caches = torch.empty((num_layers, batch_size, num_heads, max_steps, head_dim), device="cuda", dtype=torch.bfloat16)

        candidates: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        n_eos = 0
        n_inrange = 0
        for b_idx in range(1, max_batches + 1):
            curr = torch.full((batch_size, 1), bos_id, dtype=torch.long, device="cuda")
            finished = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
            with torch.no_grad():
                for step in range(max_steps):
                    inp = curr[:, -1:]
                    cos = cos_all[:, :, step : step + 1, :]
                    sin = sin_all[:, :, step : step + 1, :]
                    x = model.transformer.wte(inp)
                    N, L_step, E = x.shape
                    for l_idx, block in enumerate(model.transformer.h):
                        r = x
                        h = block.ln_1(x)
                        qkv = block.attn.qkv_proj(h).reshape(N, L_step, 8, 3 * E // 8)
                        q_new, v_new, k_new = torch.split(qkv, E // 8, dim=-1)
                        q_new = q_new.reshape(N, L_step, num_heads, head_dim).permute(0, 2, 1, 3)
                        k_new = k_new.reshape(N, L_step, num_heads, head_dim).permute(0, 2, 1, 3)
                        v_new = v_new.reshape(N, L_step, num_heads, head_dim).permute(0, 2, 1, 3)

                        q_rot, q_pass = q_new[..., :rot_dim], q_new[..., rot_dim:]
                        k_rot, k_pass = k_new[..., :rot_dim], k_new[..., rot_dim:]
                        q_rot = (q_rot * cos) + (rotate_every_two(q_rot) * sin)
                        k_rot = (k_rot * cos) + (rotate_every_two(k_rot) * sin)
                        q_new = torch.cat([q_rot, q_pass], dim=-1)
                        k_new = torch.cat([k_rot, k_pass], dim=-1)

                        k_caches[l_idx, :, :, step : step + 1, :] = k_new
                        v_caches[l_idx, :, :, step : step + 1, :] = v_new
                        att_out = torch.nn.functional.scaled_dot_product_attention(
                            q_new,
                            k_caches[l_idx, :, :, : step + 1, :],
                            v_caches[l_idx, :, :, : step + 1, :],
                            is_causal=False,
                        )
                        att_out = att_out.permute(0, 2, 1, 3).contiguous().view(N, L_step, E)
                        x = block.attn.out_proj(att_out) + block.mlp(h) + r

                    x = model.transformer.ln_f(x)
                    logits = model.lm_head(x[:, -1, :]).float()
                    if log_rep > 0.0 and curr.shape[1] > 1:
                        recent = curr[:, 1:][:, -40:]
                        seen_mask = torch.zeros_like(logits, dtype=torch.bool)
                        seen_mask.scatter_(1, recent, True)
                        logits.sub_(seen_mask.to(logits.dtype) * log_rep)
                    logits = logits / temp
                    mask = torch.full_like(logits, float("-inf"))
                    mask[:, canonical_ids] = logits[:, canonical_ids]
                    if step >= 50:
                        mask[:, stop_ids] = logits[:, stop_ids]
                    nxt = _sample_top_p(mask, top_p)
                    nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                    finished = finished | (nxt == eos_id) | (nxt == bos_id)
                    curr = torch.cat([curr, nxt.unsqueeze(-1)], dim=1)
                    if finished.all():
                        break

            for row in curr[:, 1:].tolist():
                stop_pos = next((i for i, t in enumerate(row) if t in (eos_id, bos_id)), None)
                if stop_pos is None:
                    continue
                n_eos += 1
                raw = "".join(id_to_aa[t] for t in row[:stop_pos] if t in id_to_aa)
                if not (min_l <= len(raw) <= max_l):
                    continue
                n_inrange += 1
                if not is_valid_synthetic_seq(raw, min_len=min_l, max_len=max_l) or raw in seen:
                    continue
                seen.add(raw)
                meta = f"cell={cell} model=progen2-large protocol=uncond T={temp} topp={top_p} rep={rep_pen}"
                candidates.append((meta, raw))

            if b_idx == 10 and len(candidates) == 0:
                raise RuntimeError(f"[{cell}] ZERO valid candidates after 10 batches (eos={n_eos}, inrange={n_inrange}) — aborting.")
            if b_idx % 5 == 0 or len(candidates) >= goal:
                print(f"  [{cell}] batch={b_idx}/{max_batches} cands={len(candidates)}/{goal} (eos={n_eos}, inrange={n_inrange}, {time.time()-t0:.1f}s)", flush=True)
            if len(candidates) >= goal:
                break

        del k_caches, v_caches
        if not candidates:
            raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
        selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
        save_fasta(out_fa, cell, selected)
        print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)

    del model, tok
    torch.cuda.empty_cache()


# =============================================================================
# 3. RITA-XL (lowT)
# =============================================================================

def run_rita_cell(raw_dir: Path, ql_inrange: Dict[int, float], target_n: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cell = "rita_xl_lowT"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete.", flush=True)
        return

    t0 = time.time()
    seed = cell_seed(cell)
    torch.manual_seed(seed)
    model_id = "lightonai/RITA_xl"
    print(f"[{cell}] Loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()

    vocab = tok.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    canonical_ids = sorted([vocab[c] for c in CANONICAL_AA if c in vocab])
    eos_id = vocab["<EOS>"]

    max_steps = 520
    num_heads = model.config.num_heads
    head_dim = model.config.d_model // num_heads
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    t_pos = torch.arange(max_steps + 16, device="cuda", dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1).to(torch.bfloat16)
    cos_all = emb.cos()[None, None, :, :]
    sin_all = emb.sin()[None, None, :, :]

    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    temp, top_p, rep_pen = 0.75, 0.90, 1.15
    target_lengths = sample_target_lengths(ql_inrange, target_n, seed=seed + 17)
    batch_size = 64
    goal = int(target_n * 1.8)
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()

    for b_idx in range(1, 50):
        curr = torch.full((batch_size, 1), eos_id, dtype=torch.long, device="cuda")
        k_caches = [None] * len(model.transformer.layers)
        v_caches = [None] * len(model.transformer.layers)
        finished = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
        with torch.no_grad():
            for step in range(max_steps):
                inp = curr[:, -1:]
                pos_idx = curr.shape[1] - 1
                cos = cos_all[:, :, pos_idx : pos_idx + 1, :]
                sin = sin_all[:, :, pos_idx : pos_idx + 1, :]
                x = model.transformer.embedding(inp)
                N, L_step, D = x.shape
                for l_idx, layer in enumerate(model.transformer.layers):
                    y = layer.attn_norm(x)
                    sa = layer.self_attention
                    k_new = sa.key(y).view(N, L_step, num_heads, head_dim).transpose(1, 2)
                    q_new = sa.query(y).view(N, L_step, num_heads, head_dim).transpose(1, 2)
                    v_new = sa.value(y).view(N, L_step, num_heads, head_dim).transpose(1, 2)
                    q_new = (q_new * cos) + (rotate_half(q_new) * sin)
                    k_new = (k_new * cos) + (rotate_half(k_new) * sin)
                    if k_caches[l_idx] is None:
                        k_full, v_full = k_new, v_new
                    else:
                        k_full = torch.cat([k_caches[l_idx], k_new], dim=2)
                        v_full = torch.cat([v_caches[l_idx], v_new], dim=2)
                    k_caches[l_idx], v_caches[l_idx] = k_full, v_full
                    att_out = torch.nn.functional.scaled_dot_product_attention(q_new, k_full, v_full, is_causal=False)
                    x = x + sa.proj(att_out.transpose(1, 2).contiguous().view(N, L_step, D))
                    x = x + layer.mlp(layer.mlp_norm(x))

                x = model.transformer.final_norm(x)
                logits = model.lm_head(x[:, -1, :]).float()
                _apply_window_rep_penalty(logits, curr[:, 1:], penalty=rep_pen, window=35)
                logits = logits / temp
                mask = torch.full_like(logits, float("-inf"))
                mask[:, canonical_ids] = logits[:, canonical_ids]
                if step >= 50:
                    mask[:, eos_id] = logits[:, eos_id]
                nxt = _sample_top_p(mask, top_p)
                nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                finished = finished | (nxt == eos_id)
                curr = torch.cat([curr, nxt.unsqueeze(-1)], dim=1)
                if finished.all():
                    break

        for row in curr[:, 1:].tolist():
            if eos_id not in row:
                continue
            stop_pos = row.index(eos_id)
            raw = "".join(id_to_tok.get(t, "") for t in row[:stop_pos])
            if not (50 <= len(raw) <= 500) or any(c not in CANONICAL_AA for c in raw):
                continue
            if not is_valid_synthetic_seq(raw, min_len=50, max_len=500) or raw in seen:
                continue
            seen.add(raw)
            meta = f"cell={cell} model=RITA_xl protocol=uncond T={temp} topp={top_p} rep={rep_pen}"
            candidates.append((meta, raw))

        if b_idx % 4 == 0 or len(candidates) >= goal:
            print(f"  [{cell}] batch={b_idx} cands={len(candidates)}/{goal} ({time.time()-t0:.1f}s)", flush=True)
        if len(candidates) >= goal:
            break

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)
    del model, tok
    torch.cuda.empty_cache()


# =============================================================================
# 4. ProtGPT2 (long_protgpt2)
# =============================================================================

def run_protgpt2_long(raw_dir: Path, ql_long: Dict[int, float], target_n: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cell = "long_protgpt2"
    out_fa = raw_dir / f"{cell}.fasta"
    if count_fasta(out_fa) >= target_n:
        print(f"[{cell}] Already complete.", flush=True)
        return

    t0 = time.time()
    seed = cell_seed(cell)
    torch.manual_seed(seed)
    print(f"[{cell}] Loading nferruz/ProtGPT2...", flush=True)
    tok = AutoTokenizer.from_pretrained("nferruz/ProtGPT2")
    model = AutoModelForCausalLM.from_pretrained("nferruz/ProtGPT2", torch_dtype=torch.bfloat16).cuda().eval()

    eos_id = tok.eos_token_id
    batch_size = 64
    prompt_ids = tok.encode("<|endoftext|>\n", return_tensors="pt").cuda().repeat(batch_size, 1)
    prompt_len = prompt_ids.shape[1]
    attn_mask = torch.ones_like(prompt_ids)

    target_lengths = sample_target_lengths(ql_long, target_n, seed=seed + 17)
    goal = int(target_n * 1.40)
    candidates: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    n_eos = 0
    n_inrange = 0
    max_batches = 180

    for b_idx in range(1, max_batches + 1):
        with torch.no_grad():
            outputs = model.generate(
                prompt_ids,
                attention_mask=attn_mask,
                min_new_tokens=15,
                max_new_tokens=360,  # ~360 BPE tokens covers up to ~1250 aa with natural EOS
                do_sample=True,
                top_k=950,
                temperature=1.0,
                repetition_penalty=1.2,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
            )
        for row_t in outputs:
            gen_ids = row_t[prompt_len:].tolist()
            if eos_id not in gen_ids:
                continue
            n_eos += 1
            stop_pos = gen_ids.index(eos_id)
            raw = tok.decode(gen_ids[:stop_pos], skip_special_tokens=True).replace("\n", "").replace(" ", "").replace("\r", "").upper()
            if not (501 <= len(raw) <= 950) or any(c not in CANONICAL_AA for c in raw):
                continue
            n_inrange += 1
            if not is_valid_synthetic_seq(raw, min_len=501, max_len=950, max_run=9) or raw in seen:
                continue
            seen.add(raw)
            meta = f"cell={cell} model=ProtGPT2_738M protocol=uncond_long T=1.0 topk=950 rep=1.2"
            candidates.append((meta, raw))
        if b_idx == 10 and len(candidates) == 0:
            raise RuntimeError(f"[{cell}] ZERO valid candidates after 10 batches (eos={n_eos}, inrange={n_inrange}) — aborting.")
        if b_idx % 5 == 0 or len(candidates) >= goal:
            print(f"  [{cell}] batch={b_idx}/{max_batches} cands={len(candidates)}/{goal} (eos={n_eos}, inrange={n_inrange}, {time.time()-t0:.1f}s)", flush=True)
        if len(candidates) >= goal:
            break

    if not candidates:
        raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_fa, cell, selected)
    print(f"[DONE] {cell}: {len(selected)} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)
    del model, tok
    torch.cuda.empty_cache()


# =============================================================================
# 5. DPLM-650M (fewsteps=25 + long_dplm_650m)
# =============================================================================

def run_dplm_cells(
    cells: Sequence[str],
    raw_dir: Path,
    dplm_src: str,
    ql_inrange: Dict[int, float],
    ql_long: Dict[int, float],
    target_n: int,
) -> None:
    import torch

    todo = [c for c in cells if count_fasta(raw_dir / f"{c}.fasta") < target_n]
    if not todo:
        print("[DPLM] All requested cells already complete.", flush=True)
        return

    sys.path.insert(0, dplm_src)
    import transformers.models.esm.modeling_esm as esm_mod
    import byprot.models.dplm.modules.dplm_modeling_esm as dplm_esm

    for k in dir(esm_mod):
        if not k.startswith("_"):
            setattr(dplm_esm, k, getattr(esm_mod, k))
    from byprot.models.dplm.dplm import (
        DiffusionProteinLanguageModel,
        stochastic_sample_from_categorical,
        top_k_top_p_filtering,
    )

    print(f"[DPLM] Loading airkingbd/dplm_650m for {todo}...", flush=True)
    model = DiffusionProteinLanguageModel.from_pretrained("airkingbd/dplm_650m").to(device="cuda", dtype=torch.bfloat16).eval()
    tokenizer = model.tokenizer
    orig_net_forward = model.net.forward

    def masked_net_forward(input_ids, **kwargs):
        if "attention_mask" not in kwargs or kwargs["attention_mask"] is None:
            kwargs["attention_mask"] = input_ids.ne(model.pad_id)
        return orig_net_forward(input_ids=input_ids, **kwargs)

    model.net.forward = masked_net_forward
    canonical_tok_ids = {tokenizer.convert_tokens_to_ids(c) for c in CANONICAL_AA}

    def custom_resample(_tokens, _scores, ratio=0.25, scale=1.0):
        to_be_resample_idx, resample_input, resample_input_mask, resample_input_scores = [], [], [], []
        special_ids = {model.pad_id, model.bos_id, model.eos_id, model.mask_id}
        for i, seq in enumerate(_tokens):
            seq_list = seq.tolist()
            valid_pos = [j for j, t in enumerate(seq_list) if t not in special_ids]
            vlen = max(1, len(valid_pos))
            counts: Dict[int, List[int]] = {}
            for j in valid_pos:
                counts.setdefault(seq_list[j], []).append(j)
            mask = torch.zeros_like(seq).bool()
            needs = False
            for t, pos_list in counts.items():
                if len(pos_list) > vlen * ratio:
                    mask |= seq.eq(t)
                    needs = True
            rs = 0
            while rs < len(valid_pos):
                re_i = rs + 1
                t0_id = seq_list[valid_pos[rs]]
                while re_i < len(valid_pos) and seq_list[valid_pos[re_i]] == t0_id:
                    re_i += 1
                if re_i - rs >= 7:
                    needs = True
                    for r_pos in valid_pos[rs + 2 : re_i]:
                        mask[r_pos] = True
                rs = re_i
            if needs:
                to_be_resample_idx.append(i)
                resample_input_scores.append(_scores[i])
                resample_input_mask.append(mask)
                resample_input.append(seq.masked_fill(mask, model.mask_id))
        if to_be_resample_idx:
            rin = torch.stack(resample_input, dim=0).type_as(_tokens)
            rsc = torch.stack(resample_input_scores, dim=0).type_as(_scores)
            rms = torch.stack(resample_input_mask, dim=0).type_as(_tokens).bool()
            rl = model.net(input_ids=rin)["logits"].type_as(_scores)
            for tid in range(rl.size(-1)):
                if tid not in canonical_tok_ids:
                    rl[..., tid] = -float("inf")
            rl = top_k_top_p_filtering(rl, top_p=0.95)
            rt, rs_out = stochastic_sample_from_categorical(rl, temperature=0.0, noise_scale=scale)
            rin.masked_scatter_(rms, rt[rms])
            rsc.masked_scatter_(rms, rs_out[rms])
            _tokens[to_be_resample_idx] = rin
            _scores[to_be_resample_idx] = rsc

    model.resample = custom_resample
    orig_fd = model.forward_decoder

    def fast_fd(prev_decoder_out, **kwargs):
        if prev_decoder_out.get("step", 0) < prev_decoder_out.get("max_step", 100) - 6:
            kwargs["disable_resample"] = True
        return orig_fd(prev_decoder_out, **kwargs)

    model.forward_decoder = fast_fd

    for cell in todo:
        t0 = time.time()
        seed = cell_seed(cell)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        out_fa = raw_dir / f"{cell}.fasta"

        is_long = cell == "long_dplm_650m"
        min_l, max_l = (501, 950) if is_long else (50, 500)
        steps = 150 if is_long else 25
        pmf = ql_long if is_long else ql_inrange
        pending = sorted(sample_target_lengths(pmf, target_n, seed=seed + 17))
        batch_size = 12 if is_long else 32
        accepted: List[Tuple[str, str]] = []
        seen: Set[str] = set()

        for wave in range(1, 7):
            if not pending:
                break
            pending.sort()
            still_needed: List[int] = []
            for start in range(0, len(pending), batch_size):
                chunk_lens = pending[start : start + batch_size]
                reps = max(1, min(3, batch_size // len(chunk_lens))) if wave >= 2 else 1
                exp_lens = [L for L in chunk_lens for _ in range(reps)]
                batch = tokenizer.batch_encode_plus(
                    ["<mask>" * L for L in exp_lens],
                    add_special_tokens=True,
                    padding="longest",
                    return_tensors="pt",
                )
                inp = batch["input_ids"].cuda()
                pmask = inp.ne(model.mask_id)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_toks = model.generate(
                        input_tokens=inp,
                        tokenizer=tokenizer,
                        max_iter=steps,
                        temperature=1.0,
                        sampling_strategy="gumbel_argmax",
                        partial_masks=pmask,
                        disable_resample=False,
                        resample_ratio=0.25,
                    )
                    dummy = torch.zeros_like(out_toks, dtype=torch.float32)
                    for _ in range(3):
                        custom_resample(out_toks, dummy, ratio=0.25, scale=1.0)
                decoded = tokenizer.batch_decode(out_toks, skip_special_tokens=True)
                for idx_c, req_L in enumerate(chunk_lens):
                    matched = False
                    for d in decoded[idx_c * reps : (idx_c + 1) * reps]:
                        raw = "".join(d.split())
                        if len(raw) != req_L or any(c not in CANONICAL_AA for c in raw):
                            continue
                        if not is_valid_synthetic_seq(raw, min_len=min_l, max_len=max_l, max_run=9, min_entropy=2.85) or raw in seen:
                            continue
                        seen.add(raw)
                        meta = f"cell={cell} model=dplm_650m steps={steps} T=1.0 target_L={req_L}"
                        accepted.append((meta, raw))
                        matched = True
                        break
                    if not matched:
                        still_needed.append(req_L)
                print(f"  [{cell}] wave={wave} accepted={len(accepted)}/{target_n} ({time.time()-t0:.1f}s)", flush=True)
            pending = still_needed
            if wave == 1 and len(accepted) == 0:
                raise RuntimeError(f"[{cell}] ZERO accepted sequences after wave 1 — aborting.")

        if not accepted:
            raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
        rng.shuffle(accepted)
        save_fasta(out_fa, cell, accepted[:target_n])
        print(f"[DONE] {cell}: {len(accepted[:target_n])} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()


# =============================================================================
# 6. ProteinMPNN (fresh_t01, fresh_partial50, long_mpnn_struct)
# =============================================================================

def run_mpnn_cells(
    cells: Sequence[str],
    lockbox_dir: Path,
    raw_dir: Path,
    mpnn_repo: str,
    target_n: int,
) -> None:
    todo = [c for c in cells if count_fasta(raw_dir / f"{c}.fasta") < target_n]
    if not todo:
        print("[ProteinMPNN] All requested cells already complete.", flush=True)
        return

    for cell in todo:
        t0 = time.time()
        seed = cell_seed(cell)
        rng = random.Random(seed)
        out_fa = raw_dir / f"{cell}.fasta"

        is_long = cell == "long_mpnn_struct"
        min_l, max_l = (501, 950) if is_long else (50, 500)
        is_partial = cell == "mpnn_fresh_partial50"
        sampling_temp = "0.2 0.3" if is_long else ("0.2" if is_partial else "0.1")
        rec_ceiling = 0.999 if is_partial else 0.90

        meta_json = lockbox_dir / ("afdb_templates_long.json" if is_long else "afdb_templates_inrange.json")
        pool = json.loads(meta_json.read_text())
        expected_len = {e["acc"]: int(e["len"]) for e in pool}

        with tempfile.TemporaryDirectory(prefix=f"mpnn_{cell}_") as td:
            work_dir = Path(td)
            pdb_dir = work_dir / "pdbs"
            pdb_dir.mkdir()
            for e in pool:
                src = lockbox_dir / e["pdb_rel"]
                if src.is_file():
                    shutil.copy(src, pdb_dir / f"{e['acc']}.pdb")

            jsonl_path = work_dir / "parsed_pdbs.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(mpnn_repo, "helper_scripts/parse_multiple_chains.py"),
                    f"--input_path={pdb_dir}",
                    f"--output_path={jsonl_path}",
                ],
                check=True,
            )

            cmd = [
                sys.executable,
                os.path.join(mpnn_repo, "protein_mpnn_run.py"),
                "--jsonl_path", str(jsonl_path),
                "--out_folder", str(work_dir),
                "--model_name", "v_48_020",
                "--num_seq_per_target", "4",
                "--sampling_temp", sampling_temp,
                "--backbone_noise", "0.0",
                "--seed", str(seed),
                "--batch_size", "2",
            ]
            if is_partial:
                fixed_dict: Dict[str, Dict[str, List[int]]] = {}
                with open(jsonl_path, encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        e = json.loads(line)
                        name = e["name"]
                        sk = next((k for k in e if k.startswith("seq_chain_")), None)
                        if sk is None:
                            continue
                        chain = sk.replace("seq_chain_", "")
                        L = len(e[sk])
                        k = max(1, int(round(0.50 * L)))
                        fixed_dict[name] = {chain: sorted(rng.sample(range(1, L + 1), k))}
                fp = work_dir / "fixed_positions.jsonl"
                fp.write_text(json.dumps(fixed_dict))
                cmd += ["--fixed_positions_jsonl", str(fp)]

            print(f"[{cell}] Running ProteinMPNN ({sampling_temp}, partial={is_partial}) on {len(pool)} PDBs...", flush=True)
            subprocess.run(cmd, check=True)

            candidates: List[Tuple[str, str]] = []
            seen: Set[str] = set()
            for fa_file in sorted(glob.glob(str(work_dir / "seqs" / "*.fa"))):
                acc = os.path.basename(fa_file).replace(".fa", "")
                if acc not in expected_len:
                    continue
                exp_L = expected_len[acc]
                lines = [l.strip() for l in open(fa_file, encoding="utf-8") if l.strip()]
                designs: List[Tuple[str, str]] = []
                for i in range(2, len(lines) - 1, 2):
                    hdr = lines[i][1:]
                    seq = lines[i + 1]
                    if "/" in seq or len(seq) != exp_L or not is_valid_synthetic_seq(seq, min_len=min_l, max_len=max_l):
                        continue
                    m_t = re.search(r"T=([0-9.]+)", hdr)
                    m_rec = re.search(r"seq_recovery=([0-9.]+)", hdr)
                    t_val = m_t.group(1) if m_t else sampling_temp.split()[0]
                    rec_val = float(m_rec.group(1)) if m_rec else 0.0
                    if rec_val >= rec_ceiling:
                        continue
                    meta = f"cell={cell} model=ProteinMPNN_v_48_020 pdb=AF-{acc} T={t_val} seq_recovery={rec_val:.2f}"
                    if is_partial:
                        meta += " protocol=partial50"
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
        save_fasta(out_fa, cell, candidates[:target_n])
        print(f"[DONE] {cell}: {len(candidates[:target_n])} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)


# =============================================================================
# 7. ESM-IF1 (fresh_t02, long_esm_if1_struct)
# =============================================================================

def run_esm_if1_cells(
    cells: Sequence[str],
    lockbox_dir: Path,
    raw_dir: Path,
    target_n: int,
) -> None:
    import esm
    import esm.inverse_folding
    import torch
    import torch.nn.functional as F
    from esm.inverse_folding.util import CoordBatchConverter

    todo = [c for c in cells if count_fasta(raw_dir / f"{c}.fasta") < target_n]
    if not todo:
        print("[ESM-IF1] All requested cells already complete.", flush=True)
        return

    print(f"[ESM-IF1] Loading esm_if1_gvp4_t16_142M_UR50 for {todo}...", flush=True)
    model, _ = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.cuda().eval()
    dictionary = model.decoder.dictionary
    batch_converter = CoordBatchConverter(dictionary)
    mask_idx = dictionary.get_idx("<mask>")
    cath_idx = dictionary.get_idx("<cath>")
    valid_ids = [dictionary.get_idx(c) for c in CANONICAL_AA if c in dictionary.tok_to_idx]

    for cell in todo:
        t0 = time.time()
        seed = cell_seed(cell)
        rng = random.Random(seed)
        torch.manual_seed(seed)
        out_fa = raw_dir / f"{cell}.fasta"

        is_long = cell == "long_esm_if1_struct"
        min_l, max_l = (501, 950) if is_long else (50, 500)
        temps = [0.3, 0.5] if is_long else [0.2]
        meta_json = lockbox_dir / ("afdb_templates_long.json" if is_long else "afdb_templates_inrange.json")
        pool = json.loads(meta_json.read_text())

        loaded = []
        load_errors = 0
        for e in pool:
            pdb_p = lockbox_dir / e["pdb_rel"]
            if not pdb_p.is_file():
                continue
            try:
                struct = esm.inverse_folding.util.load_structure(str(pdb_p))
                coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(struct)
                if len(coords) == int(e["len"]):
                    loaded.append((e["acc"], coords, native_seq))
            except Exception as exc:
                load_errors += 1
                if load_errors <= 3:
                    print(f"  [{cell}] WARN failed loading {e.get('acc')}: {exc}", file=sys.stderr, flush=True)
                continue
        if not loaded:
            raise RuntimeError(f"[{cell}] loaded 0 valid PDB structures out of {len(pool)} (errors={load_errors})!")
        loaded = window_sort(loaded, key=lambda x: len(x[1]), window_size=48, rng=rng)
        print(f"  [{cell}] loaded {len(loaded)} PDB structures (temps={temps})", flush=True)

        candidates: List[Tuple[str, str]] = []
        seen: Set[str] = set()
        accepted_accs: Set[str] = set()
        batch_size = 8 if is_long else 16

        for start in range(0, len(loaded), batch_size):
            chunk = loaded[start : start + batch_size]
            B = len(chunk)
            max_L = max(len(c[1]) for c in chunk)
            batch_temps = torch.tensor([rng.choice(temps) for _ in range(B)], device="cuda", dtype=torch.float32)
            batch_coords, confidence, _, _, padding_mask = batch_converter(
                [(c[1], None, None) for c in chunk], device="cuda"
            )
            with torch.no_grad():
                enc_out = model.encoder(batch_coords, padding_mask, confidence)
            for _attempt in range(4):
                sampled = torch.full((B, 1 + max_L), mask_idx, dtype=torch.long, device="cuda")
                sampled[:, 0] = cath_idx
                inc_state: Dict = {}
                with torch.no_grad():
                    for i in range(1, max_L + 1):
                        logits, _ = model.decoder(sampled[:, :i], enc_out, incremental_state=inc_state)
                        step_logits = logits[:, :, -1].float() / batch_temps.unsqueeze(-1)
                        mask = torch.full_like(step_logits, float("-inf"))
                        mask[:, valid_ids] = step_logits[:, valid_ids]
                        nxt = torch.multinomial(F.softmax(mask, dim=-1), 1).squeeze(-1)
                        sampled[:, i] = nxt
                rows = sampled[:, 1:].tolist()
                need_retry = False
                for bi, (acc, coords, native_seq) in enumerate(chunk):
                    if acc in accepted_accs:
                        continue
                    Lb = len(coords)
                    seq_str = "".join(dictionary.get_tok(tid) for tid in rows[bi][:Lb])
                    rec = sum(a == b for a, b in zip(seq_str, native_seq)) / Lb
                    if len(seq_str) == Lb and rec < 0.90 and is_valid_synthetic_seq(seq_str, min_len=min_l, max_len=max_l) and seq_str not in seen:
                        seen.add(seq_str)
                        accepted_accs.add(acc)
                        meta = f"cell={cell} model=esm_if1_142M pdb=AF-{acc} T={float(batch_temps[bi]):.1f} rec={rec:.2f}"
                        candidates.append((meta, seq_str))
                    else:
                        need_retry = True
                if not need_retry:
                    break
            if (start // batch_size + 1) % 6 == 0 or start + batch_size >= len(loaded):
                print(f"  [{cell}] progress {len(candidates)}/{len(loaded)} ({time.time()-t0:.1f}s)", flush=True)

        if not candidates:
            raise RuntimeError(f"[{cell}] produced 0 valid sequences!")
        rng.shuffle(candidates)
        save_fasta(out_fa, cell, candidates[:target_n])
        print(f"[DONE] {cell}: {len(candidates[:target_n])} seqs -> {out_fa} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()


# =============================================================================
# 8. Strict Post-Generation MMseqs2 Hygiene (<25%-ID vs v4.4 + Symmetric Viral Scrub)
# =============================================================================

def run_post_gen_hygiene(
    cells: Sequence[str],
    raw_dir: Path,
    clean_dir: Path,
    v4_ref_fasta: Path,
    viral_sprot: Path,
    viral_nr90: Path,
    mmseqs_bin: str,
    threads: int = 16,
) -> Dict:
    clean_dir.mkdir(parents=True, exist_ok=True)
    all_entries: List[Tuple[str, str, str, str]] = []  # (qid, cell, hdr, seq)
    raw_counts: Dict[str, int] = collections.Counter()
    for cell in cells:
        p = raw_dir / f"{cell}.fasta"
        if not p.is_file():
            continue
        idx = 0
        for hdr, seq in parse_fasta(p):
            qid = f"{cell}__{idx:04d}"
            all_entries.append((qid, cell, hdr, seq))
            raw_counts[cell] += 1
            idx += 1

    def search_hits(q_recs: Sequence[Tuple[str, str]], target_fa: Path, sens: float, tag: str) -> Set[str]:
        if not q_recs:
            return set()
        with tempfile.TemporaryDirectory(prefix=f"hyg_{tag}_") as td:
            q_fa = Path(td) / "q.fasta"
            out_tsv = Path(td) / "hits.tsv"
            tmp = Path(td) / "tmp"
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
            hits: Set[str] = set()
            if out_tsv.is_file():
                for line in open(out_tsv, encoding="utf-8"):
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 6 and float(parts[2]) >= 0.25 and max(float(parts[3]), float(parts[4])) >= 0.30 and float(parts[5]) <= 5e-2:
                        hits.add(parts[0])
            print(f"  [hygiene:{tag}] queries={len(q_recs):,} -> {len(hits):,} hits dropped", flush=True)
            return hits

    q_all = [(q, s) for q, _, _, s in all_entries]
    bad_v4 = search_hits(q_all, v4_ref_fasta, 7.5, "vs_v44")
    surv = [(q, s) for q, s in q_all if q not in bad_v4]
    bad_v1 = search_hits(surv, viral_sprot, 7.5, "vs_vir_sprot")
    surv = [(q, s) for q, s in surv if q not in bad_v1]
    bad_v2 = search_hits(surv, viral_nr90, 5.7, "vs_vir_nr90")
    clean_ids = {q for q, _ in surv if q not in bad_v2}

    by_cell: Dict[str, List[Tuple[str, str]]] = collections.defaultdict(list)
    seen_global: Set[str] = set()
    for qid, cell, hdr, seq in all_entries:
        if qid not in clean_ids:
            continue
        sh = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        if sh in seen_global:
            continue
        seen_global.add(sh)
        by_cell[cell].append((hdr, seq))

    summary = {"per_cell": {}, "totals": {"raw": len(all_entries), "dropped_v44": len(bad_v4), "dropped_viral": len(bad_v1) + len(bad_v2), "clean": 0}}
    for cell in cells:
        recs = by_cell.get(cell, [])
        out_p = clean_dir / f"{cell}.fasta"
        with open(out_p, "w", encoding="utf-8") as f:
            for hdr, seq in recs:
                f.write(f">{hdr}\n")
                for i in range(0, len(seq), 80):
                    f.write(seq[i : i + 80] + "\n")
        summary["per_cell"][cell] = {"raw": raw_counts.get(cell, 0), "clean": len(recs)}
        summary["totals"]["clean"] += len(recs)

    (clean_dir.parent / "gen_hygiene_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[hygiene] DONE: {summary['totals']}", flush=True)
    empty_cells = [c for c in cells if summary["per_cell"].get(c, {}).get("clean", 0) == 0]
    if empty_cells:
        raise RuntimeError(f"[hygiene] Empty cells after post-gen hygiene: {empty_cells}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lockbox-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--v4-ref-fasta", type=Path, default=None)
    ap.add_argument("--viral-sprot", type=Path, default=None)
    ap.add_argument("--viral-nr90", type=Path, default=None)
    ap.add_argument("--mpnn-repo", type=str, default="/root/ProteinMPNN")
    ap.add_argument("--dplm-src", type=str, default="/root/plm_lockbox/round2/repos_cache/dplm/src")
    ap.add_argument("--mmseqs-bin", type=str, default="mmseqs")
    ap.add_argument("--cells", type=str, default="all")
    ap.add_argument("--target-n", type=int, default=300)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-post-filter", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or args.lockbox_dir
    raw_dir = out_dir / "generated_raw"
    clean_dir = out_dir / "generated_clean"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ql_inrange = {int(k): float(v) for k, v in json.loads((args.lockbox_dir / "lockbox_ql_pmf_inrange.json").read_text()).items()}
    ql_long = {int(k): float(v) for k, v in json.loads((args.lockbox_dir / "lockbox_ql_pmf_long.json").read_text()).items()}

    cells = list(ALL_CELLS) if args.cells == "all" else [c.strip() for c in args.cells.split(",") if c.strip()]
    for c in cells:
        if c not in ALL_CELLS:
            raise ValueError(f"Unknown cell: {c}")

    # Group by model to avoid repeated checkpoint loads
    p3_cells = [c for c in cells if "progen3" in c]
    if p3_cells:
        run_progen3_cells(p3_cells, args.lockbox_dir, raw_dir, ql_inrange, ql_long, args.target_n)

    p2_cells = [c for c in cells if "progen2" in c]
    if p2_cells:
        run_progen2_cells(p2_cells, raw_dir, ql_inrange, ql_long, args.target_n)

    if "rita_xl_lowT" in cells:
        run_rita_cell(raw_dir, ql_inrange, args.target_n)

    if "long_protgpt2" in cells:
        run_protgpt2_long(raw_dir, ql_long, args.target_n)

    dplm_cells = [c for c in cells if "dplm" in c]
    if dplm_cells:
        run_dplm_cells(dplm_cells, raw_dir, args.dplm_src, ql_inrange, ql_long, args.target_n)

    mpnn_cells = [c for c in cells if "mpnn" in c]
    if mpnn_cells:
        run_mpnn_cells(mpnn_cells, args.lockbox_dir, raw_dir, args.mpnn_repo, args.target_n)

    if1_cells = [c for c in cells if "esm_if1" in c]
    if if1_cells:
        run_esm_if1_cells(if1_cells, args.lockbox_dir, raw_dir, args.target_n)

    if not args.skip_post_filter:
        assert args.v4_ref_fasta and args.viral_sprot and args.viral_nr90, "Need --v4-ref-fasta, --viral-sprot, --viral-nr90"
        run_post_gen_hygiene(cells, raw_dir, clean_dir, args.v4_ref_fasta, args.viral_sprot, args.viral_nr90, args.mmseqs_bin, args.threads)


if __name__ == "__main__":
    main()
