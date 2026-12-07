#!/usr/bin/env python3
"""Round 2 autoregressive sequence generators with strict EOS termination and on-policy Q(L) matching.

Models supported via --model:
  - protgpt2  : nferruz/ProtGPT2 (738M, max_new_tokens=250 BPE, strict <|endoftext|>)
  - progen2   : hugohrban/progen2-large (2.7B, upgraded from 151M, strict '2' stop token)
  - rita      : lightonai/RITA_xl (1.2B, upgraded from 300M, unforced <EOS> prompt + N->C orientation)
  - zymctrl   : nferruz/ZymCTRL (738M, 1,000 distinct 4-digit EC classes, strict <end> stop)
  - protmamba : ProtMamba-Long-foundation (107M, 1,000 disjoint Swiss-Prot homolog clusters, top_p=0.95)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA,
    MAX_LEN,
    MIN_LEN,
    MemorizationFilter,
    is_valid_synthetic_seq,
    match_target_lengths,
    parse_fasta,
    pilot_seed_offset,
    resolve_input_path,
    sample_target_lengths,
    save_fasta,
    tag_header,
    window_sort,
)


def _resolve_ar_target_lengths(
    manifest: Dict,
    model_key: str,
    target: int,
    pilot: bool,
    tag: str,
    seed: int,
    cfg: Dict,
) -> List[int]:
    """Return target_lengths from manifest, or draw fresh i.i.d. Q(L) lengths for fresh_lengths/w5_*/w55_*."""
    if pilot and (cfg.get("fresh_lengths") or str(tag).startswith(("w5_", "w55_"))):
        pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
        return sample_target_lengths(pmf, target, seed=seed + 31)
    lengths = list(manifest["target_lengths"][model_key])
    return lengths[:target] if pilot else lengths


def sample_top_p(logits, top_p: float = 0.95):
    import torch

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(sorted_indices_to_remove, float("-inf"))
    probs = torch.softmax(sorted_logits, dim=-1)
    next_rel = torch.multinomial(probs, num_samples=1)
    return sorted_indices.gather(-1, next_rel)


def apply_window_rep_penalty(logits, token_history, penalty: float = 1.15, window: int = 40) -> None:
    import torch

    if penalty <= 1.0 or token_history.shape[1] == 0:
        return
    recent = token_history[:, -window:]
    B = logits.shape[0]
    for b in range(B):
        uniq = torch.unique(recent[b])
        vals = logits[b, uniq]
        logits[b, uniq] = torch.where(vals > 0, vals / penalty, vals * penalty)


def run_protgpt2(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    temp = float(cfg.get("temp", 1.0))
    top_k = int(cfg.get("top_k", 950))
    top_p = float(cfg.get("top_p", 1.0))
    rep_pen = float(cfg.get("rep_penalty", 1.2))

    if pilot and protocol == "primed":
        return _run_protgpt2_primed(manifest, cfg)

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ProtGPT2.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProtGPT2] Already complete at {out_file}")
        return

    t0 = time.time()
    seed = int(manifest["seeds"]["ProtGPT2"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    mem_filter = MemorizationFilter(
        resolve_input_path(
            manifest.get("ref_memorization_fasta"),
            manifest.get("_manifest_path"),
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    )
    target_lengths = _resolve_ar_target_lengths(manifest, "ProtGPT2", target, pilot, tag, seed, cfg)

    print(f"=== Running ProtGPT2 (nferruz/ProtGPT2, T={temp} top_k={top_k} top_p={top_p} rep={rep_pen}) ===")
    tok = AutoTokenizer.from_pretrained("nferruz/ProtGPT2")
    model = AutoModelForCausalLM.from_pretrained("nferruz/ProtGPT2", torch_dtype=torch.bfloat16).cuda().eval()

    eos_id = tok.eos_token_id
    batch_size = 64
    prompt_ids = tok.encode("<|endoftext|>\n", return_tensors="pt").cuda().repeat(batch_size, 1)
    prompt_len = prompt_ids.shape[1]
    attn_mask = torch.ones_like(prompt_ids)

    gen_kwargs = dict(
        min_new_tokens=15,
        max_new_tokens=250,
        do_sample=True,
        top_k=(top_k if top_k > 0 else 0),
        temperature=temp,
        repetition_penalty=rep_pen,
        pad_token_id=eos_id,
        eos_token_id=eos_id,
    )
    if top_p < 1.0:
        gen_kwargs["top_p"] = top_p

    base_meta = f"model=ProtGPT2_738M prompt=<|endoftext|>"
    if pilot:
        base_meta = f"{base_meta} T={temp} topk={top_k} topp={top_p} rep={rep_pen}"

    pool_goal = int(target * 2.3) if (pilot and target >= 300) else int(target * 3.8)
    candidates: List[Tuple[str, str]] = []
    seen = set()
    truncated_dropped = 0
    mem_dropped = 0

    while len(candidates) < pool_goal:
        with torch.no_grad():
            outputs = model.generate(prompt_ids, attention_mask=attn_mask, **gen_kwargs)

        for row_t in outputs:
            gen_ids = row_t[prompt_len:].tolist()
            if eos_id not in gen_ids:
                truncated_dropped += 1
                continue
            stop_pos = gen_ids.index(eos_id)
            decoded = tok.decode(gen_ids[:stop_pos], skip_special_tokens=True)
            raw = decoded.replace("\n", "").replace(" ", "").replace("\r", "").upper()
            if not (MIN_LEN <= len(raw) <= MAX_LEN) or any(c not in CANONICAL_AA for c in raw):
                continue
            if not is_valid_synthetic_seq(raw, max_run=9) or raw in seen:
                continue
            if mem_filter.is_memorized(raw):
                mem_dropped += 1
                continue
            seen.add(raw)
            candidates.append((tag_header(base_meta, tag), raw))

        print(
            f"[ProtGPT2] EOS pool: {len(candidates)}/{pool_goal} "
            f"(dropped_non_eos={truncated_dropped}, mem_filtered={mem_dropped}, {time.time() - t0:.1f}s)"
        )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_file, "ProtGPT2", selected)
    print(f"[DONE] Saved {len(selected)} ProtGPT2 sequences to {out_file} in {time.time() - t0:.1f}s")


def _run_protgpt2_primed(manifest: Dict, cfg: Dict) -> None:
    """Tier-2 primed-on-natural protocol: seed the first `prime_frac` of a length-matched
    natural N-terminus, let ProtGPT2 continue. Probes the de-novo <-> edit boundary."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tag = cfg.get("pilot_tag", "")
    out_file = Path(cfg["pilot_out"])
    target = int(cfg.get("pilot_n", 200))
    prime_frac = float(cfg.get("prime_frac", 0.15))
    temp = float(cfg.get("temp", 1.0))
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProtGPT2-primed] Already complete at {out_file}")
        return

    t0 = time.time()
    seed = int(manifest["seeds"]["ProtGPT2"]) + pilot_seed_offset(tag)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    mem_filter = MemorizationFilter(manifest.get("ref_memorization_fasta"))

    nat_path = cfg.get("prime_fasta") or manifest.get("natural_disjoint_fasta")
    naturals = [
        (h, s)
        for h, s in parse_fasta(nat_path)
        if MIN_LEN <= len(s) <= MAX_LEN and all(c in CANONICAL_AA for c in s)
    ]
    rng.shuffle(naturals)
    print(f"=== Running ProtGPT2 primed-on-natural (frac={prime_frac}, T={temp}) over {len(naturals)} natural seeds ===")

    tok = AutoTokenizer.from_pretrained("nferruz/ProtGPT2")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("nferruz/ProtGPT2", torch_dtype=torch.bfloat16).cuda().eval()
    eos_id = tok.eos_token_id

    candidates: List[Tuple[str, str]] = []
    seen = set()
    src_used = set()
    batch_size = 32
    i = 0
    while len(candidates) < int(target * 1.1) and i < len(naturals):
        chunk = naturals[i : i + batch_size]
        i += batch_size
        prompts, fragments, srcs = [], [], []
        for h, s in chunk:
            acc = h.split()[0]
            flen = max(5, int(len(s) * prime_frac))
            frag = s[:flen]
            prompts.append("<|endoftext|>\n" + frag)
            fragments.append(frag)
            srcs.append(acc)

        enc = tok(prompts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].cuda()
        attn = enc["attention_mask"].cuda()
        in_len = input_ids.shape[1]
        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                attention_mask=attn,
                min_new_tokens=15,
                max_new_tokens=250,
                do_sample=True,
                top_k=950,
                temperature=temp,
                repetition_penalty=1.2,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
            )

        for frag, acc, row in zip(fragments, srcs, outputs):
            gen_ids = row[in_len:].tolist()
            if eos_id not in gen_ids:
                continue
            stop_pos = gen_ids.index(eos_id)
            cont = tok.decode(gen_ids[:stop_pos], skip_special_tokens=True)
            cont = cont.replace("\n", "").replace(" ", "").replace("\r", "").upper()
            full = frag + cont
            if not (MIN_LEN <= len(full) <= MAX_LEN) or any(c not in CANONICAL_AA for c in full):
                continue
            if not is_valid_synthetic_seq(full, max_run=9) or full in seen or acc in src_used:
                continue
            # Reject only if the *generated* continuation (not the natural seed) is regurgitated.
            if len(cont) >= 40 and mem_filter.is_memorized(cont):
                continue
            seen.add(full)
            src_used.add(acc)
            meta = (
                f"model=ProtGPT2_738M protocol=primed prime_frac={prime_frac} "
                f"src={acc} prime_len={len(frag)} T={temp}"
            )
            candidates.append((tag_header(meta, tag), full))

        print(f"[ProtGPT2-primed] accepted {len(candidates)}/{target} ({time.time() - t0:.1f}s)")

    rng.shuffle(candidates)
    save_fasta(out_file, "ProtGPT2", candidates[:target])
    print(f"[DONE] Saved {len(candidates[:target])} primed ProtGPT2 sequences to {out_file} in {time.time() - t0:.1f}s")


def run_progen2(
    manifest: Dict, out_dir: Path, model_id: str = "hugohrban/progen2-large", cfg: Optional[Dict] = None
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    model_id = cfg.get("progen2_id") or model_id
    temps = cfg.get("temps") or ([float(cfg["temp"])] if cfg.get("temp") is not None else [0.85, 0.95])
    top_p = float(cfg.get("top_p", 0.95))
    rep_pen = float(cfg.get("rep_penalty", 1.15))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ProGen2.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProGen2] Already complete at {out_file}")
        return

    t0 = time.time()
    seed = int(manifest["seeds"]["ProGen2"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    mem_filter = MemorizationFilter(
        resolve_input_path(
            manifest.get("ref_memorization_fasta"),
            manifest.get("_manifest_path"),
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    )
    target_lengths = _resolve_ar_target_lengths(manifest, "ProGen2", target, pilot, tag, seed, cfg)

    short_tag = model_id.split("/")[-1]
    print(f"=== Running ProGen2 ({model_id}, temps={temps} top_p={top_p} rep={rep_pen}, strict '2' EOS) ===")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()

    def tok_id(ch: str) -> int:
        enc = tok.encode(ch)
        return enc.ids[0] if hasattr(enc, "ids") else enc[0]

    bos_id = tok_id("1")
    eos_id = tok_id("2")
    stop_ids = [eos_id, bos_id]
    canonical_ids = sorted([tok_id(c) for c in CANONICAL_AA])
    id_to_aa = {tok_id(c): c for c in CANONICAL_AA}

    max_steps = 530
    num_heads = model.config.n_head
    head_dim = model.config.embed_dim // num_heads
    rot_dim = model.config.rotary_dim or head_dim
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rot_dim, 2, device="cuda", dtype=torch.float32) / rot_dim))
    t_pos = torch.arange(max_steps + 16, device="cuda", dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
    sin_all = freqs.sin().repeat_interleave(2, dim=-1).to(torch.bfloat16)[None, None, :, :]
    cos_all = freqs.cos().repeat_interleave(2, dim=-1).to(torch.bfloat16)[None, None, :, :]

    def rotate_every_two(x):
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    batch_size = 16 if "xlarge" in short_tag.lower() else (48 if "large" in short_tag.lower() else 96)
    pool_goal = int(target * 1.45) if pilot else int(target * 2.5)
    candidates: List[Tuple[str, str]] = []
    seen = set()
    non_eos = 0
    num_layers = len(model.transformer.h)
    k_caches = torch.empty(
        (num_layers, batch_size, num_heads, max_steps, head_dim), device="cuda", dtype=torch.bfloat16
    )
    v_caches = torch.empty(
        (num_layers, batch_size, num_heads, max_steps, head_dim), device="cuda", dtype=torch.bfloat16
    )
    log_rep = math.log(max(1.0, rep_pen)) * 2.5

    while len(candidates) < pool_goal:
        temp = rng.choice(temps)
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
                    k_full = k_caches[l_idx, :, :, : step + 1, :]
                    v_full = v_caches[l_idx, :, :, : step + 1, :]

                    att_out = torch.nn.functional.scaled_dot_product_attention(q_new, k_full, v_full, is_causal=False)
                    att_out = att_out.permute(0, 2, 1, 3).contiguous().view(N, L_step, E)
                    att_out = block.attn.out_proj(att_out)
                    x = att_out + block.mlp(h) + r

                x = model.transformer.ln_f(x)
                logits = model.lm_head(x[:, -1, :]).float()

                # Shift-invariant additive repetition penalty on recent canonical tokens
                if log_rep > 0.0 and curr.shape[1] > 1:
                    recent = curr[:, 1:][:, -40:]
                    for b in range(batch_size):
                        u = torch.unique(recent[b])
                        logits[b, u] -= log_rep
                logits = logits / temp

                mask = torch.full_like(logits, float("-inf"))
                mask[:, canonical_ids] = logits[:, canonical_ids]
                if step >= MIN_LEN:
                    mask[:, stop_ids] = logits[:, stop_ids]

                if top_p < 1.0:
                    next_tok = sample_top_p(mask, top_p=top_p)
                else:
                    probs = torch.softmax(mask, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                curr = torch.cat([curr, next_tok], dim=1)
                tok_sq = next_tok.squeeze(-1)
                finished |= (tok_sq == eos_id) | (tok_sq == bos_id)
                if finished.all():
                    break

        for row in curr[:, 1:].tolist():
            hit_stops = [row.index(sid) for sid in stop_ids if sid in row]
            if not hit_stops:
                non_eos += 1
                continue
            stop_idx = min(hit_stops)
            aa_chars = [id_to_aa[tid] for tid in row[:stop_idx] if tid in id_to_aa]
            if len(aa_chars) != stop_idx:
                continue
            s = "".join(aa_chars)
            if not (MIN_LEN <= len(s) <= MAX_LEN):
                continue
            if not is_valid_synthetic_seq(s, max_run=9) or s in seen:
                continue
            if mem_filter.is_memorized(s):
                continue
            seen.add(s)
            meta = f"model={short_tag} dir=N2C T={temp}"
            if pilot:
                meta = f"{meta} topp={top_p} rep={rep_pen}"
            candidates.append((tag_header(meta, tag), s))

        print(
            f"[ProGen2] EOS pool: {len(candidates)}/{pool_goal} "
            f"(dropped_non_eos={non_eos}, {time.time() - t0:.1f}s)"
        )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_file, "ProGen2", selected)
    print(f"[DONE] Saved {len(selected)} ProGen2 sequences to {out_file} in {time.time() - t0:.1f}s")


def run_rita(
    manifest: Dict, out_dir: Path, model_id: str = "lightonai/RITA_xl", cfg: Optional[Dict] = None
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    model_id = cfg.get("rita_id") or model_id
    temps = cfg.get("temps") or ([float(cfg["temp"])] if cfg.get("temp") is not None else [0.9, 1.0])
    top_p = float(cfg.get("top_p", 0.95))
    rep_pen = float(cfg.get("rep_penalty", 1.15))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "RITA.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[RITA] Already complete at {out_file}")
        return

    t0 = time.time()
    seed = int(manifest["seeds"]["RITA"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    mem_filter = MemorizationFilter(
        resolve_input_path(
            manifest.get("ref_memorization_fasta"),
            manifest.get("_manifest_path"),
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    )
    target_lengths = _resolve_ar_target_lengths(manifest, "RITA", target, pilot, tag, seed, cfg)

    short_tag = model_id.split("/")[-1]
    print(f"=== Running RITA ({model_id}, temps={temps} top_p={top_p} rep={rep_pen}, strict <EOS>) ===")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).cuda().eval()

    vocab = tok.get_vocab()
    id_to_tok = {v: k for k, v in vocab.items()}
    canonical_ids = sorted([vocab[c] for c in CANONICAL_AA if c in vocab])
    eos_id = vocab["<EOS>"]

    max_steps = 530
    num_heads = model.config.num_heads
    head_dim = model.config.d_model // num_heads
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim))
    t_pos = torch.arange(max_steps + 16, device="cuda", dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t_pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1).to(torch.bfloat16)
    cos_all = emb.cos()[None, None, :, :]
    sin_all = emb.sin()[None, None, :, :]

    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    batch_size = 96
    pool_goal = int(target * 2.4) if pilot else int(target * 3.4)
    candidates: List[Tuple[str, str]] = []
    seen = set()
    non_eos = 0

    while len(candidates) < pool_goal:
        temp = rng.choice(temps)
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
                    k_caches[l_idx] = k_full
                    v_caches[l_idx] = v_full

                    att_out = torch.nn.functional.scaled_dot_product_attention(q_new, k_full, v_full, is_causal=False)
                    att_out = att_out.transpose(1, 2).contiguous().view(N, L_step, D)
                    x = x + sa.proj(att_out)
                    x = x + layer.mlp(layer.mlp_norm(x))

                x = model.transformer.final_norm(x)
                logits = model.lm_head(x[:, -1, :]).float()

                apply_window_rep_penalty(logits, curr[:, 1:], penalty=rep_pen, window=35)
                logits = logits / temp

                mask = torch.full_like(logits, float("-inf"))
                mask[:, canonical_ids] = logits[:, canonical_ids]
                if step >= MIN_LEN:
                    mask[:, eos_id] = logits[:, eos_id]

                if top_p < 1.0:
                    next_tok = sample_top_p(mask, top_p=top_p)
                else:
                    probs = torch.softmax(mask, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                curr = torch.cat([curr, next_tok], dim=1)
                finished |= (next_tok.squeeze(-1) == eos_id)
                if finished.all():
                    break

        for row in curr[:, 1:].tolist():
            if eos_id not in row:
                non_eos += 1
                continue
            stop_idx = row.index(eos_id)
            chars = [id_to_tok[tid] for tid in row[:stop_idx] if id_to_tok.get(tid, "") in CANONICAL_AA]
            if len(chars) != stop_idx or not (MIN_LEN <= len(chars) <= MAX_LEN):
                continue
            s = "".join(chars)
            # RITA was trained 50/50 on N->C and C->N proteins without direction tags;
            # reverse C->N draws (ending in Met, not starting with Met) back to N->C.
            orient = "N2C"
            if s[0] != "M" and s[-1] == "M":
                s = s[::-1]
                orient = "C2N_rev"
            if not is_valid_synthetic_seq(s, max_run=9) or s in seen:
                continue
            if mem_filter.is_memorized(s):
                continue
            seen.add(s)
            meta = f"model={short_tag} T={temp} orient={orient}"
            if pilot:
                meta = f"{meta} topp={top_p} rep={rep_pen}"
            candidates.append((tag_header(meta, tag), s))

        print(
            f"[RITA] EOS pool: {len(candidates)}/{pool_goal} "
            f"(dropped_non_eos={non_eos}, {time.time() - t0:.1f}s)"
        )

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9)
    save_fasta(out_file, "RITA", selected)
    print(f"[DONE] Saved {len(selected)} RITA sequences to {out_file} in {time.time() - t0:.1f}s")


def run_zymctrl(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    temp = float(cfg.get("temp", 0.95))
    top_k = int(cfg.get("top_k", 9))
    rep_pen = float(cfg.get("rep_penalty", 1.2))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ZymCTRL.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ZymCTRL] Already complete at {out_file}")
        return

    t0 = time.time()
    seed = int(manifest["seeds"]["ZymCTRL"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    mem_filter = MemorizationFilter(
        resolve_input_path(
            manifest.get("ref_memorization_fasta"),
            manifest.get("_manifest_path"),
            ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
        )
    )
    target_lengths = _resolve_ar_target_lengths(manifest, "ZymCTRL", target, pilot, tag, seed, cfg)
    ec_pool = list(manifest["zymctrl_ecs"])
    if cfg.get("exclude_ecs"):
        excl_path = resolve_input_path(cfg["exclude_ecs"], manifest.get("_manifest_path"))
        if excl_path is None or not Path(excl_path).exists():
            raise FileNotFoundError(f"--exclude-ecs file not found: {cfg['exclude_ecs']}")
        excl_ecs = {
            line.strip()
            for line in Path(excl_path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        before_n = len(ec_pool)
        ec_pool = [e for e in ec_pool if str(e["ec"]).strip() not in excl_ecs]
        random.Random(seed).shuffle(ec_pool)
        print(f"[ZymCTRL] Excluded {before_n - len(ec_pool)} ECs ({len(ec_pool)} remaining)")

    print(f"=== Running ZymCTRL on {len(ec_pool)} distinct 4-digit EC classes (T={temp} top_k={top_k} rep={rep_pen}, strict <end> EOS) ===")
    tok = AutoTokenizer.from_pretrained("nferruz/ZymCTRL")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    model = AutoModelForCausalLM.from_pretrained("nferruz/ZymCTRL", torch_dtype=torch.bfloat16).cuda().eval()

    end_id = tok.encode("<end>")[0]
    eot_id = tok.eos_token_id
    stop_ids = [tid for tid in (end_id, eot_id) if tid is not None]

    # Generate `reps_per_ec` samples per EC across batches of distinct ECs (~48 seqs/batch)
    reps_per_ec = max(1, int(cfg.get("zymctrl_reps_per_ec", 3)))
    ec_Batch = max(4, 48 // reps_per_ec)
    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()
    accepted_ecs = set()
    ec_goal = int(target * 1.4) if pilot else target + 220

    for start in range(0, len(ec_pool), ec_Batch):
        chunk = ec_pool[start : start + ec_Batch]
        prompts = []
        prompt_ecs = []
        for item in chunk:
            ec = str(item["ec"])
            for _ in range(reps_per_ec):
                prompts.append(f"{ec}<sep><start>")
                prompt_ecs.append(ec)

        enc = tok(prompts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].cuda()
        attn_mask = enc["attention_mask"].cuda()
        in_len = input_ids.shape[1]

        with torch.no_grad():
            outputs = model.generate(
                input_ids,
                attention_mask=attn_mask,
                min_new_tokens=45,
                max_new_tokens=530,
                do_sample=True,
                top_k=(top_k if top_k > 0 else 0),
                temperature=temp,
                repetition_penalty=rep_pen,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stop_ids,
            )

        for ec, row_t in zip(prompt_ecs, outputs):
            gen_ids = row_t[in_len:].tolist()
            # Must explicitly contain <end> or <|endoftext|>
            hit_stops = [gen_ids.index(sid) for sid in stop_ids if sid in gen_ids]
            if not hit_stops:
                continue
            stop_pos = min(hit_stops)
            decoded = tok.decode(gen_ids[:stop_pos], skip_special_tokens=True)
            s = decoded.replace(" ", "").replace("\n", "").upper()
            if not (MIN_LEN <= len(s) <= MAX_LEN) or any(c not in CANONICAL_AA for c in s):
                continue
            if not is_valid_synthetic_seq(s, max_run=9) or s in seen_seqs:
                continue
            if mem_filter.is_memorized(s):
                continue
            seen_seqs.add(s)
            accepted_ecs.add(ec)
            meta = f"model=ZymCTRL_738M EC={ec}"
            if pilot:
                meta = f"{meta} T={temp} topk={top_k} rep={rep_pen}"
            candidates.append((tag_header(meta, tag), s))

        if (start // ec_Batch + 1) % 8 == 0 or len(accepted_ecs) >= ec_goal:
            print(
                f"[ZymCTRL] Distinct ECs with clean EOS: {len(accepted_ecs)}/{len(ec_pool)} "
                f"(total candidates={len(candidates)}, {time.time() - t0:.1f}s)"
            )
        if len(accepted_ecs) >= ec_goal:
            break

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="EC=")
    save_fasta(out_file, "ZymCTRL", selected)
    print(f"[DONE] Saved {len(selected)} ZymCTRL sequences ({len({m for m,_ in selected})} distinct ECs) to {out_file}")


def run_protmamba(
    manifest: Dict, out_dir: Path, weights_bin: str, cfg: Optional[Dict] = None
) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers.models.mamba.modeling_mamba import MambaBlock, MambaConfig, MambaRMSNorm

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    temp = float(cfg.get("temp", 0.92))
    top_p = float(cfg.get("top_p", 0.95))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ProtMamba.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProtMamba] Already complete at {out_file}")
        return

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
    seed = int(manifest["seeds"]["ProtMamba"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    m_path = manifest.get("_manifest_path")
    ref_fasta = resolve_input_path(
        manifest.get("ref_memorization_fasta"), m_path, ("sprot_nonviral_50_500.fasta",)
    )
    mem_filter = MemorizationFilter(ref_fasta)
    target_lengths = _resolve_ar_target_lengths(manifest, "ProtMamba", target, pilot, tag, seed, cfg)

    if cfg.get("clusters_json"):
        clusters_path = resolve_input_path(cfg["clusters_json"], m_path)
    else:
        clusters_path = resolve_input_path(
            manifest.get("protmamba_clusters_json"), m_path, ("protmamba_clusters.json",)
        )
    weights_path = resolve_input_path(
        weights_bin, m_path, ("protmamba_pytorch_model.bin",)
    )
    clusters_data = json.loads(Path(clusters_path).read_text(encoding="utf-8"))
    print(f"=== Running ProtMamba on {len(clusters_data)} disjoint full-length homolog clusters (T={temp} top_p={top_p}, strict <cls> EOS) ===")

    model = ProtMambaFast()
    model.load_protmamba_weights(str(weights_path))
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()

    # Encode each cluster's full-length homologs (up to ~1800 context tokens) ending with <cls> (pos=0)
    encoded_prompts = []
    for item in clusters_data:
        cid = item["cluster_id"]
        homologs = item["homologs"]
        toks: List[int] = []
        pos: List[int] = []
        for s in homologs:
            if len(toks) + len(s) + 2 > 1850 and len(toks) >= 400:
                break
            seq_t = [cls_id] + [AA_TO_ID[c] for c in s if c in AA_TO_ID]
            seq_p = list(range(len(seq_t)))
            toks.extend(seq_t)
            pos.extend(seq_p)
        toks.append(cls_id)
        pos.append(0)
        encoded_prompts.append((cid, toks, pos))

    # Shuffle globally first, then sort only within local batch windows to minimize padding
    # without sorting short-context clusters ahead of long-context clusters (which skewed pilot Q(L)).
    rng = random.Random(seed)
    cluster_batch = 32
    encoded_prompts = window_sort(
        encoded_prompts,
        key=lambda x: len(x[1]),
        window_size=cluster_batch * 4,
        rng=rng,
    )

    reps_per_cluster = 3
    max_new_tokens = 520
    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()
    accepted_clusters = set()
    if pilot:
        cluster_goal = (
            min(len(encoded_prompts), max(int(target * 1.35), target + 120))
            if target >= 400
            else min(len(encoded_prompts), max(int(target * 1.8), target + 160))
        )
    else:
        cluster_goal = target + 180

    for start in range(0, len(encoded_prompts), cluster_batch):
        chunk = encoded_prompts[start : start + cluster_batch]
        B = len(chunk)
        max_ctx = max(len(x[1]) for x in chunk)

        # Right-align contexts so leading <pad> positions keep zero Mamba state via active_mask
        ctx_ids = torch.full((B, max_ctx), AA_TO_ID["<pad>"], dtype=torch.long, device="cuda")
        ctx_pos = torch.zeros((B, max_ctx), dtype=torch.long, device="cuda")
        ctx_act = torch.zeros((B, max_ctx), dtype=torch.bool, device="cuda")
        for b, (_, t_list, p_list) in enumerate(chunk):
            offset = max_ctx - len(t_list)
            ctx_ids[b, offset:] = torch.tensor(t_list, dtype=torch.long, device="cuda")
            ctx_pos[b, offset:] = torch.tensor(p_list, dtype=torch.long, device="cuda").clamp(0, 2047)
            ctx_act[b, offset:] = True

        conv_states, ssm_states = model.init_states(B, device="cuda")
        with torch.no_grad():
            for t_i in range(max_ctx):
                logits_b = model.step_token(
                    ctx_ids[:, t_i : t_i + 1],
                    ctx_pos[:, t_i : t_i + 1],
                    conv_states,
                    ssm_states,
                    active_mask=ctx_act[:, t_i],
                )

            # Expand each cluster state by reps_per_cluster (32 * 3 = 96 parallel trajectories)
            conv_states = [c.repeat_interleave(reps_per_cluster, dim=0).contiguous() for c in conv_states]
            ssm_states = [s.repeat_interleave(reps_per_cluster, dim=0).contiguous() for s in ssm_states]
            logits = logits_b.repeat_interleave(reps_per_cluster, dim=0)
            B_exp = B * reps_per_cluster

            gen_tokens = []
            finished = torch.zeros(B_exp, dtype=torch.bool, device="cuda")
            cur_pos = torch.ones((B_exp, 1), dtype=torch.long, device="cuda")

            for step in range(1, max_new_tokens + 1):
                next_logits = logits.float() / temp
                mask = torch.full_like(next_logits, float("-inf"))
                mask[:, CANONICAL_IDS] = next_logits[:, CANONICAL_IDS]
                if step >= MIN_LEN:
                    mask[:, cls_id] = next_logits[:, cls_id]
                if top_p < 1.0:
                    next_tok = sample_top_p(mask, top_p=top_p)
                else:
                    probs = torch.softmax(mask, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)
                gen_tokens.append(next_tok)
                finished |= (next_tok.squeeze(-1) == cls_id)
                if finished.all():
                    break
                logits = model.step_token(next_tok, cur_pos.clamp(0, 2047), conv_states, ssm_states)
                cur_pos = cur_pos + 1

        gen_mat = torch.cat(gen_tokens, dim=1).tolist()
        for idx_exp, row in enumerate(gen_mat):
            cid = chunk[idx_exp // reps_per_cluster][0]
            if cls_id not in row:
                continue
            stop_pos = row.index(cls_id)
            chars = [ID_TO_AA[tid] for tid in row[:stop_pos] if ID_TO_AA.get(tid, "") in CANONICAL_AA]
            if len(chars) != stop_pos or not (MIN_LEN <= len(chars) <= MAX_LEN):
                continue
            s = "".join(chars)
            if not is_valid_synthetic_seq(s, max_run=9) or s in seen_seqs:
                continue
            if mem_filter.is_memorized(s):
                continue
            seen_seqs.add(s)
            accepted_clusters.add(cid)
            meta = f"model=ProtMamba-Long-foundation ctx={cid}"
            if pilot:
                meta = f"{meta} T={temp} topp={top_p}"
            candidates.append((tag_header(meta, tag), s))

        print(
            f"[ProtMamba] Distinct clusters with clean <cls> EOS: {len(accepted_clusters)}/{len(encoded_prompts)} "
            f"(candidates={len(candidates)}, {time.time() - t0:.1f}s)"
        )
        if len(accepted_clusters) >= cluster_goal:
            break

    selected = match_target_lengths(candidates, target_lengths, seed=seed + 9, unique_group_key="ctx=")
    save_fasta(out_file, "ProtMamba", selected)
    print(f"[DONE] Saved {len(selected)} ProtMamba sequences ({len({m for m,_ in selected})} distinct clusters) to {out_file}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["protgpt2", "progen2", "rita", "zymctrl", "protmamba"])
    ap.add_argument("--manifest", default=os.path.expanduser("~/plm_gen/inputs_round2/manifest.json"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/plm_gen/sequences_round2"))
    ap.add_argument(
        "--protmamba-bin",
        default=os.path.expanduser("~/plm_gen/inputs/protmamba_weights/ProtMamba-Long-foundation/pytorch_model.bin"),
    )
    ap.add_argument("--progen2-id", default="hugohrban/progen2-large")
    ap.add_argument("--rita-id", default="lightonai/RITA_xl")
    # Pilot overrides (no effect unless --pilot is set)
    ap.add_argument("--pilot", action="store_true", help="Pilot mode: per-cell output/N/tag and dial overrides")
    ap.add_argument("--pilot-out", default=None, help="Output FASTA for this pilot cell")
    ap.add_argument("--pilot-n", type=int, default=200, help="Post-filter sequences per pilot cell")
    ap.add_argument("--pilot-tag", default="", help="Cell id, appended to each header as cell=<tag>")
    ap.add_argument("--protocol", default="base", choices=["base", "primed"])
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--temps", nargs="+", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None, help="0 disables top-k (full distribution)")
    ap.add_argument("--top-p", type=float, default=None, help="<1.0 enables nucleus truncation")
    ap.add_argument("--rep-penalty", type=float, default=None)
    ap.add_argument("--prime-frac", type=float, default=0.15)
    ap.add_argument("--prime-fasta", default=None)
    ap.add_argument("--clusters-json", default=None)
    ap.add_argument("--exclude-ecs", default=None)
    ap.add_argument("--zymctrl-reps-per-ec", type=int, default=3)
    ap.add_argument("--fresh-lengths", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest["_manifest_path"] = args.manifest
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg: Dict = {
        "pilot": args.pilot,
        "pilot_out": args.pilot_out,
        "pilot_n": args.pilot_n,
        "pilot_tag": args.pilot_tag,
        "protocol": args.protocol,
        "prime_frac": args.prime_frac,
        "prime_fasta": args.prime_fasta,
        "progen2_id": args.progen2_id,
        "rita_id": args.rita_id,
        "clusters_json": args.clusters_json,
        "exclude_ecs": args.exclude_ecs,
        "zymctrl_reps_per_ec": args.zymctrl_reps_per_ec,
        "fresh_lengths": args.fresh_lengths,
    }
    if args.temp is not None:
        cfg["temp"] = args.temp
    if args.temps is not None:
        cfg["temps"] = args.temps
    if args.top_k is not None:
        cfg["top_k"] = args.top_k
    if args.top_p is not None:
        cfg["top_p"] = args.top_p
    if args.rep_penalty is not None:
        cfg["rep_penalty"] = args.rep_penalty

    pilot_cfg = cfg if args.pilot else None

    if args.model == "protgpt2":
        run_protgpt2(manifest, out_dir, cfg=pilot_cfg)
    elif args.model == "progen2":
        run_progen2(manifest, out_dir, model_id=args.progen2_id, cfg=pilot_cfg)
    elif args.model == "rita":
        run_rita(manifest, out_dir, model_id=args.rita_id, cfg=pilot_cfg)
    elif args.model == "zymctrl":
        run_zymctrl(manifest, out_dir, cfg=pilot_cfg)
    elif args.model == "protmamba":
        run_protmamba(manifest, out_dir, weights_bin=args.protmamba_bin, cfg=pilot_cfg)


if __name__ == "__main__":
    main()
