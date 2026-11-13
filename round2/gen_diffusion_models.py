#!/usr/bin/env python3
"""Round 2 fixed-length discrete diffusion generators on continuous Q(L) draws.

Models supported via --model:
  - dplm    : airkingbd/dplm_650m (upgraded from 150m; >=150..300 stochastic Gumbel steps)
  - evodiff : EvoDiff oa_dm_640M (upgraded from 38M; vectorized variable-length masked ByteNet)
"""
from __future__ import annotations

import argparse
import json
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
    parse_fasta,
    pilot_seed_offset,
    save_fasta,
    tag_header,
)


def run_dplm(
    manifest: Dict, out_dir: Path, dplm_src: str, cfg: Optional[Dict] = None
) -> None:
    import torch

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    model_name = cfg.get("dplm_id") or "airkingbd/dplm_650m"
    temp = float(cfg.get("temp", 1.0))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "DPLM.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[DPLM] Already complete at {out_file}")
        return

    sys.path.insert(0, dplm_src)
    import transformers.models.esm.modeling_esm as esm_mod
    import byprot.models.dplm.modules.dplm_modeling_esm as dplm_esm

    for k in dir(esm_mod):
        if not k.startswith("_"):
            setattr(dplm_esm, k, getattr(esm_mod, k))
    from byprot.models.dplm.dplm import DiffusionProteinLanguageModel

    t0 = time.time()
    seed = int(manifest["seeds"]["DPLM"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    mem_filter = MemorizationFilter(manifest.get("ref_memorization_fasta"))
    short_tag = model_name.split("/")[-1]
    print(f"=== Running DPLM ({model_name}, T={temp}) on {target} continuous i.i.d. Q(L) lengths ===")
    model = DiffusionProteinLanguageModel.from_pretrained(model_name).to(device="cuda", dtype=torch.bfloat16).eval()
    tokenizer = model.tokenizer

    # Ensure variable-length batches mask <pad> strictly inside the ESM backbone
    orig_net_forward = model.net.forward

    def masked_net_forward(input_ids, **kwargs):
        if "attention_mask" not in kwargs or kwargs["attention_mask"] is None:
            kwargs["attention_mask"] = input_ids.ne(model.pad_id)
        return orig_net_forward(input_ids=input_ids, **kwargs)

    model.net.forward = masked_net_forward

    # Only run DPLM's rejection resample at the final 8 steps (otherwise intermediate steps waste 2x forwards
    # and re-overwrite resampled tokens on the next reparameterized step anyway), and also mask out any
    # homopolymer run >= 7 (ignoring <pad>/<bos>/<eos>) so long DPLM sequences don't get stuck in local repeats.
    orig_forward_decoder = model.forward_decoder
    from byprot.models.dplm.dplm import stochastic_sample_from_categorical, top_k_top_p_filtering

    def custom_resample(_tokens, _scores, ratio=0.25, scale=1.0):
        to_be_resample_idx = []
        resample_input = []
        resample_input_mask = []
        resample_input_scores = []
        special_ids = {model.pad_id, model.bos_id, model.eos_id, model.mask_id}

        for i, seq in enumerate(_tokens):
            seq_list = seq.tolist()
            valid_positions = [j for j, t in enumerate(seq_list) if t not in special_ids]
            vlen = max(1, len(valid_positions))
            most_token_dict: Dict[int, List[int]] = {}
            for j in valid_positions:
                t = seq_list[j]
                most_token_dict.setdefault(t, []).append(j)

            mask = torch.zeros_like(seq).bool()
            needs = False
            for t, pos_list in most_token_dict.items():
                if len(pos_list) > vlen * ratio:
                    mask |= seq.eq(t)
                    needs = True

            # Also break any contiguous homopolymer run >= 7 on valid positions
            run_start = 0
            while run_start < len(valid_positions):
                run_end = run_start + 1
                t0_id = seq_list[valid_positions[run_start]]
                while run_end < len(valid_positions) and seq_list[valid_positions[run_end]] == t0_id:
                    run_end += 1
                if run_end - run_start >= 7:
                    needs = True
                    for r_pos in valid_positions[run_start + 2 : run_end]:
                        mask[r_pos] = True
                run_start = run_end

            if needs:
                to_be_resample_idx.append(i)
                resample_input_scores.append(_scores[i])
                resample_input_mask.append(mask)
                resample_input.append(seq.masked_fill(mask, model.mask_id))

        if to_be_resample_idx:
            resample_input_t = torch.stack(resample_input, dim=0).type_as(_tokens)
            resample_scores_t = torch.stack(resample_input_scores, dim=0).type_as(_scores)
            resample_mask_t = torch.stack(resample_input_mask, dim=0).type_as(_tokens).bool()
            resample_logits = model.net(input_ids=resample_input_t)["logits"]
            if resample_logits.dtype != _scores.dtype:
                resample_logits = resample_logits.type_as(_scores)
            canonical_tok_ids = {tokenizer.convert_tokens_to_ids(c) for c in CANONICAL_AA}
            for tid in range(resample_logits.size(-1)):
                if tid not in canonical_tok_ids:
                    resample_logits[..., tid] = -float("inf")
            resample_logits = top_k_top_p_filtering(resample_logits, top_p=0.95)
            r_tokens, r_scores = stochastic_sample_from_categorical(
                resample_logits, temperature=0.0, noise_scale=scale
            )
            resample_input_t.masked_scatter_(resample_mask_t, r_tokens[resample_mask_t])
            resample_scores_t.masked_scatter_(resample_mask_t, r_scores[resample_mask_t])
            _tokens[to_be_resample_idx] = resample_input_t
            _scores[to_be_resample_idx] = resample_scores_t

    model.resample = custom_resample

    def fast_forward_decoder(prev_decoder_out, **kwargs):
        step = prev_decoder_out.get("step", 0)
        max_step = prev_decoder_out.get("max_step", 100)
        if step < max_step - 8:
            kwargs["disable_resample"] = True
        return orig_forward_decoder(prev_decoder_out, **kwargs)

    model.forward_decoder = fast_forward_decoder

    raw_lengths: List[int] = list(manifest["target_lengths"]["DPLM"])
    if pilot:
        raw_lengths = raw_lengths[:target]
    pending: List[int] = sorted(raw_lengths)
    accepted: List[Tuple[str, str]] = []
    seen = set()
    batch_size = 16 if "3b" in short_tag else 32
    wave = 0
    mem_hits = 0

    while pending:
        wave += 1
        pending.sort()
        still_needed: List[int] = []
        for start in range(0, len(pending), batch_size):
            chunk_lens = pending[start : start + batch_size]
            reps = max(1, batch_size // len(chunk_lens)) if wave >= 2 else 1
            exp_lens = [L for L in chunk_lens for _ in range(reps)]
            steps = 100
            init_seqs = ["<mask>" * L for L in exp_lens]
            batch = tokenizer.batch_encode_plus(
                init_seqs,
                add_special_tokens=True,
                padding="longest",
                return_tensors="pt",
            )
            input_tokens = batch["input_ids"].cuda()
            partial_mask = input_tokens.ne(model.mask_id)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output_tokens = model.generate(
                    input_tokens=input_tokens,
                    tokenizer=tokenizer,
                    max_iter=steps,
                    temperature=temp,
                    sampling_strategy="gumbel_argmax",
                    partial_masks=partial_mask,
                    disable_resample=False,
                    resample_ratio=0.25,
                )
                dummy_scores = torch.zeros_like(output_tokens, dtype=torch.float32)
                for _ in range(3):
                    custom_resample(output_tokens, dummy_scores, ratio=0.25, scale=1.0)

            decoded = tokenizer.batch_decode(output_tokens, skip_special_tokens=True)
            for idx_c, req_L in enumerate(chunk_lens):
                group_dec = decoded[idx_c * reps : (idx_c + 1) * reps]
                matched = False
                for d in group_dec:
                    raw = "".join(d.split())
                    if len(raw) != req_L or any(c not in CANONICAL_AA for c in raw):
                        continue
                    if not is_valid_synthetic_seq(raw, max_run=9, min_entropy=2.85) or raw in seen:
                        continue
                    if mem_filter.is_memorized(raw):
                        mem_hits += 1
                        continue
                    seen.add(raw)
                    meta = f"model={short_tag} steps={steps} target_L={req_L}"
                    if pilot:
                        meta = f"{meta} T={temp}"
                    accepted.append((tag_header(meta, tag), raw))
                    matched = True
                    break
                if not matched:
                    still_needed.append(req_L)

            print(
                f"[DPLM] Wave {wave}: accepted {len(accepted)}/{target} "
                f"(memorized_filtered={mem_hits}, elapsed={time.time() - t0:.1f}s)"
            )
        pending = still_needed

    rng.shuffle(accepted)
    save_fasta(out_file, "DPLM", accepted[:target])
    print(f"[DONE] Saved {target} DPLM sequences to {out_file} in {time.time() - t0:.1f}s")


def _evodiff_fill_batch(
    model, sample, input_mask, chunk_lens, fixed_pos, canonical_tok_ids, temp, order, rng
):
    """Fill every masked (non-fixed) position of each sequence in the batch, in-place.

    order: 'random' | 'lr' (static, one shared schedule) or 'entropy' (dynamic, per-step
    lowest-entropy-first). temp scales logits before softmax. Positions in fixed_pos[b] keep
    their (scaffold) tokens and are never overwritten.
    """
    import torch

    B, max_L = sample.shape
    timestep = torch.zeros(B, dtype=torch.long, device=sample.device)

    to_fill: List[List[int]] = []
    for b, L_b in enumerate(chunk_lens):
        masked = [p for p in range(L_b) if p not in fixed_pos[b]]
        if order == "random":
            rng.shuffle(masked)
        to_fill.append(masked)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if order in ("random", "lr"):
            max_steps = max((len(m) for m in to_fill), default=0)
            for step in range(max_steps):
                active_b = [b for b in range(B) if step < len(to_fill[b])]
                if not active_b:
                    break
                pred = model(sample, timestep, input_mask=input_mask)
                b_idx = torch.tensor(active_b, dtype=torch.long, device=sample.device)
                pos_idx = torch.tensor([to_fill[b][step] for b in active_b], dtype=torch.long, device=sample.device)
                step_logits = pred[b_idx, pos_idx, :].float()
                masked_logits = torch.full_like(step_logits, float("-inf"))
                masked_logits[:, canonical_tok_ids] = step_logits[:, canonical_tok_ids]
                probs = torch.softmax(masked_logits / temp, dim=-1)
                chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
                sample[b_idx, pos_idx] = chosen
        else:  # entropy: lowest-entropy masked position first, per sequence
            remaining = [set(m) for m in to_fill]
            total_steps = max((len(m) for m in to_fill), default=0)
            for _ in range(total_steps):
                active_b = [b for b in range(B) if remaining[b]]
                if not active_b:
                    break
                pred = model(sample, timestep, input_mask=input_mask)
                for b in active_b:
                    rem = sorted(remaining[b])
                    sub = pred[b, rem, :].float()
                    ml = torch.full_like(sub, float("-inf"))
                    ml[:, canonical_tok_ids] = sub[:, canonical_tok_ids]
                    p = torch.softmax(ml / temp, dim=-1)
                    ent = -(p * torch.log(p + 1e-9)).sum(-1)
                    j = int(torch.argmin(ent).item())
                    pos = rem[j]
                    chosen = int(torch.multinomial(p[j], num_samples=1).item())
                    sample[b, pos] = chosen
                    remaining[b].discard(pos)
    return sample


def run_evodiff(manifest: Dict, out_dir: Path, evodiff_repo: str, cfg: Optional[Dict] = None) -> None:
    import torch

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    temp = float(cfg.get("temp", 1.0))
    order = cfg.get("decode_order", "random")
    protocol = cfg.get("protocol", "base")
    scaffold_frac = float(cfg.get("scaffold_frac", 0.3))
    evodiff_size = cfg.get("evodiff_size", "640M")

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "EvoDiff.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[EvoDiff] Already complete at {out_file}")
        return

    sys.path.insert(0, evodiff_repo)
    from evodiff.pretrained import OA_DM_38M, OA_DM_640M

    t0 = time.time()
    seed = int(manifest["seeds"]["EvoDiff"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    mem_filter = MemorizationFilter(manifest.get("ref_memorization_fasta"))
    model_label = f"oa_dm_{evodiff_size}"
    print(f"=== Running EvoDiff ({model_label}) protocol={protocol} order={order} T={temp} -> {target} seqs ===")
    model, _, tokenizer, _ = OA_DM_38M() if evodiff_size == "38M" else OA_DM_640M()
    model = model.cuda().eval()

    mask_id = tokenizer.mask_id
    pad_id = tokenizer.pad_id
    canonical_tok_ids = [i for i, ch in enumerate(tokenizer.all_aas) if ch in CANONICAL_AA]
    aa_to_tok = {ch: i for i, ch in enumerate(tokenizer.all_aas)}

    accepted: List[Tuple[str, str]] = []
    seen = set()
    batch_size = 48
    mem_hits = 0

    if protocol == "scaffold":
        # Scaffold: fix scaffold_frac of positions to a natural donor, generate the rest.
        nat_path = cfg.get("scaffold_fasta") or manifest.get("natural_disjoint_fasta")
        donors = [
            (h.split()[0], s)
            for h, s in parse_fasta(nat_path)
            if MIN_LEN <= len(s) <= MAX_LEN and all(c in CANONICAL_AA for c in s)
        ]
        rng.shuffle(donors)
        di = 0
        while len(accepted) < target and di < len(donors):
            chunk = donors[di : di + batch_size]
            di += batch_size
            B = len(chunk)
            chunk_lens = [len(s) for _, s in chunk]
            max_L = max(chunk_lens)
            sample = torch.full((B, max_L), pad_id, dtype=torch.long, device="cuda")
            input_mask = torch.zeros((B, max_L, 1), dtype=torch.float32, device="cuda")
            fixed_pos: List[set] = []
            donor_meta: List[Tuple[str, set]] = []
            for b, (acc, s) in enumerate(chunk):
                L_b = len(s)
                input_mask[b, :L_b, 0] = 1.0
                k = max(1, int(round(scaffold_frac * L_b)))
                fixed = set(rng.sample(range(L_b), k))
                for p in range(L_b):
                    if p in fixed:
                        sample[b, p] = aa_to_tok[s[p]]
                    else:
                        sample[b, p] = mask_id
                fixed_pos.append(fixed)
                donor_meta.append((acc, fixed))

            _evodiff_fill_batch(model, sample, input_mask, chunk_lens, fixed_pos, canonical_tok_ids, temp, order, rng)

            for b, (acc, s) in enumerate(chunk):
                L_b = len(s)
                out = tokenizer.untokenize(sample[b, :L_b]).upper()
                if len(out) != L_b or any(c not in CANONICAL_AA for c in out):
                    continue
                if not is_valid_synthetic_seq(out, max_run=9, min_entropy=2.85) or out in seen:
                    continue
                gen_only = "".join(out[p] for p in range(L_b) if p not in donor_meta[b][1])
                if len(gen_only) >= 40 and mem_filter.is_memorized(gen_only):
                    mem_hits += 1
                    continue
                seen.add(out)
                meta = f"model=EvoDiff_{model_label} protocol=scaffold scaffold_frac={scaffold_frac} src={acc} target_L={L_b} T={temp}"
                accepted.append((tag_header(meta, tag), out))
            print(f"[EvoDiff] scaffold accepted {len(accepted)}/{target} (mem={mem_hits}, {time.time() - t0:.1f}s)")
    else:
        # Unconditional on Q(L) draws: slice BEFORE sorting so pilot gets i.i.d. Q(L), not shortest 200!
        raw_lengths: List[int] = list(manifest["target_lengths"]["EvoDiff"])
        if pilot:
            raw_lengths = raw_lengths[:target]
        pending = sorted(raw_lengths)
        while pending and len(accepted) < target:
            pending.sort()
            still_needed: List[int] = []
            for start in range(0, len(pending), batch_size):
                chunk_lens = pending[start : start + batch_size]
                B = len(chunk_lens)
                max_L = max(chunk_lens)
                sample = torch.full((B, max_L), pad_id, dtype=torch.long, device="cuda")
                input_mask = torch.zeros((B, max_L, 1), dtype=torch.float32, device="cuda")
                for b, L_b in enumerate(chunk_lens):
                    sample[b, :L_b] = mask_id
                    input_mask[b, :L_b, 0] = 1.0
                fixed_pos = [set() for _ in chunk_lens]

                _evodiff_fill_batch(model, sample, input_mask, chunk_lens, fixed_pos, canonical_tok_ids, temp, order, rng)

                for b, L_b in enumerate(chunk_lens):
                    s = tokenizer.untokenize(sample[b, :L_b]).upper()
                    if len(s) != L_b or any(c not in CANONICAL_AA for c in s):
                        still_needed.append(L_b)
                        continue
                    if not is_valid_synthetic_seq(s, max_run=9, min_entropy=2.85) or s in seen:
                        still_needed.append(L_b)
                        continue
                    if mem_filter.is_memorized(s):
                        mem_hits += 1
                        still_needed.append(L_b)
                        continue
                    seen.add(s)
                    meta = f"model=EvoDiff_{model_label} target_L={L_b}"
                    if pilot:
                        meta = f"{meta} order={order} T={temp}"
                    accepted.append((tag_header(meta, tag), s))
                print(
                    f"[EvoDiff] accepted {len(accepted)}/{target} "
                    f"(memorized_filtered={mem_hits}, elapsed={time.time() - t0:.1f}s)"
                )
            pending = still_needed

    rng.shuffle(accepted)
    save_fasta(out_file, "EvoDiff", accepted[:target])
    print(f"[DONE] Saved {len(accepted[:target])} EvoDiff sequences to {out_file} in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dplm", "evodiff"])
    ap.add_argument("--manifest", default=os.path.expanduser("~/plm_gen/inputs_round2/manifest.json"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/plm_gen/sequences_round2"))
    ap.add_argument("--dplm-src", default=os.path.expanduser("~/plm_gen/repos/dplm/src"))
    ap.add_argument("--evodiff-repo", default=os.path.expanduser("~/plm_gen/repos/evodiff"))
    ap.add_argument("--dplm-id", default="airkingbd/dplm_650m")
    ap.add_argument("--evodiff-size", default="640M", choices=["38M", "640M"])
    # Pilot overrides (no effect unless --pilot is set)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pilot-out", default=None)
    ap.add_argument("--pilot-n", type=int, default=200)
    ap.add_argument("--pilot-tag", default="")
    ap.add_argument("--protocol", default="base", choices=["base", "scaffold"])
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--decode-order", default="random", choices=["random", "lr", "entropy"])
    ap.add_argument("--scaffold-frac", type=float, default=0.3)
    ap.add_argument("--scaffold-fasta", default=None)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        "pilot": args.pilot,
        "pilot_out": args.pilot_out,
        "pilot_n": args.pilot_n,
        "pilot_tag": args.pilot_tag,
        "protocol": args.protocol,
        "temp": args.temp,
        "decode_order": args.decode_order,
        "scaffold_frac": args.scaffold_frac,
        "scaffold_fasta": args.scaffold_fasta,
        "dplm_id": args.dplm_id,
        "evodiff_size": args.evodiff_size,
    }
    pilot_cfg = cfg if args.pilot else None

    if args.model == "dplm":
        run_dplm(manifest, out_dir, args.dplm_src, cfg=pilot_cfg)
    elif args.model == "evodiff":
        run_evodiff(manifest, out_dir, args.evodiff_repo, cfg=pilot_cfg)


if __name__ == "__main__":
    main()
