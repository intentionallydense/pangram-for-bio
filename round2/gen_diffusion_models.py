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


def run_dplm(manifest: Dict, out_dir: Path, dplm_src: str) -> None:
    import torch

    out_file = out_dir / "DPLM.fasta"
    target = int(manifest["target_count"])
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
    seed = int(manifest["seeds"]["DPLM"])
    torch.manual_seed(seed)
    rng = random.Random(seed)

    mem_filter = MemorizationFilter(manifest.get("ref_memorization_fasta"))
    model_name = "airkingbd/dplm_650m"
    print(f"=== Running DPLM ({model_name}) on {target} continuous i.i.d. Q(L) lengths ===")
    model = DiffusionProteinLanguageModel.from_pretrained(model_name).to(device="cuda", dtype=torch.bfloat16).eval()
    tokenizer = model.tokenizer

    # Ensure variable-length batches mask <pad> strictly inside the ESM backbone
    orig_net_forward = model.net.forward

    def masked_net_forward(input_ids, **kwargs):
        if "attention_mask" not in kwargs or kwargs["attention_mask"] is None:
            kwargs["attention_mask"] = input_ids.ne(model.pad_id)
        return orig_net_forward(input_ids=input_ids, **kwargs)

    model.net.forward = masked_net_forward

    pending: List[int] = sorted(manifest["target_lengths"]["DPLM"])
    accepted: List[Tuple[str, str]] = []
    seen = set()
    batch_size = 32
    wave = 0
    mem_hits = 0

    while pending:
        wave += 1
        pending.sort()
        still_needed: List[int] = []
        for start in range(0, len(pending), batch_size):
            chunk_lens = pending[start : start + batch_size]
            max_L = max(chunk_lens)
            steps = max(150, min(300, max_L))
            init_seqs = ["<mask>" * L for L in chunk_lens]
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
                    temperature=1.0,
                    sampling_strategy="gumbel_argmax",
                    partial_masks=partial_mask,
                    disable_resample=False,
                    resample_ratio=0.25,
                )

            decoded = tokenizer.batch_decode(output_tokens, skip_special_tokens=True)
            for req_L, d in zip(chunk_lens, decoded):
                raw = "".join(d.split())
                if len(raw) != req_L or any(c not in CANONICAL_AA for c in raw):
                    still_needed.append(req_L)
                    continue
                if not is_valid_synthetic_seq(raw, max_run=9, min_entropy=2.85) or raw in seen:
                    still_needed.append(req_L)
                    continue
                if mem_filter.is_memorized(raw):
                    mem_hits += 1
                    still_needed.append(req_L)
                    continue
                seen.add(raw)
                accepted.append((f"model=dplm_650m steps={steps} target_L={req_L}", raw))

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

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "EvoDiff.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[EvoDiff] Already complete at {out_file}")
        return

    sys.path.insert(0, evodiff_repo)
    from evodiff.pretrained import OA_DM_640M

    t0 = time.time()
    seed = int(manifest["seeds"]["EvoDiff"]) + (pilot_seed_offset(tag) if pilot else 0)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    mem_filter = MemorizationFilter(manifest.get("ref_memorization_fasta"))
    print(f"=== Running EvoDiff (oa_dm_640M) protocol={protocol} order={order} T={temp} -> {target} seqs ===")
    model, _, tokenizer, _ = OA_DM_640M()
    model = model.cuda().eval()

    mask_id = tokenizer.mask_id
    pad_id = tokenizer.pad_id
    canonical_tok_ids = [i for i, ch in enumerate(tokenizer.all_aas) if ch in CANONICAL_AA]
    aa_to_tok = {ch: i for i, ch in enumerate(tokenizer.all_aas)}

    accepted: List[Tuple[str, str]] = []
    seen = set()
    batch_size = 16 if pilot else 48  # smaller footprint on the shared Spark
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
                meta = f"model=EvoDiff_oa_dm_640M protocol=scaffold scaffold_frac={scaffold_frac} src={acc} target_L={L_b} T={temp}"
                accepted.append((tag_header(meta, tag), out))
            print(f"[EvoDiff] scaffold accepted {len(accepted)}/{target} (mem={mem_hits}, {time.time() - t0:.1f}s)")
    else:
        # Unconditional on Q(L) draws (production path when not pilot).
        pending: List[int] = sorted(manifest["target_lengths"]["EvoDiff"])
        if pilot:
            pending = pending[:target]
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
                    meta = "model=EvoDiff_oa_dm_640M target_L={}".format(L_b)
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
    }
    if args.pilot and args.model != "evodiff":
        ap.error("--pilot is only wired for --model evodiff in gen_diffusion_models.py")

    if args.model == "dplm":
        run_dplm(manifest, out_dir, args.dplm_src)
    elif args.model == "evodiff":
        run_evodiff(manifest, out_dir, args.evodiff_repo, cfg=cfg if args.pilot else None)


if __name__ == "__main__":
    main()
