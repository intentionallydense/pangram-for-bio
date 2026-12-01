#!/usr/bin/env python3
"""Round 2 structure-conditioned sequence generators (1 sequence per disjoint AFDB monomer).

Models supported via --model:
  - saprot  : SaProt_650M_AF2_inverse_folding (Foldseek 3Di conditioned)
  - mpnn    : ProteinMPNN v_48_020 (single-chain monomer coordinates)
  - esm_if1 : esm_if1_gvp4_t16_142M_UR50 (batched GVP-Transformer inverse folding)
  - esm3    : esm3_sm_open_v1 (structure-track conditioned cosine iterative unmasking)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CANONICAL_AA,
    is_valid_synthetic_seq,
    match_target_lengths,
    pilot_seed_offset,
    resolve_input_path,
    resolve_or_fetch_afdb_pdb,
    sample_target_lengths,
    save_fasta,
    tag_header,
    window_sort,
)


def run_saprot(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from transformers import EsmForMaskedLM, EsmTokenizer

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    iters = int(cfg.get("saprot_iters", 3))
    temps = cfg.get("temps") or [0.3, 0.5, 0.8]

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "Saprot.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[Saprot] Already complete at {out_file}")
        return

    t0 = time.time()
    base_seed = int(manifest["seeds"]["Saprot"]) + (pilot_seed_offset(tag) if pilot else 0)
    rng = random.Random(base_seed)
    pool = list(manifest["afdb_pools"]["Saprot"])
    if pilot:
        pool = pool[: max(target * 3, 600)]
    target_lengths = list(manifest["target_lengths"]["Saprot"])
    if pilot:
        target_lengths = target_lengths[:target]

    model_name = "westlake-repl/SaProt_650M_AF2_inverse_folding"
    print(f"=== Running SaProt ({model_name}) protocol={protocol} temps={temps} on {len(pool)} monomers ===")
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

    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()

    for idx, entry in enumerate(pool):
        if len(candidates) >= (target + 40 if pilot else target + 10**9):
            break
        acc = entry["acc"]
        native_seq = entry["native_seq"]
        struc_seq = entry["struc_3di"]
        L = len(struc_seq)
        chosen_temp = rng.choice(temps)

        if protocol == "iter":
            # Iterative mask-predict (Gibbs): seed from all-masked, then re-sample a random
            # half of positions for (iters-1) rounds for a more self-consistent sequence.
            logits = predict_logits("".join(f"#{s}" for s in struc_seq))
            probs = torch.softmax(logits / chosen_temp, dim=-1)
            row = torch.multinomial(probs, 1).squeeze(-1).tolist()
            cur_aa = [id_to_tok[t][0] for t in row]
            for _ in range(max(0, iters - 1)):
                remask = set(rng.sample(range(L), max(1, L // 2)))
                sa_seq = "".join(
                    (f"#{struc_seq[p]}" if p in remask else f"{cur_aa[p]}{struc_seq[p]}") for p in range(L)
                )
                logits = predict_logits(sa_seq)
                probs = torch.softmax(logits / chosen_temp, dim=-1)
                row = torch.multinomial(probs, 1).squeeze(-1).tolist()
                for p in remask:
                    cur_aa[p] = id_to_tok[row[p]][0]
            pred_aa = "".join(cur_aa)
            if any(c not in CANONICAL_AA for c in pred_aa) or len(pred_aa) != L or pred_aa in seen_seqs:
                continue
            rec = sum(a == b for a, b in zip(pred_aa, native_seq)) / L
            if rec >= 0.90 or not is_valid_synthetic_seq(pred_aa):
                continue
            seen_seqs.add(pred_aa)
            meta = f"model=SaProt_650M_AF2_IF pdb=AF-{acc} chain=AF-{acc}_A protocol=iter iters={iters} T={chosen_temp} rec={rec:.2f}"
            candidates.append((tag_header(meta, tag), pred_aa))
        else:
            logits = predict_logits("".join(f"#{s}" for s in struc_seq))
            probs = torch.softmax(logits / chosen_temp, dim=-1)
            draws = torch.multinomial(probs, 6, replacement=True).permute(1, 0).tolist()
            for row in draws:
                pred_tokens = tok.convert_ids_to_tokens(row)
                pred_aa = "".join(t[0] for t in pred_tokens if t[0] in CANONICAL_AA)
                if len(pred_aa) != L or pred_aa in seen_seqs:
                    continue
                rec = sum(a == b for a, b in zip(pred_aa, native_seq)) / L
                if rec >= 0.90 or not is_valid_synthetic_seq(pred_aa):
                    continue
                seen_seqs.add(pred_aa)
                meta = f"model=SaProt_650M_AF2_IF pdb=AF-{acc} chain=AF-{acc}_A T={chosen_temp} rec={rec:.2f}"
                candidates.append((tag_header(meta, tag), pred_aa))
                break

        if (idx + 1) % 200 == 0:
            print(f"[Saprot] Processed {idx + 1}/{len(pool)} templates -> {len(candidates)} valid ({time.time() - t0:.1f}s)")

    selected = match_target_lengths(
        candidates, target_lengths, seed=base_seed + 9, unique_group_key="pdb="
    )
    save_fasta(out_file, "Saprot", selected)
    print(f"[DONE] Saved {len(selected)} SaProt sequences to {out_file} in {time.time() - t0:.1f}s")


def run_mpnn(manifest: Dict, out_dir: Path, mpnn_repo: str, cfg: Optional[Dict] = None) -> None:
    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    variant = cfg.get("mpnn_variant", "v_48_020")
    bb_noise = float(cfg.get("mpnn_bb_noise", 0.0))
    sampling_temp = cfg.get("mpnn_sampling_temp", "0.2 0.3 0.4")
    partial_frac = float(cfg.get("partial_frac", 0.5))

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ProteinMPNN.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ProteinMPNN] Already complete at {out_file}")
        return

    t0 = time.time()
    base_seed = int(manifest["seeds"]["ProteinMPNN"]) + (pilot_seed_offset(tag) if pilot else 0)
    rng = random.Random(base_seed)
    pool = list(manifest["afdb_pools"]["ProteinMPNN"])
    if pilot:
        pool = pool[: max(target * 3, 600)]
    target_lengths = list(manifest["target_lengths"]["ProteinMPNN"])
    if pilot:
        target_lengths = target_lengths[:target]
    expected_len_by_acc = {e["acc"]: int(e["length"]) for e in pool}

    src_pdb_dir = Path(pool[0]["pdb_path"]).parent
    tag_suffix = tag or "round2"
    work_dir = src_pdb_dir.parent.parent / f"mpnn_work_{tag_suffix}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    # In pilot mode, parse only the sliced subset of PDBs (copy them into a work subdir).
    if pilot:
        pdb_dir = work_dir / "pdbs"
        pdb_dir.mkdir()
        for e in pool:
            p = Path(e["pdb_path"])
            if p.exists():
                shutil.copy(p, pdb_dir / p.name)
    else:
        pdb_dir = src_pdb_dir

    py_bin = sys.executable
    jsonl_path = work_dir / "parsed_pdbs.jsonl"
    print(f"=== Running ProteinMPNN ({variant}) protocol={protocol} temps='{sampling_temp}' bb_noise={bb_noise} on {len(pool)} monomers ===")
    subprocess.run(
        [
            py_bin,
            os.path.join(mpnn_repo, "helper_scripts/parse_multiple_chains.py"),
            f"--input_path={pdb_dir}",
            f"--output_path={jsonl_path}",
        ],
        check=True,
    )

    mpnn_cmd = [
        py_bin,
        os.path.join(mpnn_repo, "protein_mpnn_run.py"),
        "--jsonl_path", str(jsonl_path),
        "--out_folder", str(work_dir),
        "--model_name", variant,
        "--num_seq_per_target", "4",
        "--sampling_temp", sampling_temp,
        "--backbone_noise", str(bb_noise),
        "--seed", str(base_seed),
        "--batch_size", "2",
    ]

    # Tier-2 partial redesign: fix `partial_frac` of native positions, redesign the rest.
    if protocol == "partial":
        fixed_dict: Dict[str, Dict[str, list]] = {}
        import json as _json
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                e = _json.loads(line)
                name = e["name"]
                seq_key = next((k for k in e if k.startswith("seq_chain_")), None)
                if seq_key is None:
                    continue
                chain = seq_key.replace("seq_chain_", "")
                L = len(e[seq_key])
                k = max(1, int(round(partial_frac * L)))
                fixed = sorted(rng.sample(range(1, L + 1), k))  # 1-indexed positions kept native
                fixed_dict[name] = {chain: fixed}
        fixed_path = work_dir / "fixed_positions.jsonl"
        with open(fixed_path, "w", encoding="utf-8") as fh:
            fh.write(_json.dumps(fixed_dict))
        mpnn_cmd += ["--fixed_positions_jsonl", str(fixed_path)]

    subprocess.run(mpnn_cmd, check=True)

    rec_ceiling = 1.01 if protocol == "partial" else 0.90  # partial deliberately walks the identity axis
    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()

    for fa_file in sorted(glob.glob(str(work_dir / "seqs" / "*.fa"))):
        acc = os.path.basename(fa_file).replace(".fa", "")
        if acc not in expected_len_by_acc:
            continue
        exp_L = expected_len_by_acc[acc]
        lines = [l.strip() for l in open(fa_file, encoding="utf-8") if l.strip()]
        per_target_designs: List[Tuple[str, str]] = []
        for i in range(2, len(lines) - 1, 2):
            hdr = lines[i][1:]
            raw_seq = lines[i + 1]
            if "/" in raw_seq or len(raw_seq) != exp_L:
                continue
            if not is_valid_synthetic_seq(raw_seq):
                continue
            m_t = re.search(r"T=([0-9.]+)", hdr)
            m_sc = re.search(r"score=([0-9.]+)", hdr)
            m_rec = re.search(r"seq_recovery=([0-9.]+)", hdr)
            t_val = m_t.group(1) if m_t else "0.2"
            sc_val = m_sc.group(1) if m_sc else "0.0"
            rec_val = float(m_rec.group(1)) if m_rec else 0.0
            if rec_val >= rec_ceiling:
                continue
            meta = f"model=ProteinMPNN_{variant} pdb=AF-{acc} T={t_val} score={sc_val} seq_recovery={rec_val:.2f} bb_noise={bb_noise}"
            if protocol == "partial":
                meta += f" protocol=partial partial_frac={partial_frac}"
            per_target_designs.append((meta, raw_seq))

        if per_target_designs:
            rng.shuffle(per_target_designs)
            for meta, s in per_target_designs:
                if s not in seen_seqs:
                    seen_seqs.add(s)
                    candidates.append((tag_header(meta, tag), s))
                    break

    shutil.rmtree(work_dir, ignore_errors=True)
    selected = match_target_lengths(
        candidates, target_lengths, seed=base_seed + 9, unique_group_key="pdb="
    )
    save_fasta(out_file, "ProteinMPNN", selected)
    print(f"[DONE] Saved {len(selected)} ProteinMPNN sequences to {out_file} in {time.time() - t0:.1f}s")


def run_esm_if1(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import esm
    import esm.inverse_folding
    import torch
    import torch.nn.functional as F
    from esm.inverse_folding.util import CoordBatchConverter

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    partial_frac = float(cfg.get("partial_frac", 0.5))
    temps = cfg.get("temps") or [0.3, 0.5, 0.7]

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ESM-IF1.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ESM-IF1] Already complete at {out_file}")
        return

    t0 = time.time()
    m_path = manifest.get("_manifest_path")
    base_seed = int(manifest["seeds"]["ESM-IF1"]) + (pilot_seed_offset(tag) if pilot else 0)
    rng = random.Random(base_seed)
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)
    if cfg.get("afdb_json"):
        afdb_path = resolve_input_path(cfg["afdb_json"], m_path)
        if afdb_path is None or not Path(afdb_path).exists():
            raise FileNotFoundError(f"--afdb-json file not found: {cfg['afdb_json']}")
        pool = json.loads(Path(afdb_path).read_text(encoding="utf-8"))
        rng.shuffle(pool)
    else:
        pool = list(manifest["afdb_pools"]["ESM-IF1"])
    if pilot:
        pool = pool[: max(target * 3, 600)]
    if pilot and (cfg.get("fresh_lengths") or str(tag).startswith(("w5_", "w55_"))):
        pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
        target_lengths = sample_target_lengths(pmf, target, seed=base_seed + 31)
    else:
        target_lengths = list(manifest["target_lengths"]["ESM-IF1"])
        if pilot:
            if target <= len(target_lengths):
                target_lengths = target_lengths[:target]
            else:
                pmf = {int(k): float(v) for k, v in manifest["q_length_pmf"].items()}
                target_lengths = target_lengths + sample_target_lengths(pmf, target - len(target_lengths), seed=base_seed + 17)

    print(f"=== Running ESM-IF1 (esm_if1_gvp4_t16_142M_UR50) protocol={protocol} temps={temps} on {len(pool)} monomers ===")
    model, _ = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.cuda().eval()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(lambda e: resolve_or_fetch_afdb_pdb(e, m_path, "ESM-IF1"), pool))
    loaded = []
    load_errors = 0
    for entry in pool:
        pdb_p = None
        try:
            pdb_p = resolve_or_fetch_afdb_pdb(entry, m_path, "ESM-IF1")
            if pdb_p is None:
                continue
            struct = esm.inverse_folding.util.load_structure(str(pdb_p))
            coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(struct)
            if len(coords) == int(entry["length"]):
                loaded.append((entry["acc"], coords, native_seq))
        except Exception as exc:
            load_errors += 1
            if load_errors <= 3:
                print(
                    f"[ESM-IF1] WARN failed loading acc={entry.get('acc')} pdb={pdb_p or entry.get('pdb_path')}: {exc}",
                    file=sys.stderr,
                )
            continue
    if pool and len(loaded) == 0:
        raise RuntimeError("ESM-IF1 loaded 0 valid structures")
    loaded = window_sort(loaded, key=lambda x: len(x[1]), window_size=64, rng=rng)
    print(f"[ESM-IF1] Loaded {len(loaded)} clean coordinate tensors.")

    dictionary = model.decoder.dictionary
    batch_converter = CoordBatchConverter(dictionary)
    mask_idx = dictionary.get_idx("<mask>")
    cath_idx = dictionary.get_idx("<cath>")
    valid_ids = [dictionary.get_idx(c) for c in CANONICAL_AA if c in dictionary.tok_to_idx]
    rec_ceiling = 1.01 if protocol == "partial" else 0.90  # partial deliberately walks the identity axis

    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()
    accepted_accs = set()
    batch_size = 16
    pilot_cap = max(int(target * 1.8), target + 140)

    for start in range(0, len(loaded), batch_size):
        if pilot and len(candidates) >= pilot_cap:
            break
        chunk = loaded[start : start + batch_size]
        B = len(chunk)
        max_L = max(len(c[1]) for c in chunk)
        batch_temps = torch.tensor([rng.choice(temps) for _ in range(B)], device="cuda", dtype=torch.float32)

        # Tier-2 partial: per-acc fixed residue set (teacher-forced to native during decode).
        force_tok = torch.full((B, max_L), -1, dtype=torch.long, device="cuda")
        if protocol == "partial":
            for b, (acc, coords, native_seq) in enumerate(chunk):
                L_b = len(coords)
                k = max(1, int(round(partial_frac * L_b)))
                fixed = rng.sample(range(L_b), k)
                for r in fixed:
                    if native_seq[r] in dictionary.tok_to_idx:
                        force_tok[b, r] = dictionary.get_idx(native_seq[r])

        batch_coords, confidence, _, _, padding_mask = batch_converter(
            [(c[1], None, None) for c in chunk], device="cuda"
        )

        for attempt in range(4):
            sampled_tokens = torch.full((B, 1 + max_L), mask_idx, dtype=torch.long, device="cuda")
            sampled_tokens[:, 0] = cath_idx
            incremental_state: Dict = {}
            with torch.no_grad():
                encoder_out = model.encoder(batch_coords, padding_mask, confidence)
                for i in range(1, max_L + 1):
                    logits, _ = model.decoder(
                        sampled_tokens[:, :i],
                        encoder_out,
                        incremental_state=incremental_state,
                    )
                    step_logits = logits[:, :, -1].float()
                    step_logits = step_logits / batch_temps.unsqueeze(-1)
                    mask = torch.full_like(step_logits, float("-inf"))
                    mask[:, valid_ids] = step_logits[:, valid_ids]
                    probs = F.softmax(mask, dim=-1)
                    nxt = torch.multinomial(probs, 1).squeeze(-1)
                    # Teacher-force fixed native positions (residue index i-1)
                    forced = force_tok[:, i - 1]
                    nxt = torch.where(forced >= 0, forced, nxt)
                    sampled_tokens[:, i] = nxt

            rows = sampled_tokens[:, 1:].tolist()
            need_retry = False
            for idx_b, (acc, coords, native_seq) in enumerate(chunk):
                if acc in accepted_accs:
                    continue
                L_b = len(coords)
                seq_str = "".join(dictionary.get_tok(tid) for tid in rows[idx_b][:L_b])
                rec = sum(a == b for a, b in zip(seq_str, native_seq)) / L_b
                if len(seq_str) == L_b and rec < rec_ceiling and is_valid_synthetic_seq(seq_str) and seq_str not in seen_seqs:
                    seen_seqs.add(seq_str)
                    accepted_accs.add(acc)
                    t_used = float(batch_temps[idx_b].item())
                    meta = f"model=esm_if1_142M pdb=AF-{acc} T={t_used:.1f} rec={rec:.2f}"
                    if protocol == "partial":
                        meta += f" protocol=partial partial_frac={partial_frac}"
                    candidates.append((tag_header(meta, tag), seq_str))
                else:
                    need_retry = True
            if not need_retry:
                break

        if (start // batch_size + 1) % 10 == 0 or start + batch_size >= len(loaded):
            print(f"[ESM-IF1] Progress: {len(candidates)}/{len(loaded)} designs ({time.time() - t0:.1f}s)")

    selected = match_target_lengths(
        candidates, target_lengths, seed=base_seed + 9, unique_group_key="pdb="
    )
    save_fasta(out_file, "ESM-IF1", selected)
    print(f"[DONE] Saved {len(selected)} ESM-IF1 sequences to {out_file} in {time.time() - t0:.1f}s")


def run_esm3(manifest: Dict, out_dir: Path, cfg: Optional[Dict] = None) -> None:
    import torch
    from esm.models.esm3 import ESM3
    from esm.sdk.api import ESMProtein, GenerationConfig

    cfg = cfg or {}
    pilot = bool(cfg.get("pilot"))
    tag = cfg.get("pilot_tag", "")
    protocol = cfg.get("protocol", "base")
    esm3_steps = int(cfg.get("esm3_steps", 0))  # 0 -> min(L,64); else min(L,esm3_steps)
    temps = cfg.get("temps") or [0.5, 0.7, 0.8]

    out_file = Path(cfg["pilot_out"]) if pilot else out_dir / "ESM-3_Open.fasta"
    target = int(cfg.get("pilot_n", 200)) if pilot else int(manifest["target_count"])
    if out_file.exists() and sum(1 for l in open(out_file) if l.startswith(">")) >= target:
        print(f"[ESM-3_Open] Already complete at {out_file}")
        return

    t0 = time.time()
    base_seed = int(manifest["seeds"]["ESM-3_Open"]) + (pilot_seed_offset(tag) if pilot else 0)
    rng = random.Random(base_seed)
    pool = list(manifest["afdb_pools"]["ESM-3_Open"])
    if pilot:
        pool = pool[: max(target * 3, 600)]
    target_lengths = list(manifest["target_lengths"]["ESM-3_Open"])
    if pilot:
        target_lengths = target_lengths[:target]

    print(f"=== Running ESM-3 Open (esm3_sm_open_v1) protocol={protocol} temps={temps} steps_override={esm3_steps} on {len(pool)} monomers ===")
    model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda").eval()

    m_path = manifest.get("_manifest_path")
    loaded = []
    for entry in pool:
        try:
            pdb_p = resolve_or_fetch_afdb_pdb(entry, m_path, "ESM-3_Open")
            if pdb_p is None:
                continue
            prot = ESMProtein.from_pdb(str(pdb_p))
            wt = prot.sequence or entry["native_seq"]
            if len(wt) == int(entry["length"]) and prot.coordinates is not None:
                loaded.append((entry["acc"], prot.coordinates, wt))
        except Exception:
            continue
    loaded = window_sort(loaded, key=lambda x: len(x[2]), window_size=64, rng=rng)
    print(f"[ESM-3_Open] Loaded {len(loaded)} structure prompts.")

    def ss_for(coords, L):
        """Derive an SS8 track from the backbone via ESM-3 itself (Tier-2 richer conditioning)."""
        try:
            p = ESMProtein(coordinates=coords)
            out = model.generate(
                p, GenerationConfig(track="secondary_structure", num_steps=1, temperature=0.0)
            )
            return getattr(out, "secondary_structure", None)
        except Exception:
            return None

    candidates: List[Tuple[str, str]] = []
    seen_seqs = set()
    accepted_accs: set = set()
    batch_size = 16
    pilot_cap = max(int(target * 1.8), target + 140)

    for pass_num in range(3):
        remaining = [(acc, coords, wt) for acc, coords, wt in loaded if acc not in accepted_accs]
        if not remaining or (pilot and len(candidates) >= pilot_cap):
            break
        pass_temps = temps if pass_num == 0 else ([0.9, 1.0, 1.1] if not pilot else temps)
        print(f"[ESM-3_Open] Pass {pass_num+1}: {len(remaining)} targets, temps={pass_temps}")

        for start in range(0, len(remaining), batch_size):
            chunk = remaining[start : start + batch_size]
            prompts, configs, meta_info = [], [], []
            for acc, coords, wt in chunk:
                L = len(wt)
                steps = min(L, esm3_steps) if esm3_steps > 0 else min(L, 64)
                temp = rng.choice(pass_temps)
                if protocol == "condtrack":
                    ss = ss_for(coords, L)
                    prompts.append(ESMProtein(coordinates=coords, secondary_structure=ss, sequence="_" * L))
                else:
                    prompts.append(ESMProtein(coordinates=coords, sequence="_" * L))
                configs.append(GenerationConfig(track="sequence", num_steps=steps, temperature=temp, schedule="cosine"))
                meta_info.append((acc, L, steps, temp, wt))

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs = model.batch_generate(prompts, configs)

            for out_p, (acc, L, steps, temp, wt) in zip(outs, meta_info):
                s = (getattr(out_p, "sequence", "") or "").upper()
                if len(s) != L or any(c not in CANONICAL_AA for c in s):
                    continue
                rec = sum(a == b for a, b in zip(s, wt)) / L
                if rec >= 0.90 or not is_valid_synthetic_seq(s) or s in seen_seqs:
                    continue
                seen_seqs.add(s)
                accepted_accs.add(acc)
                meta = f"model=esm3_sm_open_v1 pdb=AF-{acc} steps={steps} T={temp} rec={rec:.2f} target_L={L}"
                if protocol == "condtrack":
                    meta += " protocol=condtrack tracks=structure+ss8"
                candidates.append((tag_header(meta, tag), s))

            if (start // batch_size + 1) % 8 == 0 or start + batch_size >= len(remaining):
                print(f"[ESM-3_Open] Progress: {len(candidates)}/{len(loaded)} valid designs ({time.time() - t0:.1f}s)")
            if pilot and len(candidates) >= pilot_cap:
                break

    selected = match_target_lengths(
        candidates, target_lengths, seed=base_seed + 9, unique_group_key="pdb="
    )
    save_fasta(out_file, "ESM-3_Open", selected)
    print(f"[DONE] Saved {len(selected)} ESM-3_Open sequences to {out_file} in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["saprot", "mpnn", "esm_if1", "esm3"])
    ap.add_argument("--manifest", default=os.path.expanduser("~/plm_gen/inputs_round2/manifest.json"))
    ap.add_argument("--out-dir", default=os.path.expanduser("~/plm_gen/sequences_round2"))
    ap.add_argument("--mpnn-repo", default=os.path.expanduser("~/plm_gen/repos/ProteinMPNN"))
    # Pilot overrides (no effect unless --pilot is set)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--pilot-out", default=None)
    ap.add_argument("--pilot-n", type=int, default=200)
    ap.add_argument("--pilot-tag", default="")
    ap.add_argument("--protocol", default="base", choices=["base", "iter", "partial", "condtrack"])
    ap.add_argument("--temps", nargs="+", type=float, default=None, help="Temperature set, e.g. --temps 0.6 0.8")
    ap.add_argument("--partial-frac", type=float, default=0.5)
    ap.add_argument("--saprot-iters", type=int, default=3)
    ap.add_argument("--mpnn-variant", default="v_48_020")
    ap.add_argument("--mpnn-bb-noise", type=float, default=0.0)
    ap.add_argument("--mpnn-sampling-temp", nargs="+", default=["0.2", "0.3", "0.4"])
    ap.add_argument("--esm3-steps", type=int, default=0, help="0 -> min(L,64); else min(L,this)")
    ap.add_argument("--afdb-json", default=None)
    ap.add_argument("--fresh-lengths", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    manifest["_manifest_path"] = args.manifest
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    temps = args.temps  # list[float] or None
    cfg = {
        "pilot": args.pilot,
        "pilot_out": args.pilot_out,
        "pilot_n": args.pilot_n,
        "pilot_tag": args.pilot_tag,
        "protocol": args.protocol,
        "temps": temps,
        "partial_frac": args.partial_frac,
        "saprot_iters": args.saprot_iters,
        "mpnn_variant": args.mpnn_variant,
        "mpnn_bb_noise": args.mpnn_bb_noise,
        "mpnn_sampling_temp": " ".join(str(x) for x in args.mpnn_sampling_temp),
        "esm3_steps": args.esm3_steps,
        "afdb_json": args.afdb_json,
        "fresh_lengths": args.fresh_lengths,
    }
    cfg = cfg if args.pilot else None

    if args.model == "saprot":
        run_saprot(manifest, out_dir, cfg=cfg)
    elif args.model == "mpnn":
        run_mpnn(manifest, out_dir, args.mpnn_repo, cfg=cfg)
    elif args.model == "esm_if1":
        run_esm_if1(manifest, out_dir, cfg=cfg)
    elif args.model == "esm3":
        run_esm3(manifest, out_dir, cfg=cfg)


if __name__ == "__main__":
    main()
