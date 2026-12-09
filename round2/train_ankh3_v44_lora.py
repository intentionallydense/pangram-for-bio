#!/usr/bin/env python3
"""Ankh3-Large (`ElnaggarLab/ankh3-large`) `v4.4` All-Layer (`L1..48`) Attention-Only rsLoRA Study.

Designed for strict apples-to-apples comparability with `ESM-2 650M` All-Layer LoRA
(`round2/esm2_v44_lora_all33/` via `round2/train_esm2_v44_sweep.py`):
  - Exact same `v4.4` split (`split_sha256` verified via `pre_gpu_split_gate.py`), `oob_shards = 1`,
    `pre_esm` construct normalization + N-10/C-5 trimming + 2aa context buffer, pair-synced
    `crop_jitter_prob = 0.35`, `seed = 42`.
  - Exact same residue-for-residue alignment via `Ankh3BatchConverter(prefix_token="[NLU]")`:
    `[NLU]` at index `0`, residues at `1..len(s_esm)`, `</s>` at `len(s_esm) + 1`.
  - Exact same Stage-A `UniversalPangramReadout` (`pooled_plus_eos`, `3` seeds, `w_gate == 0`
    algebraic LP-FT equivalence) fitted on frozen `H_last` summary cache (`d_emb = 1536`).
  - Exact same Stage-B Pangram Attention-Only rsLoRA (`q, k, v, o`, strictly ZERO FFN adapters,
    all 48 encoder layers `L1..48`, bottom-1/3 `L1..16` `0.75x` early-layer LR taper matching
    ESM-2's `L1..11` out of 33, `rslora` `alpha = 4*sqrt(r)`, `lr = 2.8e-4`, `head_lr = 5e-5`,
    `wd = 0.05`, `effective_batch_size = 256`, `4` ep main / `3` ep gen, OOB-anchored
    `StratumNatQuantileTracker`, full WiSE-FT grid).
  - Self-contained checkpoint export (`lora_state_dict`, `head_state_dict`, `init_head_sd`,
    `oob_calibration` with balanced `thr1_bal`/`thr2_bal`, and `split_sha256`) on every main fold.
  - Built-in `--smoke-test-hf` pre-flight check verifying 100% token-ID parity against HF
    `T5Tokenizer`, hidden-state parity (`< 5e-4` fp32) against stock HF `T5EncoderModel`, and
    LoRA gradient flow + peak VRAM before launching multi-hour training.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import os
import subprocess
import sys
import threading
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR_DEFAULT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pangram_lora_detector as pld  # noqa: E402
import train_esm2_v44_sweep as sw  # noqa: E402
import train_pangram_lora_shootout as pls  # noqa: E402
from pre_gpu_split_gate import run_pre_gpu_split_gate  # noqa: E402
from v4_split_loader import (  # noqa: E402
    NAT_STRATA_ORDER,
    V4Dataset,
    V4Split,
    build_v4_split,
    load_v4_dataset,
)

DEFAULT_ANKH3_MODEL_ID = "ElnaggarLab/ankh3-large"
DEFAULT_GEN_PROTOCOLS = (
    "loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,lofo_esm_lineage_strict"
)


# =============================================================================
# 1. Pre-Flight HuggingFace Parity & Gradient Smoke Test
# =============================================================================

def run_hf_parity_smoke_test(
    model_id: str = DEFAULT_ANKH3_MODEL_ID,
    prefix_token: str = "[NLU]",
    device: str = "cuda:0",
    lora_r: int = 8,
    micro_batch_size: int = 16,
    ckpt_every_n: int = 2,
) -> Dict[str, Any]:
    """Verify exact token-ID parity against HF `T5Tokenizer`, hidden-state parity against stock HF
    `T5EncoderModel` (both unpadded and padded batches), and bf16 LoRA forward+backward peak VRAM.
    """
    from transformers import T5EncoderModel, T5Tokenizer

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[Ankh3 SmokeTest] Loading HF T5Tokenizer & T5EncoderModel from {model_id!r} on {dev}...", flush=True)
    hf_tok = T5Tokenizer.from_pretrained(model_id)
    bc = pld.Ankh3BatchConverter(prefix_token=prefix_token)

    test_seqs = [
        ("s0", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV"),
        ("s1", "ACDEFGHIKLMNPQRSTVWYBZUOX"),
        ("s2", "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHG"),
    ]
    _, _, our_ids = bc(test_seqs)
    hf_enc = hf_tok(
        [prefix_token + s for _, s in test_seqs],
        add_special_tokens=True,
        padding=True,
        return_tensors="pt",
        is_split_into_words=False,
    )
    hf_ids = hf_enc["input_ids"]
    if not torch.equal(our_ids, hf_ids):
        raise AssertionError(
            f"Ankh3 tokenizer mismatch!\n  our_ids={our_ids.tolist()}\n  hf_ids ={hf_ids.tolist()}"
        )
    print(f"[Ankh3 SmokeTest] PASS: 100% exact token-ID parity with HF T5Tokenizer ({tuple(our_ids.shape)})", flush=True)

    # Load both in fp32 for exact numerical parity verification
    hf_enc_model = T5EncoderModel.from_pretrained(model_id).eval().to(dev)
    our_model, _ = pld.load_ankh3_encoder_pretrained(
        model_id, device=dev, prefix_token=prefix_token, force_dtype=torch.float32
    )
    with torch.no_grad():
        ids_d = our_ids.to(dev)
        mask_d = ids_d.ne(pld.ANKH3_PAD_IDX)
        hf_h = hf_enc_model(input_ids=ids_d, attention_mask=mask_d.long()).last_hidden_state.float()
        our_h = our_model.forward_hidden(ids_d, attention_mask=mask_d, split_idx=our_model.n_layers, use_bf16_autocast=False).float()
        valid = mask_d.unsqueeze(-1)
        max_diff = float((hf_h - our_h).abs().masked_fill(~valid, 0.0).max().item())
        mean_diff = float(((hf_h - our_h).abs()[valid.expand_as(hf_h)]).mean().item())
    if max_diff > 5e-4:
        raise AssertionError(f"Ankh3 SDPA vs HF T5EncoderModel fp32 mismatch: max_diff={max_diff:.6f}")
    print(
        f"[Ankh3 SmokeTest] PASS: fp32 hidden-state parity vs HF T5EncoderModel "
        f"(max_abs_diff={max_diff:.2e}, mean={mean_diff:.2e})",
        flush=True,
    )
    del hf_enc_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Cast to bf16, inject all-layer Attention-LoRA, verify 1 worst-case (L=500) forward+backward pass
    our_model = pld._cast_ankh3_backbone_cuda(our_model, device=dev)
    head = pld.UniversalPangramReadout(d_emb=our_model.embed_dim, readout_mode="pooled_plus_eos").to(dev)
    alpha = sw.resolve_lora_alpha(lora_r, "rslora", rslora_alpha=4.0)
    det = pld.PangramBackboneLoRADetector(
        backbone_kind="ankh3_large",
        backbone=our_model,
        batch_converter=bc,
        head=head,
        lora_start_1idx=1,
        lora_end_1idx=our_model.n_layers,
        early_cutoff_1idx=max(1, our_model.n_layers // 3),
        lora_r=lora_r,
        lora_alpha=alpha,
        attn_dropout=0.10,
        ckpt_every_n=ckpt_every_n,
    ).to(dev)
    det.set_mode_train(True)

    # Mixed-length batch (half 499aa, half 380aa) so padded 4D bf16 CUDA SDPA forward+backward
    # and true padded peak VRAM + step latency are thoroughly exercised before launching training!
    dummy_seq_long = ("ACDEFGHIKLMNPQRSTVWY" * 25)[:499]
    dummy_seq_short = ("MKTAYIAKQRQISFVKSHFS" * 20)[:380]
    bs_smoke = max(2, int(micro_batch_size))
    dummy_specs = [
        (dummy_seq_long, dummy_seq_long[2:-2], 3) if (i % 2 == 0) else (dummy_seq_short, dummy_seq_short[2:-2], 3)
        for i in range(bs_smoke)
    ]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    t_step0 = time.time()
    logits = det.forward_batch_specs(dummy_specs, device=dev, use_bf16_autocast=True)
    assert torch.isfinite(logits).all(), f"Non-finite logits in padded bf16 smoke test: {logits}"
    loss = logits.pow(2).mean()
    loss.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    step_sec = time.time() - t_step0

    g0 = det.backbone.blocks[0].self_attn.q.lora_B.grad
    g_last = det.backbone.blocks[-1].self_attn.o.lora_B.grad
    assert g0 is not None and torch.isfinite(g0).all() and float(g0.abs().sum().item()) > 0.0, "Zero/non-finite grad on layer 1!"
    assert g_last is not None and torch.isfinite(g_last).all() and float(g_last.abs().sum().item()) > 0.0, "Zero/non-finite grad on final layer!"
    for li, blk in enumerate(det.backbone.blocks):
        for p in blk.ffn.parameters():
            assert not p.requires_grad and p.grad is None, f"FFN leaked requires_grad on layer {li + 1}!"

    peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)) if dev.type == "cuda" else 0.0
    n_lora_params = int(sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad))
    print(
        f"[Ankh3 SmokeTest] PASS: padded bf16 All-Layer LoRA (L1..{det.n_layers}, r={lora_r}, params={n_lora_params:,}, "
        f"bs={bs_smoke} mixed 499/380aa, ckpt_every_n={ckpt_every_n}) | step={step_sec:.2f}s | peak_vram={peak_gb:.2f} GB | finite grads L1..L{det.n_layers}!",
        flush=True,
    )
    del det, our_model, head
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "max_abs_diff_fp32": max_diff,
        "mean_abs_diff_fp32": mean_diff,
        "peak_vram_gb": round(peak_gb, 3),
        "n_lora_params": n_lora_params,
    }


# =============================================================================
# 2. Fast Multi-GPU Frozen `H_last` Summary Extractor (Stage-A LP Init)
# =============================================================================

def extract_ankh3_hlast_summary_cache(
    ds: V4Dataset,
    devices: Sequence[str],
    model_id: str = DEFAULT_ANKH3_MODEL_ID,
    prefix_token: str = "[NLU]",
    batch_size: int = 64,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> sw.HLastSummaryCache:
    """Single-pass length-sorted multi-GPU frozen `H_last` summary extraction over `ds.view_specs`.

    Produces exact `HLastSummaryCache` (`mean_h_raw`, `aa_freq`, `h_eos_raw`, and per-natural
    `nat_aa_sum`, `nat_aa_cnt`, `nat_sum_sq`) matching `train_esm2_v44_sweep.py` so Stage-A LP
    training guarantees exact `w_gate == 0` LP-FT equivalence with live `PangramBackboneLoRADetector`.
    """
    assert ds.view_specs is not None, "ds must be loaded with prepare_views=True"
    devs = list(devices)
    t0 = time.time()

    view_specs = ds.view_specs
    N_tot = len(view_specs)
    n_naturals = int(sum(1 for r in ds.roles if r == "bg_nat"))
    assert all(ds.roles[i] == "bg_nat" for i in range(n_naturals)), "bg_nat must occupy contiguous prefix 0..n_nat-1"

    load_lock = threading.Lock()
    workers: List[Tuple[pld.PangramBackboneLoRADetector, str]] = []
    for dev_s in devs:
        with load_lock:
            if ankh3_loader_fn is not None:
                m_ankh, bc = ankh3_loader_fn(dev_s)
            else:
                m_ankh, bc = pld.load_ankh3_encoder_pretrained(
                    model_id, device=dev_s, prefix_token=prefix_token
                )
        d_emb = int(m_ankh.embed_dim)
        dummy_head = pld.UniversalPangramReadout(d_emb=d_emb, readout_mode="pooled_plus_eos").to(dev_s)
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="ankh3_large",
            backbone=m_ankh,
            batch_converter=bc,
            head=dummy_head,
            lora_start_1idx=m_ankh.n_layers + 1,  # 0 LoRA modules during pure frozen extraction
            lora_end_1idx=m_ankh.n_layers,
            lora_r=0,
            lora_alpha=1.0,
            ckpt_every_n=0,
        ).to(dev_s)
        det.set_mode_train(False)
        workers.append((det, dev_s))

    d_emb = int(workers[0][0].backbone.embed_dim)
    mean_h_raw = np.zeros((N_tot, d_emb), dtype=np.float32)
    aa_freq = np.zeros((N_tot, 20), dtype=np.float32)
    h_eos_raw = np.zeros((N_tot, d_emb), dtype=np.float32)
    nat_aa_sum = np.zeros((n_naturals, 20, d_emb), dtype=np.float32)
    nat_aa_cnt = np.zeros((n_naturals, 20), dtype=np.int32)
    nat_sum_sq = np.zeros(n_naturals, dtype=np.float64)

    # Single length-sorted pass over ALL views (collecting both global summaries and per-bg_nat stats!)
    all_order = np.argsort([len(sp[0]) for sp in view_specs])[::-1]
    batches = [all_order[st : st + batch_size] for st in range(0, N_tot, batch_size)]
    n_workers = len(workers)
    shards = [batches[wi::n_workers] for wi in range(n_workers)]
    progress = {"done": 0, "last_log": 0}
    prog_lock = threading.Lock()

    print(
        f"[Ankh3 HLastCache] Streaming {N_tot:,} length-sorted views ({n_naturals:,} bg_nat, d={d_emb}, bs={batch_size}) "
        f"across {devs}...",
        flush=True,
    )

    def _run_worker(wi: int) -> None:
        det, dev_s = workers[wi]
        dev_t = torch.device(dev_s)
        if dev_t.type == "cuda":
            torch.cuda.set_device(dev_t)
        with torch.no_grad():
            for ord_sel in shards[wi]:
                b_specs = [view_specs[int(i)] for i in ord_sel]
                h_last_f, esm_lens = det.forward_hlast_tokens(
                    b_specs, device=dev_t, use_bf16_autocast=True, force_no_grad_all=True
                )
                h_res, h_eos, aa_dev, mask_dev = det.gather_interior_and_eos(h_last_f, b_specs, esm_lens)
                mask_f = mask_dev.unsqueeze(-1).float()
                lens_b = mask_f.sum(dim=1).clamp(min=1.0)
                mean_b = ((h_res * mask_f).sum(dim=1) / lens_b).cpu().numpy()
                eos_b = h_eos.cpu().numpy()
                h_res_np = h_res.cpu().numpy()
                aa_b = aa_dev.cpu().numpy()
                m_b = mask_dev.cpu().numpy()

                for bi, v_idx in enumerate(ord_sel.tolist()):
                    mean_h_raw[v_idx] = mean_b[bi]
                    h_eos_raw[v_idx] = eos_b[bi]
                    L_act = int(np.sum(m_b[bi]))
                    if L_act > 0:
                        ai = aa_b[bi, :L_act]
                        bc_cnt = np.bincount(ai, minlength=20).astype(np.float32)
                        aa_freq[v_idx] = bc_cnt / float(L_act)
                        if v_idx < n_naturals:
                            hi = h_res_np[bi, :L_act]
                            nat_sum_sq[v_idx] = float(np.sum(hi.astype(np.float64) ** 2))
                            np.add.at(nat_aa_sum[v_idx], ai, hi)
                            np.add.at(nat_aa_cnt[v_idx], ai, 1)

                with prog_lock:
                    progress["done"] += len(ord_sel)
                    if progress["done"] - progress["last_log"] >= 25000 or progress["done"] >= N_tot:
                        print(
                            f"[Ankh3 HLastCache] streamed {progress['done']:,}/{N_tot:,} views ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                        progress["last_log"] = progress["done"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_worker, wi) for wi in range(n_workers)]
        for f in futs:
            f.result()

    for det, dev_s in workers:
        del det
    workers.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Ankh3 HLastCache] Complete in {time.time() - t0:.1f}s.", flush=True)
    return sw.HLastSummaryCache(
        d_emb=d_emb,
        n_naturals=n_naturals,
        mean_h_raw=mean_h_raw,
        aa_freq=aa_freq,
        h_eos_raw=h_eos_raw,
        nat_aa_sum=nat_aa_sum,
        nat_aa_cnt=nat_aa_cnt,
        nat_sum_sq=nat_sum_sq,
        split_version=ds.split_version,
        split_sha256=ds.split_sha256,
    )


# =============================================================================
# 3. Stage-A LP Phase (`lp_inits/` + `lp/` predictions)
# =============================================================================

def run_phase_lp(
    ds: V4Dataset,
    args: argparse.Namespace,
    devices: Sequence[str],
    out_dir: Path,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> None:
    """Extract Ankh3 frozen `H_last` summaries and train 3-seed Stage-A LP bundles for every
    requested main fold and Fold-0 generalization protocol."""
    oob_shards = int(args.oob_shards)
    folds = sw.parse_int_list(args.folds)
    gen_protos = sw.parse_str_list(args.gen_protocols)

    lp_init_dir = out_dir / "lp_inits"
    lp_res_dir = out_dir / "lp"
    lp_init_dir.mkdir(parents=True, exist_ok=True)
    lp_res_dir.mkdir(parents=True, exist_ok=True)

    need_main: List[int] = []
    for fi in folds:
        p_init = lp_init_dir / f"main_fold{fi}.pt"
        p_res = lp_res_dir / f"main_fold{fi}.pt"
        if args.resume and p_init.is_file() and p_res.is_file():
            sw.verify_artifact_provenance(torch.load(p_init, map_location="cpu", weights_only=False), ds, oob_shards, str(p_init))
            sw.verify_artifact_provenance(torch.load(p_res, map_location="cpu", weights_only=False), ds, oob_shards, str(p_res))
            print(f"[Phase1-Resume] Skipping completed LP main fold {fi}", flush=True)
        else:
            need_main.append(fi)

    need_gen: List[str] = []
    for proto in gen_protos:
        p_init = lp_init_dir / f"gen_{proto}_fold0.pt"
        p_res = lp_res_dir / f"gen_{proto}_fold0.pt"
        if args.resume and p_init.is_file() and p_res.is_file():
            sw.verify_artifact_provenance(torch.load(p_init, map_location="cpu", weights_only=False), ds, oob_shards, str(p_init))
            sw.verify_artifact_provenance(torch.load(p_res, map_location="cpu", weights_only=False), ds, oob_shards, str(p_res))
            print(f"[Phase1-Resume] Skipping completed LP gen {proto} fold 0", flush=True)
        else:
            need_gen.append(proto)

    if not need_main and not need_gen:
        print("[Phase1] All requested LP artifacts already present and provenance-verified.", flush=True)
        return

    hlast_cache = extract_ankh3_hlast_summary_cache(
        ds=ds,
        devices=devices,
        model_id=str(args.model_id),
        prefix_token=str(args.ankh3_prefix),
        batch_size=int(args.extract_batch_size),
        ankh3_loader_fn=ankh3_loader_fn,
    )
    dev0 = devices[0]

    for fi in need_main:
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        eval_global, eval_layout = sw.build_eval_view_layout(ds, sp, include_crops=True)
        lp_bundle = sw.train_lp_bundle_for_split(
            hlast_summary=hlast_cache,
            ds=ds,
            sp=sp,
            eval_global=eval_global,
            args=args,
            device=dev0,
            seed_base=int(args.seed) + 1000 * fi,
            tag=f"Ankh3-LP-main-f{fi}",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "model_id": str(args.model_id),
                "ankh3_prefix": str(args.ankh3_prefix),
                "d_emb": int(hlast_cache.d_emb),
                "fold": fi,
                "protocol": "full",
                "init_head_sd": lp_bundle["init_head_sd"],
                "init_tau_nat": float(lp_bundle["init_tau_nat"]),
                "best_seed_idx": int(lp_bundle["best_seed_idx"]),
            },
            lp_init_dir / f"main_fold{fi}.pt",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "model_id": str(args.model_id),
                "ankh3_prefix": str(args.ankh3_prefix),
                "fold": fi,
                "protocol": "full",
                "eval_layout": eval_layout,
                "eval_global": eval_global,
                "pangram_lp": lp_bundle,
            },
            lp_res_dir / f"main_fold{fi}.pt",
        )

    for proto in need_gen:
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        eval_global, eval_layout = sw.build_eval_view_layout(ds, sp, include_crops=False)
        lp_bundle = sw.train_lp_bundle_for_split(
            hlast_summary=hlast_cache,
            ds=ds,
            sp=sp,
            eval_global=eval_global,
            args=args,
            device=dev0,
            seed_base=int(args.seed) + 50000 + (zlib.crc32(proto.encode("utf-8")) % 997),
            tag=f"Ankh3-LP-gen-{proto}-f0",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "model_id": str(args.model_id),
                "ankh3_prefix": str(args.ankh3_prefix),
                "d_emb": int(hlast_cache.d_emb),
                "fold": 0,
                "protocol": proto,
                "init_head_sd": lp_bundle["init_head_sd"],
                "init_tau_nat": float(lp_bundle["init_tau_nat"]),
                "best_seed_idx": int(lp_bundle["best_seed_idx"]),
            },
            lp_init_dir / f"gen_{proto}_fold0.pt",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "model_id": str(args.model_id),
                "ankh3_prefix": str(args.ankh3_prefix),
                "fold": 0,
                "protocol": proto,
                "eval_layout": eval_layout,
                "eval_global": eval_global,
                "pangram_lp": lp_bundle,
            },
            lp_res_dir / f"gen_{proto}_fold0.pt",
        )

    del hlast_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 4. Stage-B All-Layer Attention-Only rsLoRA Phase
# =============================================================================

def _compute_oob_calibration(oob_nat_logits: np.ndarray, oob_nat_strata: np.ndarray) -> Dict[str, float]:
    """Compute leak-free stratum-balanced OOB natural calibration stats for OOB-Z blending & thresholds."""
    vals = np.asarray(oob_nat_logits, dtype=np.float64)
    st = np.asarray(oob_nat_strata, dtype=np.int64)
    n_st = len(NAT_STRATA_ORDER)
    w = np.zeros(len(vals), dtype=np.float64)
    for sid in range(n_st):
        m = st == sid
        cnt = int(np.sum(m))
        if cnt > 0:
            w[m] = 1.0 / (float(n_st) * float(cnt))
    if float(np.sum(w)) <= 0.0:
        w = np.full(len(vals), 1.0 / max(1, len(vals)), dtype=np.float64)
    else:
        w = w / float(np.sum(w))

    mu_unw = float(np.mean(vals))
    sd_unw = float(np.std(vals))
    mu = float(np.sum(w * vals))
    sd = float(np.sqrt(max(1e-8, float(np.sum(w * ((vals - mu) ** 2))))))
    thr1_bal = sw.weighted_quantile(vals, 0.99, w)
    thr2_bal = sw.weighted_quantile(vals, 0.98, w)
    return {
        "oob_nat_mean": mu_unw,
        "oob_nat_std": max(1e-8, sd_unw),
        "oob_thr_1pct_bal": float(thr1_bal),
        "oob_thr_2pct_bal": float(thr2_bal),
        "n_oob_nat": int(len(vals)),
        "oob_mu": mu,
        "oob_sd": sd,
        "thr1_bal": float(thr1_bal),
        "thr2_bal": float(thr2_bal),
        "thr1_z": float((thr1_bal - mu_unw) / max(1e-8, sd_unw)),
        "thr2_z": float((thr2_bal - mu_unw) / max(1e-8, sd_unw)),
    }


def run_single_ankh3_lora_job(
    ds: V4Dataset,
    job: Dict[str, Any],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> Path:
    """Execute one Ankh3-Large All-Layer Attention-Only rsLoRA job (`main` or `gen`)."""
    kind = str(job["kind"])
    rank = int(job["rank"])
    fi = int(job["fold"])
    proto = str(job["protocol"])
    epochs = int(job["epochs"])
    job_id = str(job["job_id"])
    oob_shards = int(args.oob_shards)

    lora_dir = out_dir / "lora"
    ckpt_dir = out_dir / "checkpoints" / "lora"
    lp_dir = out_dir / "lp_inits"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_pt = lora_dir / f"{job_id}.pt"

    if args.resume and out_pt.is_file():
        prev = torch.load(out_pt, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(prev, ds, oob_shards, str(out_pt))
        print(f"[Phase2-Resume] Skipping completed Ankh3 LoRA job {job_id}", flush=True)
        return out_pt

    t0 = time.time()
    alpha = sw.resolve_lora_alpha(rank, str(args.lora_alpha_mode), float(args.lora_rslora_alpha))
    wise_alphas = tuple(sw.parse_float_list(args.lora_wise_alphas))

    sp = build_v4_split(ds, test_fold=fi, protocol=proto, oob_shards_count=oob_shards)
    eval_global, eval_layout = sw.build_eval_view_layout(ds, sp, include_crops=(kind == "main"))

    lp_file = lp_dir / (f"main_fold{fi}.pt" if kind == "main" else f"gen_{proto}_fold{fi}.pt")
    if not lp_file.is_file():
        raise FileNotFoundError(f"Missing Stage-A LP init {lp_file}! Run `--phase lp` (or `--phase all`) first.")
    lp_obj = torch.load(lp_file, map_location="cpu", weights_only=False)
    sw.verify_artifact_provenance(lp_obj, ds, oob_shards, str(lp_file))

    if ankh3_loader_fn is not None:
        m_ankh, bc = ankh3_loader_fn(device)
    else:
        m_ankh, bc = pld.load_ankh3_encoder_pretrained(
            str(args.model_id), device=device, prefix_token=str(args.ankh3_prefix)
        )
    d_emb = int(m_ankh.embed_dim)
    n_layers = int(m_ankh.n_layers)
    start_l = int(args.lora_start_layer) if int(args.lora_start_layer) > 0 else 1
    early_cut = int(args.lora_early_cutoff) if int(args.lora_early_cutoff) > 0 else max(1, n_layers // 3)

    head = pld.UniversalPangramReadout(
        d_emb=d_emb,
        eos_weight=float(args.lp_eos_weight),
        eos_dropout=0.25,
        readout_mode="pooled_plus_eos",
    ).to(device)
    det = pld.PangramBackboneLoRADetector(
        backbone_kind="ankh3_large",
        backbone=m_ankh,
        batch_converter=bc,
        head=head,
        lora_start_1idx=start_l,
        lora_end_1idx=n_layers,
        early_cutoff_1idx=early_cut,
        lora_r=rank,
        lora_alpha=alpha,
        attn_dropout=float(args.lora_attn_dropout),
        ckpt_every_n=int(args.lora_ckpt_every_n),
    ).to(device)

    init_head = pld.UniversalPangramReadout(
        d_emb=d_emb,
        eos_weight=float(args.lp_eos_weight),
        eos_dropout=0.25,
        readout_mode="pooled_plus_eos",
    )
    init_head.load_state_dict(lp_obj["init_head_sd"], strict=True)
    init_head.w_gate.weight.requires_grad_(True)
    init_tau = float(lp_obj["init_tau_nat"])

    n_lora_params = int(
        sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad)
    )
    print(
        f"\n=== [Phase2 {job_id} on {device}] Ankh3-Large ({args.model_id}, prefix={args.ankh3_prefix}) "
        f"Pangram Attn-LoRA | r={rank} alpha={alpha:.3f} (scaling={alpha / rank:.3f}, lora_params={n_lora_params:,}) "
        f"| layers={det.lora_start_1idx}..{det.lora_end_1idx} (early<={det.early_cutoff_1idx} x{args.lora_early_lr_mult}) "
        f"| ep={epochs} | lr={args.lora_lr} wd={args.lora_wd} micro_bs={args.lora_micro_batch_size} ckpt={args.lora_ckpt_every_n} ===",
        flush=True,
    )

    seed_val = int(args.seed) + 70000 + 997 * rank + 101 * fi + (0 if kind == "main" else (zlib.crc32(proto.encode("utf-8")) % 991))
    assert ds.view_specs is not None
    res = pls.train_pangram_attn_lora(
        det=det,
        init_head=init_head,
        init_tau_nat=init_tau,
        view_specs=ds.view_specs,
        split=sp,  # type: ignore[arg-type]
        crop_view_of=ds.crop_view_of,
        crop_prob=float(args.crop_jitter_prob),
        rev_prob=0.0,
        bidirectional_eval=False,
        epochs=epochs,
        micro_batch_size=int(args.lora_micro_batch_size),
        effective_batch_size=int(args.lora_effective_batch_size),
        eval_batch_size=int(args.lora_eval_batch_size),
        attn_lora_lr=float(args.lora_lr),
        attn_lora_wd=float(args.lora_wd),
        early_lr_mult=float(args.lora_early_lr_mult),
        head_lr=float(args.lora_head_lr),
        head_wd=float(args.lora_head_wd),
        wise_alphas=wise_alphas,
        device=device,
        seed=seed_val,
        log_prefix=f"[{job_id} {device}]",
    )

    eval_bs = int(args.lora_eval_batch_size)
    logits_by_tag: Dict[str, np.ndarray] = {}
    oob_nat_by_tag: Dict[str, np.ndarray] = {}
    oob_metrics_by_tag: Dict[str, Dict[str, float]] = {}

    det.apply_wise_interpolation(res.init_head_sd, res.epoch_snapshots[0].stage_b_state, alpha=0.0)
    ev_init = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
    logits_by_tag["lp_init"] = ev_init
    oob_nat_by_tag["lp_init"] = res.live_init_oob_nat_logits
    oob_metrics_by_tag["lp_init"] = res.live_init_oob_metrics

    ep_eval_map: Dict[int, np.ndarray] = {}
    for snap in res.epoch_snapshots:
        det.load_stage_b_state_dict(snap.stage_b_state, scale_mult=1.0)
        ev_ep = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
        ep_eval_map[snap.epoch_1idx] = ev_ep
        logits_by_tag[f"ep{snap.epoch_1idx}"] = ev_ep
        oob_nat_by_tag[f"ep{snap.epoch_1idx}"] = snap.oob_nat_logits
        oob_metrics_by_tag[f"ep{snap.epoch_1idx}"] = snap.oob_metrics

    best_ep = int(res.best_epoch_1idx)
    best_snap = next(s for s in res.epoch_snapshots if s.epoch_1idx == best_ep)
    logits_by_tag["bestep"] = ep_eval_map[best_ep]
    oob_nat_by_tag["bestep"] = best_snap.oob_nat_logits
    oob_metrics_by_tag["bestep"] = best_snap.oob_metrics

    wise_curve: List[Dict[str, Any]] = [
        {
            "alpha_tag": "0.00 (LP-init)",
            "epoch_1idx": 0,
            "alpha": 0.0,
            "oob_metrics": res.live_init_oob_metrics,
            "eval_logits": ev_init,
        }
    ]
    if kind == "main":
        for a_val in wise_alphas:
            det.apply_wise_interpolation(res.init_head_sd, best_snap.stage_b_state, alpha=float(a_val))
            ev_a = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
            m_a = next(
                (
                    w["oob_metrics"]
                    for w in res.wise_grid_results
                    if w["epoch_1idx"] == best_ep and abs(float(w["alpha"]) - float(a_val)) < 1e-6
                ),
                best_snap.oob_metrics,
            )
            wise_curve.append(
                {
                    "alpha_tag": f"ep{best_ep}@{a_val:.2f}",
                    "epoch_1idx": best_ep,
                    "alpha": float(a_val),
                    "oob_metrics": m_a,
                    "eval_logits": ev_a,
                }
            )
    wise_curve.append(
        {
            "alpha_tag": f"ep{best_ep}@1.00",
            "epoch_1idx": best_ep,
            "alpha": 1.0,
            "oob_metrics": best_snap.oob_metrics,
            "eval_logits": ep_eval_map[best_ep],
        }
    )

    bw = res.best_wise_spec
    bw_ep = int(bw["epoch_1idx"])
    bw_alpha = float(bw["alpha"])
    if bw_ep == 0 or bw_alpha == 0.0:
        ev_bw = ev_init
    elif bw_alpha == 1.0 and bw_ep in ep_eval_map:
        ev_bw = ep_eval_map[bw_ep]
    else:
        matched = next(
            (r for r in wise_curve if r["epoch_1idx"] == bw_ep and abs(float(r["alpha"]) - bw_alpha) < 1e-6),
            None,
        )
        if matched is not None:
            ev_bw = matched["eval_logits"]
        else:
            sn_bw = next(s for s in res.epoch_snapshots if s.epoch_1idx == bw_ep)
            det.apply_wise_interpolation(res.init_head_sd, sn_bw.stage_b_state, alpha=bw_alpha)
            ev_bw = pls.predict_pangram_lora_detector(det, ds.view_specs, eval_global, device=device, batch_size=eval_bs)
    logits_by_tag["bestwise"] = ev_bw
    oob_nat_by_tag["bestwise"] = bw["oob_nat_logits"]
    oob_metrics_by_tag["bestwise"] = bw["oob_metrics"]

    oob_cal_bestep = _compute_oob_calibration(oob_nat_by_tag["bestep"], sp.oob_val_nat_strata)
    oob_cal_bestwise = _compute_oob_calibration(oob_nat_by_tag["bestwise"], sp.oob_val_nat_strata)

    if kind == "main":
        sn_bw_save = next((s for s in res.epoch_snapshots if s.epoch_1idx == bw_ep), best_snap)
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "backbone_kind": "ankh3_large",
                "model_id": str(args.model_id),
                "ankh3_prefix": str(args.ankh3_prefix),
                "d_emb": d_emb,
                "n_layers": n_layers,
                "fold": fi,
                "protocol": proto,
                "rank": rank,
                "alpha": alpha,
                "lora_alpha_mode": str(args.lora_alpha_mode),
                "lora_start_1idx": int(det.lora_start_1idx),
                "lora_end_1idx": int(det.lora_end_1idx),
                "early_cutoff_1idx": int(det.early_cutoff_1idx),
                "init_head_sd": res.init_head_sd,
                "bestep_epoch_1idx": best_ep,
                "bestep_state": best_snap.stage_b_state,
                "bestep_oob_calibration": oob_cal_bestep,
                "bestwise_epoch_1idx": bw_ep,
                "bestwise_alpha": bw_alpha,
                "bestwise_tag": str(bw["tag"]),
                "bestwise_state": sn_bw_save.stage_b_state,
                "bestwise_oob_calibration": oob_cal_bestwise,
                "bestep_spectrum": res.bestep_spectrum,
            },
            ckpt_dir / f"{job_id}_ckpt.pt",
        )

    sw.atomic_torch_save(
        {
            "split_version": ds.split_version,
            "split_sha256": ds.split_sha256,
            "oob_shards": oob_shards,
            "backbone_kind": "ankh3_large",
            "model_id": str(args.model_id),
            "ankh3_prefix": str(args.ankh3_prefix),
            "job_id": job_id,
            "kind": kind,
            "rank": rank,
            "alpha": alpha,
            "lora_alpha_mode": str(args.lora_alpha_mode),
            "lora_start_1idx": int(det.lora_start_1idx),
            "lora_end_1idx": int(det.lora_end_1idx),
            "early_cutoff_1idx": int(det.early_cutoff_1idx),
            "n_lora_params": n_lora_params,
            "fold": fi,
            "protocol": proto,
            "epochs": epochs,
            "seed": seed_val,
            "eval_layout": eval_layout,
            "eval_global": eval_global,
            "oob_nat_strata": sp.oob_val_nat_strata,
            "best_epoch_1idx": best_ep,
            "bestwise_tag": str(bw["tag"]),
            "bestwise_epoch_1idx": bw_ep,
            "bestwise_alpha": bw_alpha,
            "bestep_spectrum": res.bestep_spectrum,
            "oob_calibration_bestep": oob_cal_bestep,
            "oob_calibration_bestwise": oob_cal_bestwise,
            "epoch_diagnostics": [
                {
                    "epoch_1idx": s.epoch_1idx,
                    "train_loss": s.train_loss,
                    "train_tau_obs": s.train_tau_obs,
                    "eff_syn_tau": s.eff_syn_tau,
                    "eff_nat_tau": s.eff_nat_tau,
                    "b_attn_norm": s.b_attn_norm,
                    "oob_metrics": s.oob_metrics,
                }
                for s in res.epoch_snapshots
            ],
            "logits": logits_by_tag,
            "oob_nat_logits": oob_nat_by_tag,
            "oob_metrics": oob_metrics_by_tag,
            "wise_curve": wise_curve,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        out_pt,
    )
    del det, m_ankh, init_head, res
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"=== [Phase2 {job_id} on {device}] Saved {out_pt.name} in {time.time() - t0:.1f}s ===", flush=True)
    return out_pt


def build_ankh3_lora_job_list(args: argparse.Namespace) -> List[Dict[str, Any]]:
    ranks = sw.parse_int_list(args.lora_ranks)
    folds = sw.parse_int_list(args.folds)
    gen_protos = sw.parse_str_list(args.gen_protocols)
    jobs: List[Dict[str, Any]] = []
    for fi in folds:
        for r in ranks:
            jobs.append(
                {
                    "kind": "main",
                    "rank": r,
                    "fold": fi,
                    "protocol": "full",
                    "epochs": int(args.lora_epochs),
                    "job_id": f"main_r{r}_fold{fi}",
                }
            )
    for proto in gen_protos:
        for r in ranks:
            jobs.append(
                {
                    "kind": "gen",
                    "rank": r,
                    "fold": 0,
                    "protocol": proto,
                    "epochs": int(args.lora_gen_epochs),
                    "job_id": f"gen_r{r}_{proto}_fold0",
                }
            )
    return jobs


def run_ankh3_lora_claim_queue_worker(
    ds: V4Dataset,
    jobs: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> None:
    claim_dir = out_dir / "lora" / ".claims"
    claim_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        job_id = str(job["job_id"])
        out_pt = out_dir / "lora" / f"{job_id}.pt"
        if args.resume and out_pt.is_file():
            prev = torch.load(out_pt, map_location="cpu", weights_only=False)
            sw.verify_artifact_provenance(prev, ds, int(args.oob_shards), str(out_pt))
            continue
        claim_p = claim_dir / f"{job_id}.claim"
        try:
            fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} dev={device}\n".encode("utf-8"))
            os.close(fd)
        except FileExistsError:
            continue
        try:
            run_single_ankh3_lora_job(ds, job, args, device=device, out_dir=out_dir, ankh3_loader_fn=ankh3_loader_fn)
        finally:
            try:
                claim_p.unlink(missing_ok=True)
            except OSError:
                pass


def run_phase_lora(
    ds: V4Dataset,
    args: argparse.Namespace,
    devices: Sequence[str],
    out_dir: Path,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> None:
    jobs = build_ankh3_lora_job_list(args)
    if not jobs:
        print("[Phase2] No Ankh3 LoRA jobs requested.", flush=True)
        return

    if args.lora_worker_mode or ankh3_loader_fn is not None or len(devices) <= 1 or len(jobs) <= 1:
        if not args.lora_worker_mode:
            claim_dir = out_dir / "lora" / ".claims"
            if claim_dir.is_dir():
                for stale in claim_dir.glob("*.claim"):
                    stale.unlink(missing_ok=True)
        run_ankh3_lora_claim_queue_worker(
            ds, jobs, args, device=devices[0], out_dir=out_dir, ankh3_loader_fn=ankh3_loader_fn
        )
        return

    claim_dir = out_dir / "lora" / ".claims"
    if claim_dir.is_dir():
        for stale in claim_dir.glob("*.claim"):
            stale.unlink(missing_ok=True)

    n_workers = min(len(devices), len(jobs))
    print(f"\n=== [Phase2] Launching {n_workers} isolated GPU Ankh3 LoRA queue workers over {len(jobs)} jobs ===", flush=True)
    procs: List[Tuple[str, subprocess.Popen[bytes]]] = []
    script_path = Path(__file__).resolve()
    for wi in range(n_workers):
        dev_s = devices[wi]
        env = os.environ.copy()
        if dev_s.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = dev_s.split(":", 1)[1]
            child_dev = "cuda:0"
        else:
            child_dev = dev_s
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--phase", "lora",
            "--lora-worker-mode",
            "--v4-split-dir", str(args.v4_split_dir),
            "--out-dir", str(out_dir),
            "--model-id", str(args.model_id),
            "--ankh3-prefix", str(args.ankh3_prefix),
            "--devices", child_dev,
            "--oob-shards", str(args.oob_shards),
            "--folds", str(args.folds),
            "--gen-protocols", str(args.gen_protocols),
            "--lora-ranks", str(args.lora_ranks),
            "--lora-alpha-mode", str(args.lora_alpha_mode),
            "--lora-rslora-alpha", str(args.lora_rslora_alpha),
            "--lora-wise-alphas", str(args.lora_wise_alphas),
            "--lora-start-layer", str(args.lora_start_layer),
            "--lora-early-cutoff", str(args.lora_early_cutoff),
            "--lora-epochs", str(args.lora_epochs),
            "--lora-gen-epochs", str(args.lora_gen_epochs),
            "--lora-lr", str(args.lora_lr),
            "--lora-early-lr-mult", str(args.lora_early_lr_mult),
            "--lora-wd", str(args.lora_wd),
            "--lora-head-lr", str(args.lora_head_lr),
            "--lora-head-wd", str(args.lora_head_wd),
            "--lora-attn-dropout", str(args.lora_attn_dropout),
            "--lora-micro-batch-size", str(args.lora_micro_batch_size),
            "--lora-effective-batch-size", str(args.lora_effective_batch_size),
            "--lora-eval-batch-size", str(args.lora_eval_batch_size),
            "--lora-ckpt-every-n", str(args.lora_ckpt_every_n),
            "--lp-eos-weight", str(args.lp_eos_weight),
            "--crop-jitter-prob", str(args.crop_jitter_prob),
            "--seed", str(args.seed),
        ]
        if not args.resume:
            cmd.append("--no-resume")
        if args.skip_split_gate:
            cmd.append("--skip-split-gate")
        procs.append((dev_s, subprocess.Popen(cmd, env=env)))

    failures: List[Tuple[str, int]] = []
    alive = list(procs)
    while alive:
        next_alive = []
        for dev_s, proc in alive:
            rc = proc.poll()
            if rc is None:
                next_alive.append((dev_s, proc))
            elif rc != 0:
                failures.append((dev_s, rc))
        if failures:
            for _, p_rem in next_alive:
                try:
                    p_rem.terminate()
                except OSError:
                    pass
            for _, p_rem in next_alive:
                try:
                    p_rem.wait(timeout=10)
                except Exception:
                    p_rem.kill()
            raise RuntimeError(f"Ankh3 LoRA worker(s) failed: {failures}")
        alive = next_alive
        if alive:
            time.sleep(2.0)


# =============================================================================
# 5. Stage-C Unified `v4.4` Aggregation + Cross-Paradigm 4-Way Comparison
# =============================================================================

def _load_oof_tsv_column(tsv_path: Path, col_name: str, fold: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not tsv_path.is_file():
        return out
    with open(tsv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or col_name not in reader.fieldnames:
            return out
        idx_col = "v4_idx" if "v4_idx" in reader.fieldnames else "global_idx"
        for row in reader:
            if int(row["fold"]) != int(fold):
                continue
            raw = row.get(col_name, "")
            if raw != "":
                out[int(row[idx_col])] = float(raw)
    return out


def _evaluate_cross_paradigm_comparison(
    ds: V4Dataset,
    oob_shards: int,
    ankh_oof_by_fold: Dict[int, Dict[int, float]],
    ankh_oob_cal_by_fold: Dict[int, Dict[str, float]],
    folds: Sequence[int],
) -> Optional[Dict[str, Any]]:
    """If existing v4.4 ESM-2 Frozen, ESM-2 LoRA r=8, and ProGen3-3B Frozen OOF predictions exist on disk,
    compute matched-fold correlation matrix and leak-free OOB-Z 4-way blend lift."""
    if ds.split_version != "v4.4":
        return None
    p_esm_fr = ROUND2_DIR / "esm2_v44_head_export" / "oof_predictions_head_2x2.tsv"
    p_esm_lo = ROUND2_DIR / "esm2_v44_lora_all33" / "oof_predictions_esm2_v44.tsv"
    p_p3_fr = ROUND2_DIR / "progen3_3b_v44_frozen" / "oof_predictions_head_2x2.tsv"
    if not (p_esm_fr.is_file() and p_esm_lo.is_file() and p_p3_fr.is_file()):
        return None

    # Load OOB mu/sd from existing artifacts when present; fall back to test-fold natural z only if unavailable
    # (We always prefer true OOB calibration from `.pt` / `factorial_summary.json` / `checkpoints`.)
    def _oob_cal_from_pt(pt_path: Path, tag_key: Optional[str] = None) -> Optional[Tuple[float, float]]:
        if not pt_path.is_file():
            return None
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        for ck in ("oob_calibration", "bestep_oob_calibration"):
            if ck in obj and isinstance(obj[ck], dict):
                c = obj[ck]
                if "oob_nat_mean" in c and "oob_nat_std" in c:
                    return float(c["oob_nat_mean"]), float(c["oob_nat_std"])
                if "oob_mu" in c and "oob_sd" in c:
                    return float(c["oob_mu"]), float(c["oob_sd"])
        if "oob_nat_logits" in obj:
            arr = obj["oob_nat_logits"][tag_key] if isinstance(obj["oob_nat_logits"], dict) and tag_key else obj["oob_nat_logits"]
            vals = np.asarray(arr, dtype=np.float64)
            return float(np.mean(vals)), max(1e-8, float(np.std(vals)))
        return None

    per_fold_rows: Dict[int, Dict[str, Any]] = {}
    corrs_nat: Dict[str, List[float]] = defaultdict(list)
    corrs_syn: Dict[str, List[float]] = defaultdict(list)

    for fi in folds:
        if fi not in ankh_oof_by_fold:
            continue
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        ef = _load_oof_tsv_column(p_esm_fr, "L6+L32+L33_pc64__logit2", fi)
        el = _load_oof_tsv_column(p_esm_lo, "lora_r8_bestep", fi)
        p3 = _load_oof_tsv_column(p_p3_fr, "L4+L20+L23_pc64__logit2", fi)
        ak = ankh_oof_by_fold[fi]
        if not (ef and el and p3 and ak):
            continue

        nat_ids = sp.test_nat_global.tolist()
        all_syn_ids = [gi for c in sp.test_cells for gi in sp.test_syn_by_cell[c].tolist()]
        if not all(gi in ef and gi in el and gi in p3 and gi in ak for gi in nat_ids + all_syn_ids):
            continue

        # Fetch true OOB calibration (fallback: fold OOB from checkpoint or balanced test natural stats if ckpts not on Vast)
        cal_ef = _oob_cal_from_pt(ROUND2_DIR / "esm2_v44_head_export" / "checkpoints" / f"fold{fi}__L6+L32+L33_pc64__logit2_ckpt.pt")
        cal_el = _oob_cal_from_pt(ROUND2_DIR / "esm2_v44_lora_all33" / "lora" / f"main_r8_fold{fi}.pt", tag_key="bestep")
        cal_p3 = _oob_cal_from_pt(ROUND2_DIR / "progen3_3b_v44_frozen" / "checkpoints" / f"fold{fi}__L4+L20+L23_pc64__logit2_ckpt.pt")
        cal_ak_d = ankh_oob_cal_by_fold.get(fi)
        if cal_ak_d:
            cal_ak = (
                float(cal_ak_d["oob_nat_mean"] if "oob_nat_mean" in cal_ak_d else cal_ak_d["oob_mu"]),
                float(cal_ak_d["oob_nat_std"] if "oob_nat_std" in cal_ak_d else cal_ak_d["oob_sd"]),
            )
        else:
            cal_ak = None

        if cal_ef is None or cal_el is None or cal_p3 is None or cal_ak is None:
            raise RuntimeError(
                f"Missing strict OOB calibration for 4-way blend on fold {fi} "
                f"(ef={cal_ef is not None}, el={cal_el is not None}, p3={cal_p3 is not None}, ak={cal_ak is not None}); "
                f"refusing test-set fallback."
            )

        def _z(d_map: Dict[int, float], cal: Tuple[float, float]) -> Dict[int, float]:
            mu, sd = cal
            return {k: (v - mu) / max(1e-8, sd) for k, v in d_map.items()}

        z_ef = _z(ef, cal_ef)
        z_el = _z(el, cal_el)
        z_p3 = _z(p3, cal_p3)
        z_ak = _z(ak, cal_ak)

        arms = {"esm2_fr": z_ef, "esm2_lora": z_el, "progen3_fr": z_p3, "ankh3_lora": z_ak}
        for other in ("esm2_fr", "esm2_lora", "progen3_fr"):
            v_nat_a = np.array([arms["ankh3_lora"][i] for i in nat_ids], dtype=np.float64)
            v_nat_b = np.array([arms[other][i] for i in nat_ids], dtype=np.float64)
            v_syn_a = np.array([arms["ankh3_lora"][i] for i in all_syn_ids], dtype=np.float64)
            v_syn_b = np.array([arms[other][i] for i in all_syn_ids], dtype=np.float64)
            corrs_nat[other].append(float(np.corrcoef(v_nat_a, v_nat_b)[0, 1]))
            corrs_syn[other].append(float(np.corrcoef(v_syn_a, v_syn_b)[0, 1]))

        blend_specs = {
            "ESM2_Fr": (1.0, 0.0, 0.0, 0.0),
            "ESM2_LoRA_r8": (0.0, 1.0, 0.0, 0.0),
            "ProGen3_Fr": (0.0, 0.0, 1.0, 0.0),
            "Ankh3_LoRA_r8": (0.0, 0.0, 0.0, 1.0),
            "3Way_40_40_20": (0.40, 0.40, 0.20, 0.0),
            "4Way_Equal_25": (0.25, 0.25, 0.25, 0.25),
            "4Way_30_35_15_20": (0.30, 0.35, 0.15, 0.20),
            "4Way_30_30_20_20": (0.30, 0.30, 0.20, 0.20),
            "4Way_35_35_15_15": (0.35, 0.35, 0.15, 0.15),
        }
        fold_eval: Dict[str, Any] = {}
        for bname, (w1, w2, w3, w4) in blend_specs.items():
            nat_s = np.array([w1 * z_ef[i] + w2 * z_el[i] + w3 * z_p3[i] + w4 * z_ak[i] for i in nat_ids], dtype=np.float32)
            syn_d = {
                c: np.array([w1 * z_ef[i] + w2 * z_el[i] + w3 * z_p3[i] + w4 * z_ak[i] for i in sp.test_syn_by_cell[c].tolist()], dtype=np.float32)
                for c in sp.test_cells
            }
            m = sw.eval_fold_metrics_v4(ds, sp, syn_d, nat_s)
            fold_eval[bname] = {
                "cb_pauc2_bal": float(m["cb_pauc2_bal"]),
                "cb_tpr1_bal": float(m["cb_tpr1_bal"]),
                "cb_tpr1_maxst": float(m["cb_tpr1_maxst"]),
                "neutral_19": float(m["family_slices"]["neutral_19"]["cb_pauc2_bal"]),
                "non_esm_23": float(m["family_slices"]["non_esm_23"]["cb_pauc2_bal"]),
                "dark_fpr": float(m["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))),
            }
        per_fold_rows[fi] = fold_eval

    if not per_fold_rows:
        return None
    used_folds = sorted(per_fold_rows.keys())
    summary: Dict[str, Any] = {
        "matched_folds": used_folds,
        "correlations_vs_ankh3": {
            other: {
                "r_nat_mean": float(np.mean(corrs_nat[other])),
                "r_syn_mean": float(np.mean(corrs_syn[other])),
            }
            for other in ("esm2_fr", "esm2_lora", "progen3_fr")
            if corrs_nat[other]
        },
        "blends": {},
        "per_fold": per_fold_rows,
    }
    for bname in per_fold_rows[used_folds[0]].keys():
        summary["blends"][bname] = {
            k: float(np.mean([per_fold_rows[fi][bname][k] for fi in used_folds]))
            for k in ("cb_pauc2_bal", "cb_tpr1_bal", "cb_tpr1_maxst", "neutral_19", "non_esm_23", "dark_fpr")
        }
    return summary


def run_phase_aggregate(
    ds: V4Dataset,
    args: argparse.Namespace,
    out_dir: Path,
) -> Path:
    oob_shards = int(args.oob_shards)
    lp_dir = out_dir / "lp"
    lora_dir = out_dir / "lora"

    main_metrics: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    oof_logits: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    oob_cal_by_mode: Dict[str, Dict[int, Dict[str, float]]] = defaultdict(dict)
    lora_diags: Dict[str, Dict[str, Any]] = {}
    gen_metrics: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    def _record_oof(mode: str, fi: int, sp: V4Split, syn_d: Dict[str, np.ndarray], nat_s: np.ndarray) -> None:
        for gi, val in zip(sp.test_nat_global.tolist(), nat_s.tolist()):
            oof_logits[mode][fi][int(gi)] = float(val)
        for c in sp.test_cells:
            for gi, val in zip(sp.test_syn_by_cell[c].tolist(), syn_d[c].tolist()):
                oof_logits[mode][fi][int(gi)] = float(val)

    for pt_p in sorted(lp_dir.glob("main_fold*.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        fi = int(obj["fold"])
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        layout = obj["eval_layout"]
        lp = obj["pangram_lp"]
        syn_lp, nat_lp, sc_lp, nc_lp = sw.unpack_eval_logits(lp["ens_eval_logits"], layout)
        main_metrics["pangram_lp_ens3"][fi] = sw.eval_fold_metrics_v4(
            ds, sp, syn_lp, nat_lp, sc_lp, nc_lp, lp["ens_oob_nat_logits"]
        )
        _record_oof("pangram_lp_ens3", fi, sp, syn_lp, nat_lp)
        oob_cal_by_mode["pangram_lp_ens3"][fi] = _compute_oob_calibration(lp["ens_oob_nat_logits"], sp.oob_val_nat_strata)

    for pt_p in sorted(lora_dir.glob("main_r*_fold*.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        r = int(obj["rank"])
        fi = int(obj["fold"])
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        layout = obj["eval_layout"]

        for tag_key in ("bestep", "bestwise"):
            mode = f"lora_r{r}_{tag_key}"
            syn_l, nat_l, sc_l, nc_l = sw.unpack_eval_logits(obj["logits"][tag_key], layout)
            m_l = sw.eval_fold_metrics_v4(ds, sp, syn_l, nat_l, sc_l, nc_l, obj["oob_nat_logits"][tag_key])
            m_l["oob_cb_pauc2"] = float(obj["oob_metrics"][tag_key].get("oob_cb_pauc2", float("nan")))
            main_metrics[mode][fi] = m_l
            _record_oof(mode, fi, sp, syn_l, nat_l)
            oob_cal_by_mode[mode][fi] = obj.get(
                f"oob_calibration_{tag_key}",
                _compute_oob_calibration(obj["oob_nat_logits"][tag_key], sp.oob_val_nat_strata),
            )

        wise_eval_summary = []
        for wc in obj.get("wise_curve", []):
            syn_w, nat_w, _, _ = sw.unpack_eval_logits(wc["eval_logits"], layout)
            mw = sw.eval_fold_metrics_v4(ds, sp, syn_w, nat_w)
            wise_eval_summary.append(
                {
                    "alpha_tag": wc["alpha_tag"],
                    "alpha": float(wc["alpha"]),
                    "oob_cb_pauc2": float(wc["oob_metrics"].get("oob_cb_pauc2", float("nan"))),
                    "test_cb_pauc2_bal": float(mw["cb_pauc2_bal"]),
                    "test_cb_tpr1_bal": float(mw["cb_tpr1_bal"]),
                    "test_neutral19_pauc2_bal": float(mw["family_slices"]["neutral_19"]["cb_pauc2_bal"]),
                }
            )
        lora_diags[f"r{r}_fold{fi}"] = {
            "rank": r,
            "alpha": float(obj["alpha"]),
            "n_lora_params": int(obj["n_lora_params"]),
            "fold": fi,
            "best_epoch_1idx": int(obj["best_epoch_1idx"]),
            "bestwise_tag": str(obj["bestwise_tag"]),
            "bestwise_alpha": float(obj["bestwise_alpha"]),
            "spectrum": obj["bestep_spectrum"],
            "wise_curve": wise_eval_summary,
            "elapsed_sec": float(obj.get("elapsed_sec", 0.0)),
        }

    for pt_p in sorted(lp_dir.glob("gen_*_fold0.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        proto = str(obj["protocol"])
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        layout = obj["eval_layout"]
        lp = obj["pangram_lp"]
        syn_lp, nat_lp, _, _ = sw.unpack_eval_logits(lp["ens_eval_logits"], layout)
        gen_metrics[proto]["pangram_lp_ens3"] = sw.eval_fold_metrics_v4(
            ds, sp, syn_lp, nat_lp, oob_nat_scores=lp["ens_oob_nat_logits"]
        )

    for pt_p in sorted(lora_dir.glob("gen_r*_*_fold0.pt")):
        obj = torch.load(pt_p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(pt_p))
        r = int(obj["rank"])
        proto = str(obj["protocol"])
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        layout = obj["eval_layout"]
        for tag_key in ("bestep", "bestwise"):
            syn_l, nat_l, _, _ = sw.unpack_eval_logits(obj["logits"][tag_key], layout)
            gen_metrics[proto][f"lora_r{r}_{tag_key}"] = sw.eval_fold_metrics_v4(
                ds, sp, syn_l, nat_l, oob_nat_scores=obj["oob_nat_logits"][tag_key]
            )

    ordered_modes: List[str] = []
    if "pangram_lp_ens3" in main_metrics:
        ordered_modes.append("pangram_lp_ens3")
    for r in sorted({int(m.split("_")[1][1:]) for m in main_metrics if m.startswith("lora_r")}):
        for tk in ("bestep", "bestwise"):
            nm = f"lora_r{r}_{tk}"
            if nm in main_metrics:
                ordered_modes.append(nm)

    all_eval_folds = sorted({fi for m in main_metrics.values() for fi in m.keys()})
    matched_folds = sorted(
        set.intersection(*(set(main_metrics[m].keys()) for m in ordered_modes)) if ordered_modes else set()
    )
    matched_summary = {m: sw._mean_std_across_folds(main_metrics[m], matched_folds) for m in ordered_modes if matched_folds}

    # Optional 4-way cross-paradigm comparison against existing v4.4 arms (using OOB-selected bestwise arm)
    primary_lora_mode = next((m for m in reversed(ordered_modes) if m.endswith("_bestwise")), None)
    if primary_lora_mode is None:
        primary_lora_mode = next((m for m in reversed(ordered_modes) if m.endswith("_bestep")), None)
    cross_cmp = None
    if primary_lora_mode is not None and matched_folds:
        try:
            cross_cmp = _evaluate_cross_paradigm_comparison(
                ds=ds,
                oob_shards=oob_shards,
                ankh_oof_by_fold=oof_logits[primary_lora_mode],
                ankh_oob_cal_by_fold=oob_cal_by_mode[primary_lora_mode],
                folds=matched_folds,
            )
        except RuntimeError as exc:
            print(f"[Aggregate] Skipping 4-way cross-paradigm comparison: {exc}", flush=True)

    # Write OOF TSV (matching exact v4.4 `train_esm2_v44_sweep.py` schema)
    oof_tsv = out_dir / "oof_predictions_ankh3_v44.tsv"
    with open(oof_tsv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["v4_idx", "fold", "role", "cell_or_stratum", "arch", "conditioning", "wave"] + ordered_modes)
        for fi in all_eval_folds:
            sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
            for gi in sp.test_nat_global.tolist():
                row = [gi, fi, "bg_nat", ds.nat_strata[gi], "Natural", "natural", ds.waves[gi]]
                row.extend(f"{oof_logits[m][fi][gi]:.6f}" if gi in oof_logits[m].get(fi, {}) else "" for m in ordered_modes)
                w.writerow(row)
            for c in sp.test_cells:
                for gi in sp.test_syn_by_cell[c].tolist():
                    row = [gi, fi, "syn", c, ds.archs[gi], ds.conditionings[gi], ds.waves[gi]]
                    row.extend(f"{oof_logits[m][fi][gi]:.6f}" if gi in oof_logits[m].get(fi, {}) else "" for m in ordered_modes)
                    w.writerow(row)

    # Build report text
    lines: List[str] = [
        "=" * 140,
        f"ANKH3-LARGE ({args.model_id}, prefix={args.ankh3_prefix}) v4.4 ALL-LAYER ATTENTION-LoRA REPORT "
        f"(version={ds.split_version}, sha256={ds.split_sha256[:16]}..., oob_shards={oob_shards})",
        "=" * 140,
        "",
    ]

    if matched_folds:
        lines.append(f"1. MATCHED-FOLD COMPARISON (Folds={matched_folds}):")
        lines.append(
            f"  {'Mode':<22} | {'CB pA2(bal)':>13} | {'TPR@1(bal)':>12} | {'TPR@1(maxS)':>11} | "
            f"{'NonESM pA2':>10} | {'Neut19 pA2':>10} | {'Struct pA2':>10} | {'Homol pA2':>9} | {'DarkFPR':>7} | {'OOB->Te':>7}"
        )
        lines.append("  " + "-" * 134)
        for m in ordered_modes:
            ms = matched_summary[m]
            struct_vals = [float(main_metrics[m][f]["cond_pauc2_bal"].get("structure", float("nan"))) for f in matched_folds]
            homol_vals = [float(main_metrics[m][f]["cond_pauc2_bal"].get("homolog", float("nan"))) for f in matched_folds]
            dark_vals = [float(main_metrics[m][f]["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))) for f in matched_folds]
            lines.append(
                f"  {m:<22} | {ms['cb_pauc2_bal_mean']:.4f}±{ms['cb_pauc2_bal_std']:.4f} | "
                f"{ms['cb_tpr1_bal_mean'] * 100:5.2f}±{ms['cb_tpr1_bal_std'] * 100:4.2f}% | "
                f"{ms['cb_tpr1_maxst_mean'] * 100:10.2f}% | "
                f"{ms['non_esm_23_pauc2_bal_mean']:10.4f} | "
                f"{ms['neutral_19_pauc2_bal_mean']:10.4f} | "
                f"{float(np.nanmean(struct_vals)):10.4f} | "
                f"{float(np.nanmean(homol_vals)):9.4f} | "
                f"{float(np.nanmean(dark_vals)) * 100:6.2f}% | "
                f"{ms['realized_fpr_bal_at_oob1_mean'] * 100:6.2f}%"
            )
        lines.append("")

    if lora_diags:
        lines.append("2. ANKH3 ATTENTION-LoRA DIAGNOSTICS, SPECTRUM & WiSE-FT CURVES:")
        for k, d in sorted(lora_diags.items()):
            sp_d = d["spectrum"]
            lines.append(
                f"  {k:<12} | r={d['rank']} alpha={d['alpha']:.2f} params={d['n_lora_params']:,} "
                f"| bestep=ep{d['best_epoch_1idx']} bestwise={d['bestwise_tag']} "
                f"| erank={sp_d.get('erank', float('nan')):.2f} send/s1={sp_d.get('send_over_s1', float('nan')):.3f} "
                f"||dW||={sp_d.get('b_attn_norm', float('nan')):.2f} ({d['elapsed_sec']:.0f}s)"
            )
            wc_str = " | ".join(
                f"{w['alpha_tag']}: oob={w['oob_cb_pauc2']:.4f}/te={w['test_cb_pauc2_bal']:.4f}" for w in d["wise_curve"]
            )
            lines.append(f"    WiSE-FT: {wc_str}")
        lines.append("")

    if gen_metrics:
        lines.append("3. FOLD-0 GENERALIZATION PROTOCOLS (CB pAUC@2% bal / TPR@1% bal):")
        hdr = f"  {'Protocol':<28} | " + " | ".join(f"{m:<18}" for m in ordered_modes)
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for proto in sorted(gen_metrics.keys()):
            cells_s = []
            for m in ordered_modes:
                gm = gen_metrics[proto].get(m)
                cells_s.append(f"{gm['cb_pauc2_bal']:.4f} ({gm['cb_tpr1_bal'] * 100:4.1f}%)" if gm else "—")
            lines.append(f"  {proto:<28} | " + " | ".join(f"{c:<18}" for c in cells_s))
        lines.append("")

    if cross_cmp is not None:
        lines.append(f"4. CROSS-PARADIGM 4-WAY COMPARISON & LOGIT CORRELATIONS (Matched Folds={cross_cmp['matched_folds']}):")
        for other, cd in cross_cmp["correlations_vs_ankh3"].items():
            lines.append(f"  Ankh3-LoRA vs {other:<12} | r_nat = {cd['r_nat_mean']:.4f} | r_syn = {cd['r_syn_mean']:.4f}")
        lines.append("")
        lines.append(
            f"  {'Model / Blend':<22} | {'All31 pA2':>9} | {'Neut19':>8} | {'NonESM':>8} | {'TPR1(b)':>8} | {'TPR1(mS)':>8} | {'DarkFPR':>7}"
        )
        lines.append("  " + "-" * 86)
        for bname, bm in cross_cmp["blends"].items():
            lines.append(
                f"  {bname:<22} | {bm['cb_pauc2_bal']:9.4f} | {bm['neutral_19']:8.4f} | {bm['non_esm_23']:8.4f} | "
                f"{bm['cb_tpr1_bal'] * 100:7.2f}% | {bm['cb_tpr1_maxst'] * 100:7.2f}% | {bm['dark_fpr'] * 100:6.2f}%"
            )
        lines.append("")

    report_txt = out_dir / "sweep_report.txt"
    report_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary_json = out_dir / "sweep_summary.json"
    summary_payload = {
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "oob_shards": oob_shards,
        "backbone_kind": "ankh3_large",
        "model_id": str(args.model_id),
        "ankh3_prefix": str(args.ankh3_prefix),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "ordered_modes": ordered_modes,
        "all_eval_folds": all_eval_folds,
        "matched_folds": matched_folds,
        "main_summary_matched_folds": matched_summary,
        "main_per_fold": {m: {str(k): v for k, v in fd.items()} for m, fd in main_metrics.items()},
        "lora_diagnostics": lora_diags,
        "oob_calibration": {m: {str(k): v for k, v in cd.items()} for m, cd in oob_cal_by_mode.items()},
        "generalization_fold0": dict(gen_metrics),
        "cross_paradigm_comparison": cross_cmp,
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[Aggregate] Wrote:\n  - {report_txt}\n  - {summary_json}\n  - {oof_tsv}", flush=True)
    return report_txt


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ankh3-Large v4.4 All-Layer Attention-Only rsLoRA Runner")
    p.add_argument("--phase", choices=("all", "lp", "lora", "aggregate"), default="all")
    p.add_argument("--v4-split-dir", type=Path, default=V4_DIR_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=ROUND2_DIR / "ankh3_v44_lora")
    p.add_argument("--model-id", type=str, default=DEFAULT_ANKH3_MODEL_ID)
    p.add_argument("--ankh3-prefix", type=str, default="[NLU]", choices=("[NLU]", "[S2S]", "[NLG]"))
    p.add_argument("--devices", type=str, default="")
    p.add_argument("--oob-shards", type=int, default=1)
    p.add_argument("--folds", type=str, default="0")
    p.add_argument("--gen-protocols", type=str, default="")
    p.add_argument("--crop-jitter-prob", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--extract-batch-size", type=int, default=64)

    # Stage-A LP (exact parity with `esm2_v44_lora_all33` / `train_esm2_v44_sweep.py`)
    p.add_argument("--lp-seeds", type=int, default=3)
    p.add_argument("--lp-epochs", type=int, default=24)
    p.add_argument("--lp-batch-size", type=int, default=512)
    p.add_argument("--lp-lr", type=float, default=2e-3)
    p.add_argument("--lp-wd", type=float, default=3e-2)
    p.add_argument("--lp-eos-weight", type=float, default=0.35)

    # Stage-B All-Layer Attention-LoRA (exact parity with `esm2_v44_lora_all33`)
    p.add_argument("--lora-ranks", type=str, default="8")
    p.add_argument("--lora-alpha-mode", choices=("equal_r", "double_r", "rslora"), default="rslora")
    p.add_argument("--lora-rslora-alpha", type=float, default=4.0)
    p.add_argument("--lora-wise-alphas", type=str, default="0.35,0.50,0.65,0.80")
    p.add_argument("--lora-start-layer", type=int, default=1)
    p.add_argument("--lora-early-cutoff", type=int, default=16)
    p.add_argument("--lora-epochs", type=int, default=4)
    p.add_argument("--lora-gen-epochs", type=int, default=3)
    p.add_argument("--lora-lr", type=float, default=2.8e-4)
    p.add_argument("--lora-early-lr-mult", type=float, default=0.75)
    p.add_argument("--lora-wd", type=float, default=0.05)
    p.add_argument("--lora-head-lr", type=float, default=5e-5)
    p.add_argument("--lora-head-wd", type=float, default=3e-2)
    p.add_argument("--lora-attn-dropout", type=float, default=0.10)
    p.add_argument("--lora-micro-batch-size", type=int, default=16)
    p.add_argument("--lora-effective-batch-size", type=int, default=256)
    p.add_argument("--lora-eval-batch-size", type=int, default=64)
    p.add_argument("--lora-ckpt-every-n", type=int, default=2)

    p.add_argument("--smoke-test-hf", action="store_true")
    p.add_argument("--lora-worker-mode", action="store_true")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.set_defaults(resume=True)
    p.add_argument("--skip-split-gate", action="store_true")
    return p


def run_study(
    args: argparse.Namespace,
    ankh3_loader_fn: Optional[Callable[[str], Tuple[pld.Ankh3T5EncoderBackbone, pld.Ankh3BatchConverter]]] = None,
) -> None:
    if args.smoke_test_hf:
        devs = sw.resolve_devices(args.devices)
        run_hf_parity_smoke_test(
            model_id=str(args.model_id),
            prefix_token=str(args.ankh3_prefix),
            device=devs[0],
            lora_r=sw.parse_int_list(args.lora_ranks)[0],
            micro_batch_size=int(args.lora_micro_batch_size),
            ckpt_every_n=int(args.lora_ckpt_every_n),
        )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    need_views = args.phase in ("all", "lp", "lora")
    ds = load_v4_dataset(
        args.v4_split_dir,
        prepare_views=need_views,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=int(args.seed),
        verify_provenance=True,
    )
    if not args.skip_split_gate and not args.lora_worker_mode:
        run_pre_gpu_split_gate(args.v4_split_dir, oob_shards_count=int(args.oob_shards), ds=ds)
    devices = sw.resolve_devices(args.devices)
    if args.phase in ("all", "lp"):
        run_phase_lp(ds, args, devices=devices, out_dir=out_dir, ankh3_loader_fn=ankh3_loader_fn)
    if args.phase in ("all", "lora"):
        run_phase_lora(ds, args, devices=devices, out_dir=out_dir, ankh3_loader_fn=ankh3_loader_fn)
    if args.phase in ("all", "aggregate") and not args.lora_worker_mode:
        run_phase_aggregate(ds, args, out_dir=out_dir)


def main() -> None:
    args = build_arg_parser().parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
