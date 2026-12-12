#!/usr/bin/env python3
"""ESM-2 3B (`esm2_t36_3B_UR50D`) `v4.4` All-Layer (`L1..36`) Attention-Only rsLoRA Study.

Designed for strict apples-to-apples comparability with `ESM-2 650M` (`round2/esm2_v44_lora_all33/`),
`ESMC-600M` (`round2/esmc_600m_v44_lora/`), and `ESM-2 3B` Frozen (`round2/esm2_3b_v44_frozen/`):
  - Exact same `v4.4` split (`split_sha256` verified via `pre_gpu_split_gate.py`), `oob_shards = 1`,
    `pre_esm` construct normalization + N-10/C-5 trimming + 2aa context buffer, pair-synced
    `crop_jitter_prob = 0.35`, `seed = 42`.
  - Official `fair-esm` `esm2_t36_3B_UR50D` (`36` layers, `d_model = 2560`, `40` heads), patched with
    zero-materialization PyTorch SDPA (`patch_esm2_sdpa`) and cast to `bf16` on CUDA while keeping
    `RotaryEmbedding.inv_freq` strictly in FP32.
  - Exact same Stage-A LP (`lp_seeds = 3`, `lp_epochs = 24`, `lp_lr = 2e-3`, `lp_wd = 0.03`,
    `eos_weight = 0.35`, exact `w_gate == 0` LP-FT equivalence) and Stage-B Attention-Only rsLoRA
    (`q_proj, k_proj, v_proj, out_proj`, strictly ZERO FFN `fc1/fc2` or LayerNorm adapters,
    `L1..36`, bottom-1/3 `L1..12` `0.75x` early-layer LR taper matching ESM-2 650M's `11/33` &
    ESMC-600M's `12/36`, `r = 4` [`2.95M` params] & `r = 8` [`5.90M` params], `rslora alpha = 4*sqrt(r)`,
    `lr = 2.8e-4`, `head_lr = 5e-5`, `head_wd = 0.03`, `wd = 0.05`, `effective_batch_size = 256`,
    `micro_bs = 8`, `ckpt_every_n = 2`, `4` ep main / `3` ep gen, OOB-anchored
    `StratumNatQuantileTracker`, full WiSE-FT grid).
  - Self-contained checkpoint export (`bestep` + `bestwise` LoRA & head state dicts, `init_head_sd`,
    `oob_calibration`, `split_sha256`) on every main fold.
  - Full 5-way SOTA vs replacement vs 6-way & 7-way cross-paradigm OOB-Z comparison against
    `ESM2_650M_Fr`, `ESM2_650M_LoRA_r8`, `ProGen3_Fr`, `ESMC_Fr`, and `ESMC_LoRA_r8`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import math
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
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"
for _p in (ROUND2_DIR, V4_DIR_DEFAULT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import CANONICAL_AA_STR  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_esm2_3b_v44_frozen as e3f  # noqa: E402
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

DEFAULT_ESM2_3B_MODEL_ID = "esm2_t36_3B_UR50D"
DEFAULT_GEN_PROTOCOLS = (
    "loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,"
    "lofo_esm_lineage_strict,lofo_progen_lineage_strict"
)

_GFP_SEQ = (
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHM"
    "KQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADK"
    "QKNGIKVNFKIRHNIEDGSVQLADHYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK"
)
_UBIQ_SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


# =============================================================================
# 1. Pre-Flight ESM-2 3B Padding Invariance, Ubiquitin MLM & Backward Smoke Test
# =============================================================================

def run_esm2_3b_smoke_test(
    model_id: str = DEFAULT_ESM2_3B_MODEL_ID,
    device: str = "cuda:0",
    lora_r: int = 8,
    micro_batch_size: int = 8,
    ckpt_every_n: int = 2,
) -> Dict[str, Any]:
    """Verify `esm2_t36_3B_UR50D` loading, FP32 RoPE `inv_freq`, padding invariance, live Ubiquitin
    masked-LM biological sanity, and 3 consecutive mixed-length (499/380aa) padded `bf16` LoRA
    forward+backward steps with activation checkpointing (finite grads `L1..L36`, strictly zero
    FFN/LN/embed grads, zero VRAM leak).
    """
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[ESM2-3B SmokeTest] Loading {model_id!r} (include_lm_head=True) on {dev}...", flush=True)
    model, bc, aa20_ids, d_emb, n_layers = e3f.load_esm2_3b_backbone(
        model_id=model_id, device=str(dev), include_lm_head=True
    )
    assert n_layers >= 3 and d_emb >= 16 and len(aa20_ids) == 20
    if model_id == "esm2_t36_3B_UR50D":
        assert n_layers == 36 and d_emb == 2560, f"Unexpected ESM-2 3B shape: layers={n_layers}, d_emb={d_emb}"
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and isinstance(mod.inv_freq, torch.Tensor):
            assert mod.inv_freq.dtype == torch.float32, f"RoPE inv_freq drifted to {mod.inv_freq.dtype}!"
    print(f"[ESM2-3B SmokeTest] PASS: loaded layers={n_layers}, d_emb={d_emb}, FP32 RoPE inv_freq verified", flush=True)

    # 1. Padding invariance (unpadded solo B=1 vs padded pair B=2)
    short_seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV"
    amp_enabled = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    aa20_t = torch.tensor(aa20_ids, device=dev, dtype=torch.long)
    with torch.no_grad():
        _, _, tok_solo = bc([("short", short_seq)])
        _, _, tok_pair = bc([("gfp", _GFP_SEQ), ("short", short_seq)])
        tok_solo = tok_solo.to(dev)
        tok_pair = tok_pair.to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out_solo = model(tok_solo, repr_layers=[n_layers], return_contacts=False)
            out_pair = model(tok_pair, repr_layers=[n_layers], return_contacts=False)
        L_s = tok_solo.size(1)
        h_solo = out_solo["representations"][n_layers][0, :L_s].float()
        h_pair = out_pair["representations"][n_layers][1, :L_s].float()
        h_diff_t = (h_solo - h_pair).abs()
        pad_h_diff = float(h_diff_t.max().item())
        pad_h_mean = float(h_diff_t.mean().item())
        h_cos = F.cosine_similarity(h_solo, h_pair, dim=-1)
        pad_h_cos_min = float(h_cos.min().item())
        pad_h_cos_mean = float(h_cos.mean().item())
        lp_solo = F.log_softmax(out_solo["logits"][0, :L_s][:, aa20_t].float(), dim=-1)
        lp_pair = F.log_softmax(out_pair["logits"][1, :L_s][:, aa20_t].float(), dim=-1)
        p_diff_t = (lp_solo.exp() - lp_pair.exp()).abs()
        pad_p20_diff = float(p_diff_t.max().item())
        pad_p20_mean = float(p_diff_t.mean().item())
    if (
        pad_h_diff > 1.5e-1
        or pad_h_mean > 1e-2
        or pad_h_cos_min < 0.985
        or pad_h_cos_mean < 0.995
        or pad_p20_diff > 1.5e-1
        or pad_p20_mean > 1e-2
    ):
        raise AssertionError(
            f"ESM-2 3B padding invariance failed: h_max={pad_h_diff:.4e}, h_mean={pad_h_mean:.4e}, "
            f"h_cos_min={pad_h_cos_min:.6f}, h_cos_mean={pad_h_cos_mean:.6f}, "
            f"p20_max={pad_p20_diff:.4e}, p20_mean={pad_p20_mean:.4e}"
        )
    print(
        f"[ESM2-3B SmokeTest] PASS: padding invariance (h_max={pad_h_diff:.2e}, h_mean={pad_h_mean:.2e}, "
        f"h_cos_min={pad_h_cos_min:.6f}, h_cos_mean={pad_h_cos_mean:.6f}, p20_max={pad_p20_diff:.2e})",
        flush=True,
    )

    # 2. Live Ubiquitin 14-site masked-LM biological sanity
    with torch.no_grad():
        _, _, ubiq_tok = bc([("ubiq", _UBIQ_SEQ)])
        ubiq_tok = ubiq_tok.to(dev)
        mask_pos = list(range(5, 75, 5))
        masked_tok = ubiq_tok.clone()
        true_ids = ubiq_tok[0, mask_pos].clone()
        masked_tok[0, mask_pos] = int(model.mask_idx)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out_m = model(masked_tok, repr_layers=[], return_contacts=False)
        logits_m = out_m["logits"][0, mask_pos][:, aa20_t].float()
        lp_m = F.log_softmax(logits_m, dim=-1)
        id_to_20 = {int(tid): idx for idx, tid in enumerate(aa20_ids)}
        true_20 = torch.tensor([id_to_20[int(t)] for t in true_ids.tolist()], device=dev, dtype=torch.long)
        pred_20 = logits_m.argmax(dim=-1)
        ubiq_top1 = float((pred_20 == true_20).float().mean().item())
        ubiq_ppl = float(math.exp(-float(lp_m[torch.arange(len(mask_pos), device=dev), true_20].mean().item())))
    if ubiq_top1 < 0.70 or ubiq_ppl > 4.0 or not math.isfinite(ubiq_ppl):
        raise AssertionError(f"ESM-2 3B Ubiquitin MLM sanity FAILED: top1={ubiq_top1:.3f}, ppl={ubiq_ppl:.2f}")
    print(f"[ESM2-3B SmokeTest] PASS: Ubiquitin 14-site MLM sanity (top1={ubiq_top1 * 100:.1f}%, ppl={ubiq_ppl:.2f})", flush=True)

    # 3. Drop lm_head for Stage-B LoRA check and run 3 mixed-length (499/380aa) padded bf16 backward steps
    model.lm_head = None
    head = pld.UniversalPangramReadout(d_emb=d_emb, readout_mode="pooled_plus_eos").to(dev)
    alpha = sw.resolve_lora_alpha(lora_r, "rslora", rslora_alpha=4.0)
    det = pld.PangramBackboneLoRADetector(
        backbone_kind="esm2_3b",
        backbone=model,
        batch_converter=bc,
        head=head,
        lora_start_1idx=1,
        lora_end_1idx=n_layers,
        early_cutoff_1idx=max(1, n_layers // 3),
        lora_r=lora_r,
        lora_alpha=alpha,
        attn_dropout=0.10,
        ckpt_every_n=ckpt_every_n,
    ).to(dev)
    det.set_wise_scale_mult(1.0)
    det.set_mode_train(True)

    dummy_long = ("ACDEFGHIKLMNPQRSTVWY" * 25)[:499]
    dummy_short = ("MKTAYIAKQRQISFVKSHFS" * 20)[:380]
    bs_smoke = max(2, int(micro_batch_size))
    dummy_specs = [
        (dummy_long, dummy_long[2:-2], 3) if (i % 2 == 0) else (dummy_short, dummy_short[2:-2], 3)
        for i in range(bs_smoke)
    ]
    opt = torch.optim.AdamW([p for p in det.parameters() if p.requires_grad], lr=1e-4)

    mem_after_step: List[float] = []
    step_secs: List[float] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    for st_i in range(3):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        logits = det.forward_batch_specs(dummy_specs, device=dev, use_bf16_autocast=True)
        assert torch.isfinite(logits).all(), f"Non-finite logits at step {st_i}: {logits}"
        loss = logits.pow(2).mean()
        loss.backward()
        if st_i == 0:
            g0 = det.backbone.layers[0].self_attn.q_proj.lora_B.grad
            g_last = det.backbone.layers[-1].self_attn.out_proj.lora_B.grad
            assert g0 is not None and torch.isfinite(g0).all() and float(g0.abs().sum().item()) > 0.0, "Zero/NaN grad on L1!"
            assert g_last is not None and torch.isfinite(g_last).all() and float(g_last.abs().sum().item()) > 0.0, f"Zero/NaN grad on L{n_layers}!"
            assert det.backbone.embed_tokens.weight.grad is None, "embed_tokens leaked grad!"
            assert det.backbone.emb_layer_norm_after.weight.grad is None, "emb_layer_norm_after leaked grad!"
            for li, lyr in enumerate(det.backbone.layers):
                for p in list(lyr.fc1.parameters()) + list(lyr.fc2.parameters()):
                    assert not p.requires_grad and p.grad is None, f"FFN leaked grad on layer {li + 1}!"
                for ln_mod in (lyr.self_attn_layer_norm, lyr.final_layer_norm):
                    for p in ln_mod.parameters():
                        assert not p.requires_grad and p.grad is None, f"LayerNorm leaked grad on layer {li + 1}!"
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            mem_after_step.append(float(torch.cuda.memory_allocated(dev) / (1024.0 ** 3)))
        step_secs.append(time.time() - t0)

    peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)) if dev.type == "cuda" else 0.0
    if len(mem_after_step) >= 3 and (mem_after_step[2] - mem_after_step[1]) > 0.25:
        raise AssertionError(f"Possible VRAM leak across steps: {mem_after_step}")
    n_lora_params = int(sum(p.numel() for _, u in pld.iter_pangram_lora_units(det.backbone) for p in u.parameters() if p.requires_grad))
    # Rough projection: ~85k train views / bs_smoke micro-steps per epoch (avg len ~280aa vs 440aa smoke -> ~0.55x factor)
    est_ep_hr = (step_secs[-1] * (85000.0 / max(1, bs_smoke)) * 0.55) / 3600.0
    print(
        f"[ESM2-3B SmokeTest] PASS: 3x mixed-len padded bf16 LoRA (L1..{n_layers}, r={lora_r}, params={n_lora_params:,}, "
        f"bs={bs_smoke} 499/380aa, ckpt={ckpt_every_n}) | step2={step_secs[-1]:.2f}s | est_ep~{est_ep_hr:.2f}h "
        f"| peak_vram={peak_gb:.2f} GB | post_step_gb={[round(x, 2) for x in mem_after_step]} "
        f"| finite grads L1..L{n_layers}, 0 FFN/LN grads!",
        flush=True,
    )
    del det, model, head, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "pad_h_diff": pad_h_diff,
        "ubiq_top1": round(ubiq_top1, 4),
        "ubiq_ppl": round(ubiq_ppl, 3),
        "peak_vram_gb": round(peak_gb, 3),
        "step_sec": round(step_secs[-1], 3),
        "n_lora_params": n_lora_params,
    }


# =============================================================================
# 2. Fast Multi-GPU Frozen `H_last` Summary Extractor (Stage-A LP)
# =============================================================================

def extract_esm2_3b_hlast_summary_cache(
    ds: V4Dataset,
    devices: Sequence[str],
    model_id: str = DEFAULT_ESM2_3B_MODEL_ID,
    batch_size: int = 64,
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> sw.HLastSummaryCache:
    """Single-pass length-sorted frozen `H_last` (`L36`) summary extraction across 1+ GPUs.

    Produces exact `HLastSummaryCache` matching `train_esm2_v44_sweep.py` so Stage-A LP
    guarantees exact `w_gate == 0` LP-FT equivalence with live `PangramBackboneLoRADetector`.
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
            if esm2_loader_fn is not None:
                m_esm, bc = esm2_loader_fn(dev_s)
            else:
                m_esm, bc, _, _, _ = e3f.load_esm2_3b_backbone(model_id=model_id, device=dev_s, include_lm_head=False)
        d_emb = int(m_esm.embed_dim)
        n_layers = int(len(m_esm.layers))
        dummy_head = pld.UniversalPangramReadout(d_emb=d_emb, readout_mode="pooled_plus_eos").to(dev_s)
        det = pld.PangramBackboneLoRADetector(
            backbone_kind="esm2_3b",
            backbone=m_esm,
            batch_converter=bc,
            head=dummy_head,
            lora_start_1idx=n_layers + 1,  # 0 LoRA modules during pure frozen extraction
            lora_end_1idx=n_layers,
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

    all_order = np.argsort([len(sp[0]) for sp in view_specs])[::-1]
    batches = [all_order[st : st + batch_size] for st in range(0, N_tot, batch_size)]
    n_workers = len(workers)
    shards = [batches[wi::n_workers] for wi in range(n_workers)]
    progress = {"done": 0, "last_log": 0}
    prog_lock = threading.Lock()

    print(
        f"[ESM2-3B HLastCache] Streaming {N_tot:,} length-sorted views ({n_naturals:,} bg_nat, d={d_emb}, bs={batch_size}) "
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
                            f"[ESM2-3B HLastCache] streamed {progress['done']:,}/{N_tot:,} views ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                        progress["last_log"] = progress["done"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run_worker, wi) for wi in range(n_workers)]
        done_f, pending_f = concurrent.futures.wait(futs, return_when=concurrent.futures.FIRST_EXCEPTION)
        for f in done_f:
            f.result()
        for f in pending_f:
            f.result()

    workers.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[ESM2-3B HLastCache] Complete in {time.time() - t0:.1f}s.", flush=True)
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
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> None:
    """Extract ESM-2 3B frozen `H_last` summaries and train 3-seed Stage-A LP bundles for every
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

    hlast_cache = extract_esm2_3b_hlast_summary_cache(
        ds=ds,
        devices=devices,
        model_id=str(args.model_id),
        batch_size=int(args.extract_batch_size),
        esm2_loader_fn=esm2_loader_fn,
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
            tag=f"ESM2-3B-LP-main-f{fi}",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "backbone_kind": "esm2_3b",
                "model_id": str(args.model_id),
                "fold": fi,
                "protocol": "full",
                "d_emb": hlast_cache.d_emb,
                "init_head_sd": lp_bundle["init_head_sd"],
                "init_tau_nat": lp_bundle["init_tau_nat"],
                "best_seed_idx": lp_bundle["best_seed_idx"],
            },
            lp_init_dir / f"main_fold{fi}.pt",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "backbone_kind": "esm2_3b",
                "model_id": str(args.model_id),
                "fold": fi,
                "protocol": "full",
                "eval_layout": eval_layout,
                "eval_global": eval_global,
                "pangram_lp": lp_bundle,
            },
            lp_res_dir / f"main_fold{fi}.pt",
        )
        syn_lp, nat_lp, _, _ = sw.unpack_eval_logits(lp_bundle["ens_eval_logits"], eval_layout)
        m_lp = sw.eval_fold_metrics_v4(ds, sp, syn_lp, nat_lp, oob_nat_scores=lp_bundle["ens_oob_nat_logits"])
        print(
            f"[Phase1-LP main F{fi}] TEST CB pA2(bal)={m_lp['cb_pauc2_bal']:.4f} "
            f"TPR@1(bal)={m_lp['cb_tpr1_bal'] * 100:.2f}% "
            f"DarkFPR={m_lp['fpr_stratum_at_bal1'].get('DarkMatter_Metagenomic', float('nan')) * 100:.2f}%",
            flush=True,
        )

    for proto in need_gen:
        p_idx = gen_protos.index(proto)
        sp = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
        eval_global, eval_layout = sw.build_eval_view_layout(ds, sp, include_crops=False)
        lp_bundle = sw.train_lp_bundle_for_split(
            hlast_summary=hlast_cache,
            ds=ds,
            sp=sp,
            eval_global=eval_global,
            args=args,
            device=dev0,
            seed_base=int(args.seed) + 50000 + 307 * p_idx,
            tag=f"ESM2-3B-LP-{proto}-f0",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "backbone_kind": "esm2_3b",
                "model_id": str(args.model_id),
                "fold": 0,
                "protocol": proto,
                "d_emb": hlast_cache.d_emb,
                "init_head_sd": lp_bundle["init_head_sd"],
                "init_tau_nat": lp_bundle["init_tau_nat"],
                "best_seed_idx": lp_bundle["best_seed_idx"],
            },
            lp_init_dir / f"gen_{proto}_fold0.pt",
        )
        sw.atomic_torch_save(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "backbone_kind": "esm2_3b",
                "model_id": str(args.model_id),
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
# 4. Stage-B All-Layer (`L1..36`) Attention-Only rsLoRA + Self-Contained Checkpoint
# =============================================================================

def _compute_oob_calibration(oob_nat_logits: np.ndarray, oob_nat_strata: np.ndarray) -> Dict[str, float]:
    """Uniform unweighted OOB natural `(mean, std)` matching all other arms for OOB-Z blending,
    plus 25%/stratum balanced stats (`oob_nat_mean_bal`, `thr1_bal`, `thr2_bal`)."""
    logits = np.asarray(oob_nat_logits, dtype=np.float64)
    strata = np.asarray(oob_nat_strata, dtype=np.int64)
    mu_unw = float(np.mean(logits))
    sd_unw = max(1e-8, float(np.std(logits)))
    w = np.zeros_like(logits, dtype=np.float64)
    present = []
    for s_id in range(len(NAT_STRATA_ORDER)):
        m = strata == s_id
        if np.any(m):
            present.append(s_id)
    if not present:
        return {
            "oob_nat_mean": mu_unw,
            "oob_nat_std": sd_unw,
            "oob_nat_mean_bal": mu_unw,
            "oob_nat_std_bal": sd_unw,
            "thr1_bal": float(np.quantile(logits, 0.99)),
            "thr2_bal": float(np.quantile(logits, 0.98)),
        }
    for s_id in present:
        m = strata == s_id
        w[m] = 1.0 / (len(present) * float(np.sum(m)))
    w = w / float(np.sum(w))
    mu_bal = float(np.sum(w * logits))
    var_bal = float(np.sum(w * (logits - mu_bal) ** 2))
    sd_bal = max(1e-8, float(np.sqrt(max(0.0, var_bal))))
    order = np.argsort(logits)
    s_l = logits[order]
    cdf = np.cumsum(w[order])
    thr1 = float(s_l[min(len(s_l) - 1, int(np.searchsorted(cdf, 0.99)))])
    thr2 = float(s_l[min(len(s_l) - 1, int(np.searchsorted(cdf, 0.98)))])
    return {
        "oob_nat_mean": mu_unw,
        "oob_nat_std": sd_unw,
        "oob_nat_mean_bal": mu_bal,
        "oob_nat_std_bal": sd_bal,
        "thr1_bal": thr1,
        "thr2_bal": thr2,
    }


def _build_lora_job_specs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    folds = sw.parse_int_list(args.folds)
    # Queue highest rank first (e.g. r=8 before r=4) so primary rank finishes earliest on multi-GPU boxes
    ranks = sorted(sw.parse_int_list(args.lora_ranks), reverse=True)
    gen_ranks_raw = getattr(args, "lora_gen_ranks", "")
    gen_ranks = sorted(sw.parse_int_list(gen_ranks_raw), reverse=True) if str(gen_ranks_raw).strip() else ranks
    gen_protos = sw.parse_str_list(args.gen_protocols)
    jobs: List[Dict[str, Any]] = []
    for fi in folds:
        for r in ranks:
            jobs.append({"kind": "main", "fold": fi, "protocol": "full", "rank": r, "job_id": f"main_r{r}_fold{fi}"})
    for proto in gen_protos:
        for r in gen_ranks:
            jobs.append({"kind": "gen", "fold": 0, "protocol": proto, "rank": r, "job_id": f"gen_r{r}_{proto}_fold0"})
    return jobs


def run_single_esm2_3b_lora_job(
    ds: V4Dataset,
    job: Dict[str, Any],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> Path:
    t0 = time.time()
    oob_shards = int(args.oob_shards)
    kind = str(job["kind"])
    fi = int(job["fold"])
    proto = str(job["protocol"])
    rank = int(job["rank"])
    job_id = str(job["job_id"])
    alpha = sw.resolve_lora_alpha(rank, str(args.lora_alpha_mode), float(args.lora_rslora_alpha))
    wise_alphas = sw.parse_float_list(args.lora_wise_alphas)
    epochs = int(args.lora_epochs) if kind == "main" else int(args.lora_gen_epochs)

    lp_dir = out_dir / "lp_inits"
    lora_dir = out_dir / "lora"
    ckpt_dir = out_dir / "checkpoints"
    lora_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_pt = lora_dir / f"{job_id}.pt"

    sp = build_v4_split(ds, test_fold=fi, protocol=proto, oob_shards_count=oob_shards)
    eval_global, eval_layout = sw.build_eval_view_layout(ds, sp, include_crops=(kind == "main"))

    lp_file = lp_dir / (f"main_fold{fi}.pt" if kind == "main" else f"gen_{proto}_fold{fi}.pt")
    if not lp_file.is_file():
        raise FileNotFoundError(f"Missing Stage-A LP init {lp_file}! Run `--phase lp` (or `--phase all`) first.")
    lp_obj = torch.load(lp_file, map_location="cpu", weights_only=False)
    sw.verify_artifact_provenance(lp_obj, ds, oob_shards, str(lp_file))

    if esm2_loader_fn is not None:
        m_esm, bc = esm2_loader_fn(device)
    else:
        m_esm, bc, _, _, _ = e3f.load_esm2_3b_backbone(model_id=str(args.model_id), device=device, include_lm_head=False)
    d_emb = int(m_esm.embed_dim)
    n_layers = int(len(m_esm.layers))
    start_l = int(args.lora_start_layer) if int(args.lora_start_layer) > 0 else 1
    early_cut = int(args.lora_early_cutoff) if int(args.lora_early_cutoff) > 0 else max(1, n_layers // 3)

    head = pld.UniversalPangramReadout(
        d_emb=d_emb,
        eos_weight=float(args.lp_eos_weight),
        eos_dropout=0.25,
        readout_mode="pooled_plus_eos",
    ).to(device)
    det = pld.PangramBackboneLoRADetector(
        backbone_kind="esm2_3b",
        backbone=m_esm,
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
        f"\n=== [Phase2 {job_id} on {device}] ESM-2 3B ({args.model_id}) Pangram Attn-LoRA | "
        f"r={rank} alpha={alpha:.3f} (scaling={alpha / rank:.3f}, lora_params={n_lora_params:,}) | "
        f"layers={det.lora_start_1idx}..{det.lora_end_1idx} (early<={det.early_cutoff_1idx} x{args.lora_early_lr_mult}) | "
        f"ep={epochs} | lr={args.lora_lr} wd={args.lora_wd} "
        f"micro_bs={args.lora_micro_batch_size} ckpt={args.lora_ckpt_every_n} ===",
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
                "backbone_kind": "esm2_3b",
                "model_id": str(args.model_id),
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
            "backbone_kind": "esm2_3b",
            "model_id": str(args.model_id),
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
            "best_epoch_1idx": best_ep,
            "bestwise_epoch_1idx": bw_ep,
            "bestwise_alpha": bw_alpha,
            "bestwise_tag": str(bw["tag"]),
            "bestep_spectrum": res.bestep_spectrum,
            "logits": logits_by_tag,
            "oob_nat_logits": oob_nat_by_tag,
            "oob_nat_strata": sp.oob_val_nat_strata,
            "oob_metrics": oob_metrics_by_tag,
            "oob_calibration_bestep": oob_cal_bestep,
            "oob_calibration_bestwise": oob_cal_bestwise,
            "wise_curve": wise_curve,
            "elapsed_sec": float(time.time() - t0),
        },
        out_pt,
    )

    syn_b, nat_b, _, _ = sw.unpack_eval_logits(logits_by_tag["bestep"], eval_layout)
    m_b = sw.eval_fold_metrics_v4(ds, sp, syn_b, nat_b, oob_nat_scores=oob_nat_by_tag["bestep"])
    syn_w, nat_w, _, _ = sw.unpack_eval_logits(logits_by_tag["bestwise"], eval_layout)
    m_w = sw.eval_fold_metrics_v4(ds, sp, syn_w, nat_w, oob_nat_scores=oob_nat_by_tag["bestwise"])
    print(
        f"[Phase2 {job_id} DONE in {time.time() - t0:.0f}s] "
        f"bestep(ep{best_ep}) pA2={m_b['cb_pauc2_bal']:.4f} TPR1={m_b['cb_tpr1_bal'] * 100:.2f}% | "
        f"bestwise({bw['tag']}) pA2={m_w['cb_pauc2_bal']:.4f} TPR1={m_w['cb_tpr1_bal'] * 100:.2f}% | "
        f"DarkFPR={m_b['fpr_stratum_at_bal1'].get('DarkMatter_Metagenomic', float('nan')) * 100:.2f}%",
        flush=True,
    )

    del det, m_esm, head, init_head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_pt


def _try_claim_job(claim_dir: Path, job_id: str) -> Optional[Path]:
    claim_p = claim_dir / f"{job_id}.claim"
    try:
        fd = os.open(str(claim_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"pid={os.getpid()} ts={time.time():.3f}\n")
        return claim_p
    except FileExistsError:
        return None


def _verify_lora_artifact_meta(
    obj: Dict[str, Any],
    ds: V4Dataset,
    oob_shards: int,
    path_str: str,
    job: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    sw.verify_artifact_provenance(obj, ds, oob_shards, path_str)
    if obj.get("model_id") and str(obj["model_id"]) != str(args.model_id):
        raise ValueError(f"Model mismatch in {path_str}: got {obj.get('model_id')!r}, expected {args.model_id!r}")
    if int(obj["rank"]) != int(job["rank"]):
        raise ValueError(f"Rank mismatch in {path_str}: got {obj['rank']}, expected {job['rank']}")
    if int(obj["fold"]) != int(job["fold"]):
        raise ValueError(f"Fold mismatch in {path_str}: got {obj['fold']}, expected {job['fold']}")
    if str(obj["protocol"]) != str(job["protocol"]):
        raise ValueError(f"Protocol mismatch in {path_str}: got {obj['protocol']!r}, expected {job['protocol']!r}")
    exp_ep = int(args.lora_epochs) if str(job["kind"]) == "main" else int(args.lora_gen_epochs)
    if int(obj["epochs"]) != exp_ep:
        raise ValueError(f"Epochs mismatch in {path_str}: got {obj['epochs']}, expected {exp_ep}")
    exp_alpha = sw.resolve_lora_alpha(int(job["rank"]), str(args.lora_alpha_mode), float(args.lora_rslora_alpha))
    if abs(float(obj["alpha"]) - float(exp_alpha)) > 1e-4:
        raise ValueError(f"Alpha mismatch in {path_str}: got {obj['alpha']}, expected {exp_alpha}")


def _lora_job_is_complete(job: Dict[str, Any], lora_dir: Path, ckpt_dir: Path) -> bool:
    job_id = str(job["job_id"])
    out_pt = lora_dir / f"{job_id}.pt"
    if not out_pt.is_file():
        return False
    if str(job["kind"]) == "main":
        ckpt_p = ckpt_dir / f"{job_id}_ckpt.pt"
        if not ckpt_p.is_file():
            return False
    return True


def run_esm2_3b_lora_claim_queue_worker(
    ds: V4Dataset,
    jobs: List[Dict[str, Any]],
    args: argparse.Namespace,
    device: str,
    out_dir: Path,
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> None:
    oob_shards = int(args.oob_shards)
    lora_dir = out_dir / "lora"
    ckpt_dir = out_dir / "checkpoints"
    claim_dir = lora_dir / ".claims"
    claim_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        job_id = str(job["job_id"])
        out_pt = lora_dir / f"{job_id}.pt"
        if args.resume and _lora_job_is_complete(job, lora_dir, ckpt_dir):
            _verify_lora_artifact_meta(torch.load(out_pt, map_location="cpu", weights_only=False), ds, oob_shards, str(out_pt), job, args)
            continue
        claim_p = _try_claim_job(claim_dir, job_id)
        if claim_p is None:
            continue
        try:
            if args.resume and _lora_job_is_complete(job, lora_dir, ckpt_dir):
                _verify_lora_artifact_meta(torch.load(out_pt, map_location="cpu", weights_only=False), ds, oob_shards, str(out_pt), job, args)
                continue
            run_single_esm2_3b_lora_job(ds, job, args, device=device, out_dir=out_dir, esm2_loader_fn=esm2_loader_fn)
        except Exception:
            try:
                claim_p.unlink(missing_ok=True)
            except Exception:
                pass
            raise


def run_phase_lora(
    ds: V4Dataset,
    args: argparse.Namespace,
    devices: Sequence[str],
    out_dir: Path,
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> None:
    oob_shards = int(args.oob_shards)
    lora_dir = out_dir / "lora"
    ckpt_dir = out_dir / "checkpoints"
    claim_dir = lora_dir / ".claims"
    lora_dir.mkdir(parents=True, exist_ok=True)
    claim_dir.mkdir(parents=True, exist_ok=True)

    if not args.lora_worker_mode:
        for stale in claim_dir.glob("*.claim"):
            stale.unlink(missing_ok=True)

    all_jobs = _build_lora_job_specs(args)
    pending: List[Dict[str, Any]] = []
    for job in all_jobs:
        p_out = lora_dir / f"{job['job_id']}.pt"
        if args.resume and _lora_job_is_complete(job, lora_dir, ckpt_dir):
            _verify_lora_artifact_meta(torch.load(p_out, map_location="cpu", weights_only=False), ds, oob_shards, str(p_out), job, args)
            print(f"[Phase2-Resume] Skipping completed {job['job_id']}", flush=True)
        else:
            pending.append(job)

    if not pending:
        print("[Phase2] All requested LoRA jobs already complete and provenance-verified.", flush=True)
        return

    if args.lora_worker_mode or len(devices) <= 1 or len(pending) <= 1 or esm2_loader_fn is not None:
        run_esm2_3b_lora_claim_queue_worker(ds, pending, args, device=devices[0], out_dir=out_dir, esm2_loader_fn=esm2_loader_fn)
        return

    n_workers = min(len(devices), len(pending))
    print(f"=== [Phase2] Launching {n_workers} isolated GPU ESM-2 3B LoRA workers over {len(pending)} jobs ===", flush=True)
    procs: List[Tuple[str, subprocess.Popen]] = []
    for dev_s in devices[:n_workers]:
        env = dict(os.environ)
        if dev_s.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = dev_s.split(":", 1)[1]
            child_dev = "cuda:0"
        else:
            child_dev = dev_s
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--phase", "lora", "--lora-worker-mode", "--skip-split-gate",
            "--v4-split-dir", str(args.v4_split_dir),
            "--out-dir", str(out_dir),
            "--model-id", str(args.model_id),
            "--devices", child_dev,
            "--oob-shards", str(args.oob_shards),
            "--folds", str(args.folds),
            "--gen-protocols", str(args.gen_protocols),
            "--crop-jitter-prob", str(args.crop_jitter_prob),
            "--seed", str(args.seed),
            "--lp-eos-weight", str(args.lp_eos_weight),
            "--lora-ranks", str(args.lora_ranks),
            "--lora-gen-ranks", str(args.lora_gen_ranks),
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
        ]
        if not args.resume:
            cmd.append("--no-resume")
        procs.append((dev_s, subprocess.Popen(cmd, env=env)))

    failed_rc: Optional[Tuple[str, int]] = None
    while procs:
        still_running: List[Tuple[str, subprocess.Popen]] = []
        for dev_s, proc in procs:
            rc = proc.poll()
            if rc is None:
                still_running.append((dev_s, proc))
            elif rc != 0 and failed_rc is None:
                failed_rc = (dev_s, rc)
        if failed_rc is not None:
            for _d, p in still_running:
                try:
                    p.terminate()
                except Exception:
                    pass
            for _d, p in still_running:
                try:
                    p.wait(timeout=15)
                except Exception:
                    p.kill()
            raise RuntimeError(f"ESM-2 3B LoRA worker on {failed_rc[0]} exited with rc={failed_rc[1]}!")
        procs = still_running
        if procs:
            time.sleep(2.0)


# =============================================================================
# 5. Phase-3 Aggregation + 5-Way SOTA vs 6-Way & 7-Way Cross-Paradigm Comparison
# =============================================================================

def _load_oof_tsv_column(tsv_path: Path, col_name: str, fold: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not tsv_path.is_file():
        return out
    with open(tsv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or col_name not in reader.fieldnames:
            return out
        for row in reader:
            if int(row["fold"]) != int(fold):
                continue
            v_str = row.get(col_name, "").strip()
            if v_str:
                out[int(row["v4_idx"])] = float(v_str)
    return out


def _detect_single_oof_col(tsv_path: Path) -> Optional[str]:
    if not tsv_path.is_file():
        return None
    meta = {"v4_idx", "fold", "role", "cell_or_stratum", "arch", "conditioning", "wave"}
    with open(tsv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            return None
        cols = [c for c in reader.fieldnames if c not in meta]
        return cols[0] if cols else None


def _oob_cal_from_pt(pt_path: Path, tag_key: Optional[str] = None) -> Optional[Tuple[float, float]]:
    if not pt_path.is_file():
        return None
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    cal = obj.get("oob_calibration")
    if isinstance(cal, dict):
        mu = cal.get("oob_nat_mean", cal.get("oob_mu", cal.get("mean_bal", cal.get("mu"))))
        sd = cal.get("oob_nat_std", cal.get("oob_sd", cal.get("std_bal", cal.get("sd"))))
        if mu is not None and sd is not None:
            return float(mu), max(1e-8, float(sd))
    if tag_key is not None and isinstance(obj.get("oob_nat_logits"), dict) and tag_key in obj["oob_nat_logits"]:
        vals = np.asarray(obj["oob_nat_logits"][tag_key], dtype=np.float64)
        return float(np.mean(vals)), max(1e-8, float(np.std(vals)))
    return None


def _evaluate_cross_paradigm_comparison(
    ds: V4Dataset,
    oob_shards: int,
    esm2_3b_lora_oof_by_fold: Dict[int, Dict[int, float]],
    esm2_3b_lora_oob_cal_by_fold: Dict[int, Dict[str, float]],
    folds: Sequence[int],
    primary_lora_mode: str,
    esm2_3b_frozen_dir: Path,
    baseline_root: Path = ROUND2_DIR,
) -> Optional[Dict[str, Any]]:
    """Strict uniform unweighted OOB-Z calibrated cross-paradigm comparison against the full
    5-Way SOTA (`ESM2_650M_Fr`, `ESM2_650M_LoRA_r8`, `ProGen3_Fr`, `ESMC_Fr`, `ESMC_LoRA_r8`),
    testing both direct 650M->3B replacements and additive 6-way / 7-way blends."""
    p_esm_fr = baseline_root / "esm2_v44_head_export" / "oof_predictions_head_2x2.tsv"
    p_esm_lo = baseline_root / "esm2_v44_lora_all33" / "oof_predictions_esm2_v44.tsv"
    p_p3_fr = baseline_root / "progen3_3b_v44_frozen" / "oof_predictions_head_2x2.tsv"
    p_ec_fr = baseline_root / "esmc_600m_v44_frozen" / "oof_predictions_head_2x2.tsv"
    p_ec_lo = baseline_root / "esmc_600m_v44_lora" / "oof_predictions_esmc_lora_v44.tsv"
    if not (p_esm_fr.is_file() and p_esm_lo.is_file() and p_p3_fr.is_file() and p_ec_fr.is_file() and p_ec_lo.is_file()):
        return None

    lora_tag = "bestwise" if primary_lora_mode.endswith("_bestwise") else "bestep"
    esm2_650m_lora_col = f"lora_r8_{lora_tag}"
    esmc_lora_col = f"lora_r8_{lora_tag}"
    p_e3_fr = esm2_3b_frozen_dir / "oof_predictions_head_2x2.tsv"
    e3_fr_col = _detect_single_oof_col(p_e3_fr)

    per_fold_rows: Dict[int, Dict[str, Any]] = {}
    corrs_nat_lora: Dict[str, List[float]] = defaultdict(list)
    corrs_syn_lora: Dict[str, List[float]] = defaultdict(list)
    corrs_nat_fr: Dict[str, List[float]] = defaultdict(list)
    corrs_syn_fr: Dict[str, List[float]] = defaultdict(list)
    has_e3_fr_all = True

    for fi in folds:
        if fi not in esm2_3b_lora_oof_by_fold:
            continue
        sp = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        ef = _load_oof_tsv_column(p_esm_fr, "L6+L32+L33_pc64__logit2", fi)
        el = _load_oof_tsv_column(p_esm_lo, esm2_650m_lora_col, fi)
        p3 = _load_oof_tsv_column(p_p3_fr, "L4+L20+L23_pc64__logit2", fi)
        ecf = _load_oof_tsv_column(p_ec_fr, "L6+L35+L36_pc64__logit2", fi)
        ecl = _load_oof_tsv_column(p_ec_lo, esmc_lora_col, fi)
        e3l = esm2_3b_lora_oof_by_fold[fi]
        if not (ef and el and p3 and ecf and ecl and e3l):
            continue

        nat_ids = sp.test_nat_global.tolist()
        all_syn_ids = [gi for c in sp.test_cells for gi in sp.test_syn_by_cell[c].tolist()]
        if not all(gi in ef and gi in el and gi in p3 and gi in ecf and gi in ecl and gi in e3l for gi in nat_ids + all_syn_ids):
            continue

        cal_ef = _oob_cal_from_pt(baseline_root / "esm2_v44_head_export" / "checkpoints" / f"fold{fi}__L6+L32+L33_pc64__logit2_ckpt.pt")
        cal_el = _oob_cal_from_pt(baseline_root / "esm2_v44_lora_all33" / "lora" / f"main_r8_fold{fi}.pt", tag_key=lora_tag)
        cal_p3 = _oob_cal_from_pt(baseline_root / "progen3_3b_v44_frozen" / "checkpoints" / f"fold{fi}__L4+L20+L23_pc64__logit2_ckpt.pt")
        cal_ecf = _oob_cal_from_pt(baseline_root / "esmc_600m_v44_frozen" / "checkpoints" / f"fold{fi}__L6+L35+L36_pc64__logit2_ckpt.pt")
        cal_ecl = _oob_cal_from_pt(baseline_root / "esmc_600m_v44_lora" / "lora" / f"main_r8_fold{fi}.pt", tag_key=lora_tag)
        cal_e3l_d = esm2_3b_lora_oob_cal_by_fold.get(fi)
        cal_e3l = (
            (float(cal_e3l_d["oob_nat_mean"]), float(cal_e3l_d["oob_nat_std"]))
            if cal_e3l_d and "oob_nat_mean" in cal_e3l_d
            else None
        )
        if any(c is None for c in (cal_ef, cal_el, cal_p3, cal_ecf, cal_ecl, cal_e3l)):
            raise RuntimeError(
                f"Missing strict OOB calibration for cross-paradigm blend on fold {fi} "
                f"(ef={cal_ef is not None}, el={cal_el is not None}, p3={cal_p3 is not None}, "
                f"ecf={cal_ecf is not None}, ecl={cal_ecl is not None}, e3l={cal_e3l is not None}); "
                f"refusing test-set fallback."
            )

        e3f_oof = _load_oof_tsv_column(p_e3_fr, e3_fr_col, fi) if e3_fr_col else {}
        cal_e3f = (
            _oob_cal_from_pt(esm2_3b_frozen_dir / "checkpoints" / f"fold{fi}__{e3_fr_col}_ckpt.pt")
            if e3_fr_col
            else None
        )
        use_e3f = bool(e3f_oof and cal_e3f is not None and all(gi in e3f_oof for gi in nat_ids + all_syn_ids))
        if not use_e3f:
            has_e3_fr_all = False

        def _z(d_map: Dict[int, float], cal: Tuple[float, float]) -> Dict[int, float]:
            mu, sd = cal
            return {k: (v - mu) / max(1e-8, sd) for k, v in d_map.items()}

        assert cal_ef and cal_el and cal_p3 and cal_ecf and cal_ecl and cal_e3l
        z_ef = _z(ef, cal_ef)
        z_el = _z(el, cal_el)
        z_p3 = _z(p3, cal_p3)
        z_ecf = _z(ecf, cal_ecf)
        z_ecl = _z(ecl, cal_ecl)
        z_e3l = _z(e3l, cal_e3l)
        z_e3f = _z(e3f_oof, cal_e3f) if (use_e3f and cal_e3f is not None) else None

        arms: Dict[str, Dict[int, float]] = {
            "esm2_650m_fr": z_ef,
            "esm2_650m_lora": z_el,
            "progen3_fr": z_p3,
            "esmc_fr": z_ecf,
            "esmc_lora": z_ecl,
            "esm2_3b_lora": z_e3l,
        }
        if z_e3f is not None:
            arms["esm2_3b_fr"] = z_e3f

        for other in ("esm2_650m_fr", "esm2_650m_lora", "progen3_fr", "esmc_fr", "esmc_lora", "esm2_3b_fr"):
            if other not in arms:
                continue
            va_n = np.array([arms["esm2_3b_lora"][i] for i in nat_ids], dtype=np.float64)
            vb_n = np.array([arms[other][i] for i in nat_ids], dtype=np.float64)
            va_s = np.array([arms["esm2_3b_lora"][i] for i in all_syn_ids], dtype=np.float64)
            vb_s = np.array([arms[other][i] for i in all_syn_ids], dtype=np.float64)
            corrs_nat_lora[other].append(float(np.corrcoef(va_n, vb_n)[0, 1]))
            corrs_syn_lora[other].append(float(np.corrcoef(va_s, vb_s)[0, 1]))
        if z_e3f is not None:
            for other in ("esm2_650m_fr", "esm2_650m_lora", "progen3_fr", "esmc_fr", "esmc_lora"):
                va_n = np.array([arms["esm2_3b_fr"][i] for i in nat_ids], dtype=np.float64)
                vb_n = np.array([arms[other][i] for i in nat_ids], dtype=np.float64)
                va_s = np.array([arms["esm2_3b_fr"][i] for i in all_syn_ids], dtype=np.float64)
                vb_s = np.array([arms[other][i] for i in all_syn_ids], dtype=np.float64)
                corrs_nat_fr[other].append(float(np.corrcoef(va_n, vb_n)[0, 1]))
                corrs_syn_fr[other].append(float(np.corrcoef(va_s, vb_s)[0, 1]))

        _prim_parts = primary_lora_mode.split("_")
        _e3l_label = (
            f"ESM2_3B_LoRA_{_prim_parts[1]}" if (len(_prim_parts) >= 2 and _prim_parts[1].startswith("r")) else "ESM2_3B_LoRA"
        )
        # Weight tuples: (esm2_650m_fr, esm2_650m_lora, progen3_fr, esmc_lora, esmc_fr, esm2_3b_lora, esm2_3b_fr)
        blend_specs: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
            "ESM2_650M_Fr": (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "ESM2_650M_LoRA_r8": (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "ProGen3_Fr": (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            "ESMC_Fr": (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            "ESMC_LoRA_r8": (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            _e3l_label: (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            "5Way_SOTA_20_25_15_20_20": (0.20, 0.25, 0.15, 0.20, 0.20, 0.0, 0.0),
            "5Way_Replace_ESM2LoRA": (0.20, 0.0, 0.15, 0.20, 0.20, 0.25, 0.0),
            "6Way_Add_3BLoRA_Equal": (1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 0.0),
        }
        if z_e3f is not None:
            blend_specs.update(
                {
                    "ESM2_3B_Fr": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                    "2Way_ESM2_3B_50_50": (0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 0.50),
                    "5Way_Replace_ESM2Fr": (0.0, 0.25, 0.15, 0.20, 0.20, 0.0, 0.20),
                    "5Way_Replace_Both_ESM2": (0.0, 0.0, 0.15, 0.20, 0.20, 0.25, 0.20),
                    "6Way_Add_3BFr_Equal": (1 / 6, 1 / 6, 1 / 6, 1 / 6, 1 / 6, 0.0, 1 / 6),
                    "7Way_Equal": (1 / 7, 1 / 7, 1 / 7, 1 / 7, 1 / 7, 1 / 7, 1 / 7),
                    "7Way_Balanced": (0.10, 0.10, 0.10, 0.20, 0.20, 0.15, 0.15),
                }
            )

        fold_eval: Dict[str, Any] = {}
        for bname, (w1, w2, w3, w4, w5, w6, w7) in blend_specs.items():
            def _mix(idx: int) -> float:
                s = w1 * z_ef[idx] + w2 * z_el[idx] + w3 * z_p3[idx] + w4 * z_ecl[idx] + w5 * z_ecf[idx] + w6 * z_e3l[idx]
                if w7 != 0.0 and z_e3f is not None:
                    s += w7 * z_e3f[idx]
                return s

            nat_s = np.array([_mix(i) for i in nat_ids], dtype=np.float32)
            syn_d = {
                c: np.array([_mix(i) for i in sp.test_syn_by_cell[c].tolist()], dtype=np.float32)
                for c in sp.test_cells
            }
            m = sw.eval_fold_metrics_v4(ds, sp, syn_d, nat_s)
            fold_eval[bname] = {
                "cb_pauc2_bal": float(m["cb_pauc2_bal"]),
                "cb_tpr1_bal": float(m["cb_tpr1_bal"]),
                "cb_tpr1_maxst": float(m["cb_tpr1_maxst"]),
                "neutral_19": float(m["family_slices"]["neutral_19"]["cb_pauc2_bal"]),
                "non_esm_23": float(m["family_slices"]["non_esm_23"]["cb_pauc2_bal"]),
                "struct_pauc2": float(m["cond_pauc2_bal"].get("structure", float("nan"))),
                "homol_pauc2": float(m["cond_pauc2_bal"].get("homolog", float("nan"))),
                "dark_fpr": float(m["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))),
            }
        per_fold_rows[fi] = fold_eval

    if not per_fold_rows:
        return None
    used_folds = sorted(per_fold_rows.keys())
    summary: Dict[str, Any] = {
        "matched_folds": used_folds,
        "primary_lora_mode": primary_lora_mode,
        "esm2_650m_lora_mode": esm2_650m_lora_col,
        "esmc_lora_mode": esmc_lora_col,
        "oob_z_mode": "unweighted_uniform",
        "esm2_3b_frozen_col": e3_fr_col if has_e3_fr_all else None,
        "correlations_vs_esm2_3b_lora": {
            other: {"r_nat_mean": float(np.mean(corrs_nat_lora[other])), "r_syn_mean": float(np.mean(corrs_syn_lora[other]))}
            for other in ("esm2_650m_fr", "esm2_650m_lora", "progen3_fr", "esmc_fr", "esmc_lora", "esm2_3b_fr")
            if corrs_nat_lora[other]
        },
        "correlations_vs_esm2_3b_fr": {
            other: {"r_nat_mean": float(np.mean(corrs_nat_fr[other])), "r_syn_mean": float(np.mean(corrs_syn_fr[other]))}
            for other in ("esm2_650m_fr", "esm2_650m_lora", "progen3_fr", "esmc_fr", "esmc_lora")
            if corrs_nat_fr[other]
        },
        "blends": {},
        "per_fold": per_fold_rows,
    }
    common_bnames = [b for b in per_fold_rows[used_folds[0]].keys() if all(b in per_fold_rows[f] for f in used_folds)]
    for bname in common_bnames:
        summary["blends"][bname] = {
            k: float(np.mean([per_fold_rows[fi][bname][k] for fi in used_folds]))
            for k in ("cb_pauc2_bal", "cb_tpr1_bal", "cb_tpr1_maxst", "neutral_19", "non_esm_23", "struct_pauc2", "homol_pauc2", "dark_fpr")
        }
    return summary


def _select_primary_lora_mode(
    ordered_modes: Sequence[str],
    main_metrics: Dict[str, Dict[int, Dict[str, Any]]],
) -> Optional[str]:
    """Select the primary ESM-2 3B LoRA mode strictly by fold coverage first, then highest mean OOB CB pAUC@2%."""
    cands = [m for m in ordered_modes if m.startswith("lora_r") and m.endswith("_bestwise") and main_metrics.get(m)]
    if not cands:
        cands = [m for m in ordered_modes if m.startswith("lora_r") and m.endswith("_bestep") and main_metrics.get(m)]
    if not cands:
        return None
    max_n_folds = max(len(main_metrics[m]) for m in cands)
    top_cov = [m for m in cands if len(main_metrics[m]) == max_n_folds]

    def _oob_score(m: str) -> float:
        vals = [float(fm.get("oob_cb_pauc2", float("nan"))) for fm in main_metrics[m].values()]
        finite = [v for v in vals if math.isfinite(v)]
        return float(np.mean(finite)) if finite else -1.0

    return max(top_cov, key=_oob_score)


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
    full_fold_modes = [m for m in ordered_modes if all_eval_folds and set(all_eval_folds).issubset(set(main_metrics[m].keys()))]
    full_fold_summary = (
        {m: sw._mean_std_across_folds(main_metrics[m], all_eval_folds) for m in full_fold_modes}
        if (len(all_eval_folds) > len(matched_folds) and full_fold_modes)
        else {}
    )

    primary_lora_mode = _select_primary_lora_mode(ordered_modes, main_metrics)
    primary_folds = sorted(main_metrics[primary_lora_mode].keys()) if primary_lora_mode is not None else []
    cross_cmp = None
    if primary_lora_mode is not None and primary_folds:
        cross_cmp = _evaluate_cross_paradigm_comparison(
            ds=ds,
            oob_shards=oob_shards,
            esm2_3b_lora_oof_by_fold=oof_logits[primary_lora_mode],
            esm2_3b_lora_oob_cal_by_fold=oob_cal_by_mode[primary_lora_mode],
            folds=primary_folds,
            primary_lora_mode=primary_lora_mode,
            esm2_3b_frozen_dir=Path(args.esm2_3b_frozen_dir),
        )

    oof_tsv = out_dir / "oof_predictions_esm2_3b_lora_v44.tsv"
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

    lines: List[str] = [
        "=" * 144,
        f"ESM-2 3B ({args.model_id}) v4.4 ALL-LAYER ATTENTION-LoRA REPORT "
        f"(version={ds.split_version}, sha256={ds.split_sha256[:16]}..., oob_shards={oob_shards})",
        "=" * 144,
        "",
    ]

    def _append_main_table(title: str, modes_use: Sequence[str], folds_use: Sequence[int], summ_map: Dict[str, Any]) -> None:
        lines.append(f"{title} (Folds={list(folds_use)}):")
        lines.append(
            f"  {'Mode':<22} | {'OOB pA2':>7} | {'CB pA2(bal)':>13} | {'TPR@1(bal)':>12} | {'TPR@1(maxS)':>11} | "
            f"{'NonESM pA2':>10} | {'Neut19 pA2':>10} | {'Struct pA2':>10} | {'Homol pA2':>9} | {'DarkFPR':>7} | {'OOB->Te':>7}"
        )
        lines.append("  " + "-" * 144)
        for m in modes_use:
            ms = summ_map[m]
            oob_vals = [float(main_metrics[m][f].get("oob_cb_pauc2", float("nan"))) for f in folds_use]
            oob_s = f"{float(np.nanmean(oob_vals)):7.4f}" if any(math.isfinite(v) for v in oob_vals) else "      —"
            struct_vals = [float(main_metrics[m][f]["cond_pauc2_bal"].get("structure", float("nan"))) for f in folds_use]
            homol_vals = [float(main_metrics[m][f]["cond_pauc2_bal"].get("homolog", float("nan"))) for f in folds_use]
            dark_vals = [float(main_metrics[m][f]["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))) for f in folds_use]
            lines.append(
                f"  {m:<22} | {oob_s} | {ms['cb_pauc2_bal_mean']:.4f}±{ms['cb_pauc2_bal_std']:.4f} | "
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

    if full_fold_summary:
        _append_main_table("1a. FULL-FOLD SUMMARY", full_fold_modes, all_eval_folds, full_fold_summary)
    if matched_folds:
        tbl_lbl = "1b. MATCHED-FOLD COMPARISON" if full_fold_summary else "1. MATCHED-FOLD COMPARISON"
        _append_main_table(tbl_lbl, ordered_modes, matched_folds, matched_summary)

    if lora_diags:
        lines.append("2. ESM-2 3B ATTENTION-LoRA DIAGNOSTICS, SPECTRUM & WiSE-FT CURVES:")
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
        loao_present = [p for p in ("loao_Dayhoff", "loao_EvoDiff", "loao_PoET-2", "loao_ProtMamba") if p in gen_metrics]
        if len(loao_present) >= 2:
            lines.append("  " + "-" * (len(hdr) - 2))
            mean_cells = []
            for m in ordered_modes:
                p2_vals = [gen_metrics[p][m]["cb_pauc2_bal"] for p in loao_present if m in gen_metrics[p]]
                tp_vals = [gen_metrics[p][m]["cb_tpr1_bal"] for p in loao_present if m in gen_metrics[p]]
                if len(p2_vals) == len(loao_present):
                    mean_cells.append(f"{float(np.mean(p2_vals)):.4f} ({float(np.mean(tp_vals)) * 100:4.1f}%)")
                else:
                    mean_cells.append("—")
            lines.append(f"  {f'LOAO-{len(loao_present)} Mean':<28} | " + " | ".join(f"{c:<18}" for c in mean_cells))
        lines.append("")

    if cross_cmp is not None:
        lines.append(
            f"4. CROSS-PARADIGM 5-WAY SOTA vs REPLACEMENT, 6-WAY & 7-WAY COMPARISON "
            f"(Matched Folds={cross_cmp['matched_folds']}, ESM2-3B-LoRA={cross_cmp.get('primary_lora_mode')}, "
            f"ESM2-3B-Fr={cross_cmp.get('esm2_3b_frozen_col')}):"
        )
        for other, cd in cross_cmp["correlations_vs_esm2_3b_lora"].items():
            lines.append(f"  ESM2-3B-LoRA vs {other:<15} | r_nat = {cd['r_nat_mean']:.4f} | r_syn = {cd['r_syn_mean']:.4f}")
        for other, cd in cross_cmp.get("correlations_vs_esm2_3b_fr", {}).items():
            lines.append(f"  ESM2-3B-Fr   vs {other:<15} | r_nat = {cd['r_nat_mean']:.4f} | r_syn = {cd['r_syn_mean']:.4f}")
        lines.append("")
        lines.append(
            f"  {'Model / Blend':<26} | {'All31 pA2':>9} | {'Neut19':>8} | {'NonESM':>8} | "
            f"{'Struct':>8} | {'Homol':>7} | {'TPR1(b)':>8} | {'TPR1(mS)':>8} | {'DarkFPR':>7}"
        )
        lines.append("  " + "-" * 109)
        for bname, bm in cross_cmp["blends"].items():
            lines.append(
                f"  {bname:<26} | {bm['cb_pauc2_bal']:9.4f} | {bm['neutral_19']:8.4f} | {bm['non_esm_23']:8.4f} | "
                f"{bm['struct_pauc2']:8.4f} | {bm['homol_pauc2']:7.4f} | "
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
        "backbone_kind": "esm2_3b",
        "model_id": str(args.model_id),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "ordered_modes": ordered_modes,
        "primary_lora_mode": primary_lora_mode,
        "all_eval_folds": all_eval_folds,
        "matched_folds": matched_folds,
        "main_summary_full_folds": full_fold_summary,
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
    p = argparse.ArgumentParser(description="ESM-2 3B v4.4 All-Layer Attention-Only rsLoRA Runner")
    p.add_argument("--phase", choices=("all", "lp", "lora", "aggregate"), default="all")
    p.add_argument("--v4-split-dir", type=Path, default=V4_DIR_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=ROUND2_DIR / "esm2_3b_v44_lora")
    p.add_argument("--esm2-3b-frozen-dir", type=Path, default=ROUND2_DIR / "esm2_3b_v44_frozen")
    p.add_argument("--model-id", type=str, default=DEFAULT_ESM2_3B_MODEL_ID)
    p.add_argument("--devices", type=str, default="")
    p.add_argument("--oob-shards", type=int, default=1)
    p.add_argument("--folds", type=str, default="0")
    p.add_argument("--gen-protocols", type=str, default="")
    p.add_argument("--crop-jitter-prob", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--extract-batch-size", type=int, default=64)

    # Stage-A LP (exact parity with ESM-2 650M & ESMC-600M)
    p.add_argument("--lp-seeds", type=int, default=3)
    p.add_argument("--lp-epochs", type=int, default=24)
    p.add_argument("--lp-batch-size", type=int, default=512)
    p.add_argument("--lp-lr", type=float, default=2e-3)
    p.add_argument("--lp-wd", type=float, default=3e-2)
    p.add_argument("--lp-eos-weight", type=float, default=0.35)

    # Stage-B All-Layer Attention-LoRA (r=4 [2.95M] & r=8 [5.90M], exact rsLoRA recipe)
    p.add_argument("--lora-ranks", type=str, default="4,8")
    p.add_argument("--lora-gen-ranks", type=str, default="", help="Optional rank subset for gen protocols (empty = --lora-ranks)")
    p.add_argument("--lora-alpha-mode", choices=("equal_r", "double_r", "rslora"), default="rslora")
    p.add_argument("--lora-rslora-alpha", type=float, default=4.0)
    p.add_argument("--lora-wise-alphas", type=str, default="0.35,0.50,0.65,0.80")
    p.add_argument("--lora-start-layer", type=int, default=1)
    p.add_argument("--lora-early-cutoff", type=int, default=12)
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
    p.add_argument("--lora-eval-batch-size", type=int, default=32)
    p.add_argument("--lora-ckpt-every-n", type=int, default=4)

    p.add_argument("--smoke-test-esm2-3b", action="store_true")
    p.add_argument("--lora-worker-mode", action="store_true")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.set_defaults(resume=True)
    p.add_argument("--skip-split-gate", action="store_true")
    return p


def run_study(
    args: argparse.Namespace,
    esm2_loader_fn: Optional[Callable[[str], Tuple[Any, Any]]] = None,
) -> None:
    if args.smoke_test_esm2_3b:
        devs = sw.resolve_devices(args.devices)
        run_esm2_3b_smoke_test(
            model_id=str(args.model_id),
            device=devs[0],
            lora_r=max(sw.parse_int_list(args.lora_ranks)),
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
        run_phase_lp(ds, args, devices=devices, out_dir=out_dir, esm2_loader_fn=esm2_loader_fn)
    if args.phase in ("all", "lora"):
        run_phase_lora(ds, args, devices=devices, out_dir=out_dir, esm2_loader_fn=esm2_loader_fn)
    if args.phase in ("all", "aggregate") and not args.lora_worker_mode:
        run_phase_aggregate(ds, args, out_dir=out_dir)


def main() -> None:
    args = build_arg_parser().parse_args()
    run_study(args)


if __name__ == "__main__":
    main()
