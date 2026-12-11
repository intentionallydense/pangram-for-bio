#!/usr/bin/env python3
"""ESMC-600M (`biohub/ESMC-600M`) `v4.4` Frozen Multi-Layer Selection + Strict Fold-Local Export & Gen Evaluation.

Designed for strict apples-to-apples comparability with ESM-2 650M (`esm2_v44_layer_ablation` +
`esm2_v44_head_2x2` + `esm2_v44_head_export`) and ProGen3-3B Frozen (`progen3_3b_v44_frozen`):
  - Exact same `v4.4` split (`split_sha256` verified via `pre_gpu_split_gate.py`), `oob_shards = 1`,
    `pre_esm` construct normalization + N-10/C-5 trimming + 2aa buffer, `crop_jitter_prob = 0.35`, `seed = 42`.
  - Exact 8-point fractional depth grid on 36-layer `ESMC-600M`:
      `[6, 13, 20, 26, 30, 33, 35, 36]` (matching ESM-2's `[6, 12, 18, 24, 27, 30, 32, 33]` / 33).
  - Exact Stage-1 Fold-0 OOB greedy 1 -> 2 -> 3 layer selection (`raw_pcs`, `32` PCs/layer, 2 seeds,
    strictly `basis_exclude_folds=(0,)`).
  - Exact Stage-2 `V27CleanPerTokenDetector(d_in=222, d_model=128)` (`pc64 + geom + lm_head/logit2`,
    3 seeds/fold) with strict fold-local `basis_exclude_folds=(fi,)` and full self-contained
    checkpoints (`preprocessor` + `oob_calibration` + `seed_state_dicts`).
  - Bidirectional MLM `lm_head` log-probabilities at the exact interior positions `tok_off : tok_off + L_i`
    (zero causal shift needed, matching ESM-2 1-to-1).
  - Length-sorted batching during frozen extraction (zero mathematical change, ~2x throughput).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

from common import CANONICAL_AA_STR  # noqa: E402
import pangram_lora_detector as pld  # noqa: E402
import train_esm2_v44_head_2x2 as h2  # noqa: E402
import train_esm2_v44_layer_ablation as ab  # noqa: E402
import train_esm2_v44_sweep as sw  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from v4_split.v4_split_loader import (  # noqa: E402
    V4Dataset,
    build_v4_split,
    load_v4_dataset,
)

V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"

DEFAULT_ESMC_MODEL_ID = "biohub/ESMC-600M"
DEFAULT_ESMC_LAYERS = "6,13,20,26,30,33,35,36"
DEFAULT_GEN_PROTOCOLS = (
    "loao_Dayhoff,loao_EvoDiff,loao_PoET-2,loao_ProtMamba,"
    "lofo_esm_lineage_strict,lofo_progen_lineage_strict,loco_homolog_strict"
)


# =============================================================================
# 1. ESMC Backbone Loader + Multi-Layer Compressed Cache
# =============================================================================

def _default_esmc_loader(
    model_id: str,
    device: str,
) -> Tuple[pld.ESMCBackbone, pld.ESMCBatchConverter, List[int], int, int]:
    """Load `ESMCBackbone` (with `lm_head`, `bf16` on CUDA, `fp32` LayerNorms) + `ESMCBatchConverter`,
    returning `(model, batch_converter, aa20_tok_ids, d_emb, n_layers)`."""
    model, bc = pld.load_esmc_backbone_pretrained(
        model_id_or_dir=model_id,
        device=device,
        include_lm_head=True,
    )
    aa20_ids = [int(bc.vocab[aa]) for aa in CANONICAL_AA_STR]
    return model, bc, aa20_ids, int(model.embed_dim), int(model.n_layers)


@torch.no_grad()
def _esmc_forward_aligned(
    model: pld.ESMCBackbone,
    bc: pld.ESMCBatchConverter,
    batch_specs: Sequence[Tuple[str, str, int]],
    sl: Sequence[int],
    aa20_idx_t: torch.Tensor,
    device: torch.device,
    verify_alignment: bool = False,
) -> Tuple[Dict[int, List[torch.Tensor]], List[torch.Tensor], List[np.ndarray]]:
    """Run ESMC forward pass on `batch_specs`, returning aligned interior token representations
    `{layer: [Tensor(L_i, d_emb), ...]}`, normalized 20-AA MLM log-probabilities
    `[Tensor(L_i, 20), ...]`, and `aa_np_list`."""
    batch_pairs = [(f"x_{k}", sp[0]) for k, sp in enumerate(batch_specs)]
    _, _, b_toks = bc(batch_pairs)
    b_toks = b_toks.to(device, non_blocking=True)
    attn_mask = b_toks.ne(model.pad_idx)

    out = model.forward_hidden(
        input_ids=b_toks,
        attention_mask=attn_mask,
        split_idx=model.n_layers,
        ckpt_every_n=0,
        use_bf16_autocast=True,
        repr_layers=sl,
        return_logits=True,
    )
    assert isinstance(out, dict)
    reps_all = out["representations"]
    logits_20 = out["logits"][:, :, aa20_idx_t].float()
    lp20_all = F.log_softmax(logits_20, dim=-1)

    reps_out: Dict[int, List[torch.Tensor]] = {int(l): [] for l in sl}
    lp20_out: List[torch.Tensor] = []
    aa_np_out: List[np.ndarray] = []

    for k, (_s_esm, s_int, tok_off) in enumerate(batch_specs):
        L_i = len(s_int)
        st = int(tok_off)
        en = st + L_i
        aa_np = np.array([base.AA_TO_ID[ch] for ch in s_int], dtype=np.int64)
        aa_np_out.append(aa_np)

        if verify_alignment and L_i > 0:
            exp_toks = aa20_idx_t[torch.from_numpy(aa_np).to(device)]
            got_toks = b_toks[k, st:en]
            assert torch.equal(got_toks, exp_toks), (
                f"ESMC alignment mismatch: exp={exp_toks[:8].tolist()} got={got_toks[:8].tolist()}"
            )

        lp20_out.append(lp20_all[k, st:en])
        for l in sl:
            reps_out[int(l)].append(reps_all[int(l)][k, st:en].float())

    return reps_out, lp20_out, aa_np_out


@torch.no_grad()
def extract_esmc_multilayer_cache(
    ds: V4Dataset,
    layers: Sequence[int],
    model_id: str = DEFAULT_ESMC_MODEL_ID,
    device: str = "cuda:0",
    batch_size: int = 128,
    k_basis: int = 128,
    samples_per_nat: int = 20,
    basis_n_nat: int = 1200,
    basis_exclude_folds: Sequence[int] = (0,),
    seed: int = 42,
    esmc_loader_fn: Optional[Callable[[str, str], Tuple[Any, Any, List[int], int, int]]] = None,
) -> ab.MultiLayerTokenCache:
    """Two-pass ESMC multi-layer extraction returning the exact `MultiLayerTokenCache` schema
    used by ESM-2 & ProGen3 `v4.4` so every downstream PCA/head/eval routine is 100% identical."""
    assert ds.view_specs is not None, "ds must be loaded with prepare_views=True!"
    sl = sorted(int(l) for l in layers)
    pairs = [(sl[i], sl[j]) for i in range(len(sl)) for j in range(i + 1, len(sl))]
    specs = ds.view_specs
    N_tot = len(specs)
    n_naturals = int(np.sum(np.array(ds.roles) == "bg_nat"))
    assert n_naturals > 0 and all(ds.roles[i] == "bg_nat" for i in range(n_naturals))
    l_max = max(len(sp[1]) for sp in specs)

    dev_t = torch.device(device)
    if dev_t.type == "cuda":
        torch.cuda.set_device(dev_t)
    t0 = time.time()

    loader = esmc_loader_fn or _default_esmc_loader
    model, bc, aa20_ids, d_emb, n_layers = loader(model_id, device)
    for l in sl:
        if l < 1 or l > n_layers:
            raise ValueError(f"Requested ESMC layer {l} out of range [1, {n_layers}]")
    aa20_idx_t = torch.tensor(aa20_ids, device=dev_t, dtype=torch.long)

    # Pass 1: fit unsupervised orthonormal compression basis B_l strictly excluding `basis_exclude_folds`
    excl = set(int(f) for f in basis_exclude_folds)
    cand = [
        i
        for i in range(n_naturals)
        if ds.nat_strata[i] == "Pre2021_InDist" and int(ds.folds[i]) not in excl
    ]
    if len(cand) < 100:
        cand = [i for i in range(n_naturals) if int(ds.folds[i]) not in excl]
    rng = np.random.default_rng(seed)
    chosen_basis = sorted(
        rng.choice(cand, size=min(int(basis_n_nat), len(cand)), replace=False).tolist(),
        key=lambda idx: len(specs[idx][0]),
    )
    print(
        f"[ESMC MultiLayer] Pass 1 ({model_id}): fitting {k_basis}d bases "
        f"for layers {sl} on {len(chosen_basis):,} Pre2021_InDist naturals (excl folds={sorted(excl)})...",
        flush=True,
    )

    p1_toks: Dict[int, List[torch.Tensor]] = {l: [] for l in sl}
    p1_aa: List[torch.Tensor] = []
    p1_aa_sum: Dict[int, torch.Tensor] = {l: torch.zeros((20, d_emb), dtype=torch.float64) for l in sl}
    p1_aa_cnt = torch.zeros(20, dtype=torch.float64)
    first_batch_verified = False

    for st in range(0, len(chosen_basis), batch_size):
        b_idx = chosen_basis[st : st + batch_size]
        b_specs = [specs[i] for i in b_idx]
        reps_b, _, aa_np_b = _esmc_forward_aligned(
            model=model,
            bc=bc,
            batch_specs=b_specs,
            sl=sl,
            aa20_idx_t=aa20_idx_t,
            device=dev_t,
            verify_alignment=not first_batch_verified,
        )
        first_batch_verified = True
        for k, _si in enumerate(b_idx):
            aa_np = aa_np_b[k]
            L_i = len(aa_np)
            if L_i == 0:
                continue
            aa_t = torch.from_numpy(aa_np).to(dtype=torch.long)
            p1_aa_cnt.index_add_(0, aa_t, torch.ones(L_i, dtype=torch.float64))
            n_pick = min(L_i, 16)
            pick = np.linspace(0, L_i - 1, num=n_pick, dtype=np.int64)
            p1_aa.append(aa_t[pick])
            for l in sl:
                tl = reps_b[l][k].cpu()
                p1_aa_sum[l].index_add_(0, aa_t, tl.double())
                p1_toks[l].append(tl[pick])

    B_by_layer: Dict[int, torch.Tensor] = {}
    mu_ref_by_layer: Dict[int, torch.Tensor] = {}
    k_eff_by_layer: Dict[int, int] = {}
    aa_cat_d = torch.cat(p1_aa, dim=0).to(dev_t, dtype=torch.long)
    for l in sl:
        mu_ref = (p1_aa_sum[l] / p1_aa_cnt.clamp(min=1.0).unsqueeze(1)).float()
        mu_ref_by_layer[l] = mu_ref
        mu_ref_d = mu_ref.to(dev_t, dtype=torch.float32)
        X = torch.cat(p1_toks[l], dim=0).to(dev_t, dtype=torch.float32)
        # Exact `train_esm2_v44_layer_ablation.py` basis: AA-center tokens, take top SVD dirs,
        # and QR-orthonormalize `[mu_ref; Vt_top]` so `mu_ref[0..19] \subset span(B_l)`!
        mat_c = X - mu_ref_d[aa_cat_d]
        mat_cm = mat_c - mat_c.mean(dim=0, keepdim=True)
        _, S_l, Vt_l = torch.linalg.svd(mat_cm, full_matrices=False)
        k_svd = max(16, int(k_basis) - 20)
        cand_dirs = torch.cat([mu_ref_d, Vt_l[:k_svd]], dim=0).T.contiguous()
        Q_l, _ = torch.linalg.qr(cand_dirs, mode="reduced")
        k_eff = min(int(k_basis), int(Q_l.size(1)))
        B_l_d = Q_l[:, :k_eff].contiguous()
        B_l = B_l_d.detach().cpu().float()
        proj_c = (mat_cm @ B_l_d) @ B_l_d.T
        var_cap = float((proj_c.pow(2).sum() / mat_cm.pow(2).sum().clamp(min=1e-8)).item())
        mu_res = float((mu_ref_d - (mu_ref_d @ B_l_d) @ B_l_d.T).norm().item())
        B_by_layer[l] = B_l
        k_eff_by_layer[l] = k_eff
        print(
            f"[ESMC MultiLayer]   L{l:02d}: k={k_eff}, Pass-1 AA-centered var = {var_cap * 100:.2f}%, "
            f"||P_perp(mu_ref)|| = {mu_res:.2e}",
            flush=True,
        )
        del X, mat_c, mat_cm, S_l, Vt_l, cand_dirs, Q_l, B_l_d, proj_c
    del p1_toks, p1_aa, p1_aa_sum, aa_cat_d
    if dev_t.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 2: stream all N_tot views in length-sorted order
    coef_by_layer: Dict[int, torch.Tensor] = {
        l: torch.zeros((N_tot, l_max, k_eff_by_layer[l]), dtype=torch.float16) for l in sl
    }
    res_sq_by_layer: Dict[int, torch.Tensor] = {l: torch.zeros((N_tot, l_max), dtype=torch.float32) for l in sl}
    step_ref_sq_by_layer: Dict[int, torch.Tensor] = {l: torch.zeros((N_tot, l_max), dtype=torch.float32) for l in sl}
    dot_c_ref: Dict[Tuple[int, int], torch.Tensor] = {
        p: torch.zeros((N_tot, l_max), dtype=torch.float32) for p in pairs
    }
    lp20_cpu = torch.zeros((N_tot, l_max, 20), dtype=torch.float16)
    aa_cpu = torch.zeros((N_tot, l_max), dtype=torch.uint8)
    mask_cpu = torch.zeros((N_tot, l_max), dtype=torch.bool)

    nat_aa_sum: Dict[int, torch.Tensor] = {l: torch.zeros((n_naturals, 20, d_emb), dtype=torch.float32) for l in sl}
    nat_aa_cnt = torch.zeros((n_naturals, 20), dtype=torch.float32)
    nat_tok_sample: Dict[int, torch.Tensor] = {
        l: torch.zeros((n_naturals, int(samples_per_nat), d_emb), dtype=torch.float16) for l in sl
    }
    nat_tok_sample_aa = torch.full((n_naturals, int(samples_per_nat)), -1, dtype=torch.int16)

    B_d = {l: B_by_layer[l].to(dev_t, dtype=torch.float32) for l in sl}
    mu_d = {l: mu_ref_by_layer[l].to(dev_t, dtype=torch.float32) for l in sl}

    sorted_indices = sorted(range(N_tot), key=lambda idx: len(specs[idx][0]))
    print(
        f"[ESMC MultiLayer] Pass 2: streaming {N_tot:,} length-sorted views ({len(sl)} layers, bs={batch_size})...",
        flush=True,
    )

    done_cnt = 0
    for st in range(0, N_tot, batch_size):
        b_idx = sorted_indices[st : st + batch_size]
        b_specs = [specs[i] for i in b_idx]
        reps_b, lp20_b, aa_np_b = _esmc_forward_aligned(
            model=model,
            bc=bc,
            batch_specs=b_specs,
            sl=sl,
            aa20_idx_t=aa20_idx_t,
            device=dev_t,
            verify_alignment=False,
        )
        for k, si in enumerate(b_idx):
            aa_np = aa_np_b[k]
            L_i = len(aa_np)
            if L_i == 0:
                continue
            aa_t = torch.from_numpy(aa_np).to(dev_t, dtype=torch.long)

            if si < n_naturals:
                aa_cpu_t = torch.from_numpy(aa_np).to(dtype=torch.long)
                nat_aa_cnt[si].index_add_(0, aa_cpu_t, torch.ones(L_i, dtype=torch.float32))
                n_pick = min(L_i, int(samples_per_nat))
                pick_np = np.linspace(0, L_i - 1, num=n_pick, dtype=np.int64)
                nat_tok_sample_aa[si, :n_pick] = torch.from_numpy(aa_np[pick_np].astype(np.int16))
                for l in sl:
                    tl_cpu = reps_b[l][k].cpu()
                    nat_aa_sum[l][si].index_add_(0, aa_cpu_t, tl_cpu)
                    nat_tok_sample[l][si, :n_pick] = tl_cpu[pick_np].half()

            c_ref: Dict[int, torch.Tensor] = {}
            for l in sl:
                tl = reps_b[l][k]
                cl_ref = tl - mu_d[l][aa_t]
                c_ref[l] = cl_ref

                cf = tl @ B_d[l]
                r_o = tl - cf @ B_d[l].T
                coef_by_layer[l][si, :L_i] = cf.half().cpu()
                res_sq_by_layer[l][si, :L_i] = torch.sum(r_o ** 2, dim=-1).cpu()

                st_sq = torch.zeros(L_i, device=dev_t, dtype=torch.float32)
                if L_i > 1:
                    st_sq[1:] = torch.sum((cl_ref[1:] - cl_ref[:-1]) ** 2, dim=-1)
                    st_sq[0] = st_sq[1]
                step_ref_sq_by_layer[l][si, :L_i] = st_sq.cpu()

            for la, lb in pairs:
                dot_c_ref[(la, lb)][si, :L_i] = torch.sum(c_ref[la] * c_ref[lb], dim=-1).cpu()

            lp20_cpu[si, :L_i] = lp20_b[k].half().cpu()
            aa_cpu[si, :L_i] = torch.from_numpy(aa_np.astype(np.uint8))
            mask_cpu[si, :L_i] = True

        prev_done = done_cnt
        done_cnt += len(b_idx)
        if (done_cnt // 25000) > (prev_done // 25000) or done_cnt == N_tot:
            print(f"[ESMC MultiLayer]   streamed {done_cnt:,}/{N_tot:,} views ({time.time() - t0:.1f}s)", flush=True)

    del model, B_d, mu_d
    gc.collect()
    if dev_t.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[ESMC MultiLayer] Complete in {time.time() - t0:.1f}s ({N_tot:,} views, {len(sl)} layers).", flush=True)
    return ab.MultiLayerTokenCache(
        layers=sl,
        pairs=pairs,
        d_emb=d_emb,
        l_max=l_max,
        n_naturals=n_naturals,
        k_eff_by_layer=k_eff_by_layer,
        B_by_layer=B_by_layer,
        mu_ref_by_layer=mu_ref_by_layer,
        nat_aa_sum_by_layer=nat_aa_sum,
        nat_aa_cnt=nat_aa_cnt,
        nat_tok_sample_by_layer=nat_tok_sample,
        nat_tok_sample_aa=nat_tok_sample_aa,
        coef_by_layer=coef_by_layer,
        res_sq_by_layer=res_sq_by_layer,
        step_ref_sq_by_layer=step_ref_sq_by_layer,
        dot_c_ref=dot_c_ref,
        lp20_cpu=lp20_cpu,
        aa_cpu=aa_cpu,
        mask_cpu=mask_cpu,
        split_version=ds.split_version,
        split_sha256=ds.split_sha256,
    )


# =============================================================================
# 2. End-to-End Stage-1 Greedy Selection + Stage-2 Fold-Local Export + Gen Eval
# =============================================================================

def run_esmc_frozen_study(
    args: argparse.Namespace,
    esmc_loader_fn: Optional[Callable[[str, str], Tuple[Any, Any, List[int], int, int]]] = None,
) -> None:
    out_dir = Path(args.out_dir)
    stage1_dir = out_dir / "stage1_greedy"
    main_dir = out_dir / "main"
    gen_dir = out_dir / "gen"
    ckpt_dir = out_dir / "checkpoints"
    for d in (out_dir, stage1_dir, main_dir, gen_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    grid_layers = sorted(sw.parse_int_list(args.layers))
    folds = sw.parse_int_list(args.folds)
    gen_protos = sw.parse_str_list(args.gen_protocols)
    oob_shards = int(args.oob_shards)
    devices = sw.resolve_devices(args.devices)
    dev0 = devices[0]

    need_views = not args.aggregate_only
    ds = load_v4_dataset(
        split_dir=Path(args.v4_split_dir),
        prepare_views=need_views,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=int(args.seed),
        verify_provenance=True,
    )
    if not args.skip_split_gate and not args.aggregate_only:
        from pre_gpu_split_gate import run_pre_gpu_split_gate

        run_pre_gpu_split_gate(split_dir=Path(args.v4_split_dir), oob_shards_count=oob_shards, ds=ds, quiet=False)

    if args.aggregate_only:
        h2.run_2x2_aggregate(ds, args, out_dir)
        _relabel_frozen_report_header(out_dir, str(args.model_id))
        return

    stage1_summary_p = stage1_dir / "stage1_greedy_summary.json"
    winning_layers: Optional[List[int]] = None
    if args.fixed_layers:
        winning_layers = sorted(sw.parse_int_list(args.fixed_layers))
    elif args.resume and stage1_summary_p.is_file():
        s1_prev = json.loads(stage1_summary_p.read_text(encoding="utf-8"))
        if s1_prev.get("split_sha256") == ds.split_sha256:
            winning_layers = sorted(int(l) for l in s1_prev["winning_layers"])
            print(f"[ESMC-Stage1] Resumed winning layers from disk: {winning_layers}", flush=True)

    sp0 = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=oob_shards)
    eval0_g, eval0_lay = sw.build_eval_view_layout(ds, sp0, include_crops=True)
    if winning_layers is None:
        cache_s1 = extract_esmc_multilayer_cache(
            ds=ds,
            layers=grid_layers,
            model_id=str(args.model_id),
            device=dev0,
            batch_size=int(args.extract_batch_size),
            k_basis=int(args.stage1_k_basis),
            samples_per_nat=int(args.samples_per_nat),
            basis_exclude_folds=(0,),
            seed=int(args.seed),
            esmc_loader_fn=esmc_loader_fn,
        )
        n_bg = int(cache_s1.n_naturals)
        nat_tr0 = sp0.neg_canon_global[sp0.neg_canon_global < n_bg].astype(np.int64)
        views_tr0, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(
            sp0, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
        )
        union0 = np.unique(np.concatenate([views_tr0, sp0.oob_val_nat_global, sp0.oob_val_syn_global, eval0_g]))
        v2s0 = {int(v): i for i, v in enumerate(union0.tolist())}

        print(f"\n=== [ESMC Stage 1] Fold-0 Greedy 1->2->3 Layer Selection on {grid_layers} ===", flush=True)
        lay32, tok32, m32 = ab.materialize_fold_multilayer_tensor(
            cache=cache_s1, nat_train_indices=nat_tr0, target_indices=union0, n_pcs=32, device=dev0
        )
        chosen: List[int] = []
        greedy_rounds: List[Dict[str, Any]] = []
        n_rounds = min(3, len(grid_layers))
        for r_idx in range(1, n_rounds + 1):
            cands = [l for l in grid_layers if l not in chosen]
            print(f"\n  --- [Stage 1 Greedy Round {r_idx}/{n_rounds}] Base={chosen} (raw_pcs, 32 PCs, {args.greedy_seeds} seeds) ---", flush=True)
            best_l = None
            best_oob = -1.0
            round_entries: List[Dict[str, Any]] = []
            for cand_l in cands:
                ls = sorted(chosen + [cand_l])
                cid_s1 = f"{ab.format_layer_key(ls)}__raw_pcs"
                p_s1 = stage1_dir / f"round{r_idx}__{cid_s1}.pt"
                if args.resume and p_s1.is_file():
                    obj_s1 = torch.load(p_s1, map_location="cpu", weights_only=False)
                    sw.verify_artifact_provenance(obj_s1, ds, oob_shards, str(p_s1))
                else:
                    obj_s1 = h2.train_and_eval_2x2_config(
                        tok_feats=tok32, tok_mask=m32, layout=lay32, view_to_slot=v2s0,
                        ds=ds, sp=sp0, eval_global=eval0_g, eval_layout=eval0_lay,
                        subset_layers=ls, n_pcs=32, stats_mode="raw_pcs", n_seeds=int(args.greedy_seeds),
                        args=args, device=dev0, seed_base=int(args.seed) + 11000 + 100 * r_idx + cand_l,
                        tag=f"S1R{r_idx}-{cid_s1}", save_state_dicts=False,
                    )
                    sw.atomic_torch_save(obj_s1, p_s1)
                oob_v = float(np.mean([se["oob_metrics"]["oob_cb_pauc2"] for se in obj_s1["seeds"]]))
                te_v = float(obj_s1["ens_test_metrics"]["cb_pauc2_bal"])
                hom_v = float(ab._homolog_mean_pauc2(obj_s1["ens_per_cell"]))
                round_entries.append({
                    "layers": ls, "config_id": cid_s1, "oob_pauc2_mean": round(oob_v, 4),
                    "test_pauc2_bal": round(te_v, 4), "homolog_pauc2_bal": round(hom_v, 4),
                })
                print(f"    {cid_s1:28s}: OOB={oob_v:.4f} | TEST={te_v:.4f} | Homolog={hom_v:.4f}", flush=True)
                if oob_v > best_oob:
                    best_oob = oob_v
                    best_l = cand_l
            assert best_l is not None
            chosen = sorted(chosen + [best_l])
            greedy_rounds.append({"round": r_idx, "selected": chosen, "best_oob": round(best_oob, 4), "candidates": round_entries})
            print(f"  => [Stage 1 Round {r_idx} Winner] {chosen} (OOB={best_oob:.4f})", flush=True)

        winning_layers = list(chosen)
        stage1_summary_p.write_text(
            json.dumps(
                {
                    "model_id": str(args.model_id),
                    "split_version": ds.split_version,
                    "split_sha256": ds.split_sha256,
                    "grid_layers": grid_layers,
                    "winning_layers": winning_layers,
                    "rounds": greedy_rounds,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        del cache_s1, tok32, m32
        gc.collect()
        if dev0.startswith("cuda"):
            torch.cuda.empty_cache()

    assert winning_layers is not None
    win_cid = h2.make_2x2_config_id(winning_layers, int(args.n_pcs), str(args.stats_mode))

    # Stage 2 (requested folds at k_basis=128, strict fold-local basis_exclude_folds=(fi,))
    for fi in folds:
        mp = main_dir / f"fold{fi}__{win_cid}.pt"
        ckp = ckpt_dir / f"fold{fi}__{win_cid}_ckpt.pt"
        need_main = True
        if args.resume and mp.is_file() and ckp.is_file():
            sw.verify_artifact_provenance(torch.load(mp, map_location="cpu", weights_only=False), ds, oob_shards, str(mp))
            need_main = False
        need_gen = (fi == 0) and any(
            not (args.resume and (gen_dir / f"{proto}__{win_cid}.pt").is_file()) for proto in gen_protos
        )
        if not need_main and not need_gen:
            print(f"[ESMC-Stage2] Skipping completed Fold {fi} {win_cid}", flush=True)
            continue

        cache_f = extract_esmc_multilayer_cache(
            ds=ds,
            layers=winning_layers,
            model_id=str(args.model_id),
            device=dev0,
            batch_size=int(args.extract_batch_size),
            k_basis=int(args.k_basis),
            samples_per_nat=int(args.samples_per_nat),
            basis_exclude_folds=(fi,),
            seed=int(args.seed),
            esmc_loader_fn=esmc_loader_fn,
        )
        n_bg = int(cache_f.n_naturals)
        sp_f = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        ev_g, ev_lay = sw.build_eval_view_layout(ds, sp_f, include_crops=True)
        nat_tr = sp_f.neg_canon_global[sp_f.neg_canon_global < n_bg].astype(np.int64)
        views_tr, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(
            sp_f, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
        )
        union_f = np.unique(np.concatenate([views_tr, sp_f.oob_val_nat_global, sp_f.oob_val_syn_global, ev_g]))
        v2s_f = {int(v): i for i, v in enumerate(union_f.tolist())}

        lay_f, tok_f, m_f, preproc_f = ab.materialize_fold_multilayer_tensor(
            cache=cache_f, nat_train_indices=nat_tr, target_indices=union_f,
            n_pcs=int(args.n_pcs), device=dev0, return_preproc=True,
        )

        if need_main:
            obj_f = h2.train_and_eval_2x2_config(
                tok_feats=tok_f, tok_mask=m_f, layout=lay_f, view_to_slot=v2s_f,
                ds=ds, sp=sp_f, eval_global=ev_g, eval_layout=ev_lay,
                subset_layers=winning_layers, n_pcs=int(args.n_pcs), stats_mode=str(args.stats_mode),
                n_seeds=int(args.seeds), args=args, device=dev0,
                seed_base=int(args.seed) + 21000 + 1000 * fi, tag=f"F{fi}-{win_cid}",
                save_state_dicts=True,
            )
            obj_f["fold"] = fi
            obj_f["protocol"] = "full"
            obj_f["basis_exclude_folds"] = [fi]
            obj_f["model_id"] = str(args.model_id)
            col_indices = h2.col_indices_for_pcs_and_stats(
                lay_f, winning_layers, n_pcs=int(args.n_pcs), stats_mode=str(args.stats_mode)
            )
            sw.atomic_torch_save(
                {
                    "backbone": "esmc_600m",
                    "model_id": str(args.model_id),
                    "split_version": ds.split_version,
                    "split_sha256": ds.split_sha256,
                    "oob_shards": oob_shards,
                    "fold": fi,
                    "config_id": win_cid,
                    "layers": list(winning_layers),
                    "n_pcs_per_layer": int(args.n_pcs),
                    "stats_mode": str(args.stats_mode),
                    "d_in": len(col_indices),
                    "d_model": int(args.head_d_model),
                    "head_n_heads": int(args.head_n_heads),
                    "head_conv_kernel": int(args.head_conv_kernel),
                    "head_dropout": float(args.head_dropout),
                    "col_indices": list(col_indices),
                    "basis_exclude_folds": [fi],
                    "oob_calibration": h2.compute_oob_calibration(obj_f["ens_oob_nat_logits"], obj_f["oob_nat_strata"]),
                    "preprocessor": h2.slice_preproc_for_config(preproc_f, winning_layers, int(args.n_pcs), col_indices),
                    "seed_state_dicts": obj_f.pop("seed_state_dicts"),
                },
                ckp,
            )
            sw.atomic_torch_save(obj_f, mp)

        if need_gen:
            for p_idx, proto in enumerate(gen_protos):
                gp = gen_dir / f"{proto}__{win_cid}.pt"
                if args.resume and gp.is_file():
                    sw.verify_artifact_provenance(torch.load(gp, map_location="cpu", weights_only=False), ds, oob_shards, str(gp))
                    continue
                sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
                ev_g_p, ev_lay_p = sw.build_eval_view_layout(ds, sp_p, include_crops=False)
                obj_p = h2.train_and_eval_2x2_config(
                    tok_feats=tok_f, tok_mask=m_f, layout=lay_f, view_to_slot=v2s_f,
                    ds=ds, sp=sp_p, eval_global=ev_g_p, eval_layout=ev_lay_p,
                    subset_layers=winning_layers, n_pcs=int(args.n_pcs), stats_mode=str(args.stats_mode),
                    n_seeds=int(args.gen_seeds), args=args, device=dev0,
                    seed_base=int(args.seed) + 51000 + 211 * p_idx, tag=f"F0-{proto}-{win_cid}",
                    save_state_dicts=False,
                )
                obj_p["fold"] = 0
                obj_p["protocol"] = proto
                obj_p["model_id"] = str(args.model_id)
                sw.atomic_torch_save(obj_p, gp)

        del cache_f, tok_f, m_f, preproc_f
        gc.collect()
        if dev0.startswith("cuda"):
            torch.cuda.empty_cache()

    h2.run_2x2_aggregate(ds, args, out_dir)
    _relabel_frozen_report_header(out_dir, str(args.model_id))


def _relabel_frozen_report_header(out_dir: Path, model_id: str) -> None:
    rep = out_dir / "factorial_report.txt"
    if rep.is_file():
        txt = rep.read_text(encoding="utf-8")
        txt = txt.replace(
            "ESM-2 650M v4.4 2x2 FROZEN-HEAD FACTORIAL REPORT",
            f"ESMC-600M ({model_id}) v4.4 FROZEN-HEAD REPORT",
        )
        rep.write_text(txt, encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ESMC-600M v4.4 Frozen Multi-Layer Selection + Strict Fold-Local Export.")
    ap.add_argument("--model-id", type=str, default=DEFAULT_ESMC_MODEL_ID)
    ap.add_argument("--v4-split-dir", type=str, default=str(V4_DIR_DEFAULT))
    ap.add_argument("--out-dir", type=str, default=str(ROUND2_DIR / "esmc_600m_v44_frozen"))
    ap.add_argument("--oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--devices", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--skip-split-gate", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")

    ap.add_argument("--layers", type=str, default=DEFAULT_ESMC_LAYERS)
    ap.add_argument("--fixed-layers", type=str, default="", help="Skip Stage-1 greedy and use these 3 layers directly.")
    ap.add_argument("--greedy-seeds", type=int, default=2)
    ap.add_argument("--stage1-k-basis", type=int, default=72)
    ap.add_argument("--n-pcs", type=int, default=64)
    ap.add_argument("--stats-mode", type=str, default="logit2")
    ap.add_argument("--k-basis", type=int, default=128)
    ap.add_argument("--samples-per-nat", type=int, default=20)
    ap.add_argument("--extract-batch-size", type=int, default=128)
    ap.add_argument("--folds", type=str, default="0")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gen-protocols", type=str, default="")
    ap.add_argument("--gen-seeds", type=int, default=3)

    # Exact ESM-2 / ProGen3 head hyperparameters (zero tuning drift!)
    ap.add_argument("--head-d-model", type=int, default=128)
    ap.add_argument("--head-epochs", type=int, default=16)
    ap.add_argument("--head-batch-size", type=int, default=256)
    ap.add_argument("--head-lr", type=float, default=1.2e-3)
    ap.add_argument("--head-wd", type=float, default=3e-2)
    ap.add_argument("--head-dropout", type=float, default=0.25)
    ap.add_argument("--head-n-heads", type=int, default=4)
    ap.add_argument("--head-conv-kernel", type=int, default=5)
    ap.add_argument("--head-paired-co-batch", dest="head_paired_co_batch", action="store_true", default=True)
    ap.add_argument("--no-head-paired-co-batch", dest="head_paired_co_batch", action="store_false")
    ap.add_argument("--head-paired-loss-weight", type=float, default=0.0)
    ap.add_argument("--head-paired-margin", type=float, default=1.5)
    ap.add_argument("--head-select-mode", type=str, default="best_oob", choices=("best_oob", "swa_top3", "last"))
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    run_esmc_frozen_study(args)


if __name__ == "__main__":
    main()
