#!/usr/bin/env python3
"""Clean v4.4-native 2x2 Factorial Frozen-Head Confirmation:
    {L6+L32+L33, L6+L12+L32+L33} x {32 PCs/layer, 64 PCs/layer}
across ALL 5 folds (`0..4`) x 3 seeds + Fold-0 4-arch LOAO + `lofo_esm_lineage_strict` (3 seeds).

Extracts ONLY the 4 layers (`L6, L12, L32, L33`) once (`k_basis=128`, ~72 GB host RAM),
materializes `64` PCs/layer + stats once per fold directly onto 80 GB GPU VRAM (~39 GB fp16),
and slices both `32`-PC and `64`-PC subsets via `col_indices` cleanly!

Also supports `--stats-mode` in `("raw_pcs", "geom", "lm_head", "logit2", "logit2_nogeom", "all6")`
and optional `--compare-nogeom` to test dropping `cos/delta` alongside the winning stats mode.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROUND2_DIR = Path(__file__).resolve().parent
V4_DIR_DEFAULT = ROUND2_DIR / "v4_split"
for _p in (str(ROUND2_DIR), str(V4_DIR_DEFAULT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import detector_head_v2_7 as hd27
import train_esm2_v44_layer_ablation as ab
import train_esm2_v44_sweep as sw
import train_lora_detector_v2_7 as v27
from pre_gpu_split_gate import run_pre_gpu_split_gate
from v4_split_loader import V4Dataset, V4Split, build_v4_split, load_v4_dataset


DEFAULT_GEN_PROTOCOLS = (
    "loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba,lofo_esm_lineage_strict"
)


def col_indices_for_pcs_and_stats(
    layout: ab.MaterializedLayout,
    subset_layers: Sequence[int],
    n_pcs: int,
    stats_mode: str,
) -> List[int]:
    """Slice first `n_pcs` PCs per layer + requested stats columns from a `layout` materialized at >= `n_pcs`."""
    sel = sorted(int(l) for l in subset_layers)
    if not sel:
        raise ValueError("subset_layers cannot be empty")
    if n_pcs > layout.n_pcs or n_pcs <= 0:
        raise ValueError(f"Requested n_pcs={n_pcs} invalid for layout.n_pcs={layout.n_pcs}")

    cols: List[int] = []
    for l in sel:
        cols.extend(layout.pcs_slices[l][:n_pcs])

    if stats_mode == "raw_pcs":
        return cols

    if stats_mode == "logit2_nogeom":
        cols.extend(layout.lp20_cols)
        cols.extend([layout.act_lp_idx, layout.ent_lp_idx, layout.margin_lp_idx, layout.rank_mass_idx])
        return cols

    # geom
    for l in sel:
        cols.append(layout.delta_idx[l])
    for i in range(len(sel)):
        for j in range(i + 1, len(sel)):
            cols.append(layout.cos_idx[(sel[i], sel[j])])
    if stats_mode == "geom":
        return cols

    # lm_head
    cols.extend(layout.lp20_cols)
    cols.extend([layout.act_lp_idx, layout.ent_lp_idx])
    if stats_mode == "lm_head":
        return cols

    # logit2
    cols.extend([layout.margin_lp_idx, layout.rank_mass_idx])
    if stats_mode == "logit2":
        return cols

    # all6
    if stats_mode == "all6":
        for l in sel:
            cols.append(layout.norm_idx[l])
            cols.append(layout.off_idx[l])
        return cols

    raise ValueError(f"Unsupported stats_mode={stats_mode!r}")


def make_2x2_config_id(layers: Sequence[int], n_pcs: int, stats_mode: str) -> str:
    return f"{ab.format_layer_key(layers)}_pc{int(n_pcs)}__{stats_mode}"


def slice_preproc_for_config(
    fold_preproc: Dict[str, Any],
    subset_layers: Sequence[int],
    n_pcs: int,
    col_indices: Sequence[int],
) -> Dict[str, Any]:
    """Slice a fold-level multilayer preprocessor down to the exact tensors needed for standalone
    bit-exact inference of `(subset_layers, n_pcs, stats_mode)`."""
    sel = sorted(int(l) for l in subset_layers)
    pairs = [(sel[i], sel[j]) for i in range(len(sel)) for j in range(i + 1, len(sel))]
    cols_t = torch.as_tensor(list(col_indices), dtype=torch.long)
    return {
        "layers": sel,
        "pairs": pairs,
        "n_pcs": int(n_pcs),
        "d_emb": int(fold_preproc["d_emb"]),
        "B_by_layer": {l: fold_preproc["B_by_layer"][l].clone() for l in sel},
        "mu_ref_by_layer": {l: fold_preproc["mu_ref_by_layer"][l].clone() for l in sel},
        "mu_fold_by_layer": {l: fold_preproc["mu_fold_by_layer"][l].clone() for l in sel},
        "M_in_B_by_layer": {l: fold_preproc["M_in_B_by_layer"][l].clone() for l in sel},
        "W_in_B_scaled_by_layer": {l: fold_preproc["W_in_B_scaled_by_layer"][l][:, :n_pcs].clone() for l in sel},
        "SD_by_layer": {l: fold_preproc["SD_by_layer"][l][:n_pcs].clone() for l in sel},
        "rms_by_layer": {l: float(fold_preproc["rms_by_layer"][l]) for l in sel},
        "mu_f_tok_selected": fold_preproc["mu_f_tok"][:, cols_t].clone(),
    }


def compute_oob_calibration(ens_oob_nat_logits: np.ndarray, oob_nat_strata: np.ndarray) -> Dict[str, Any]:
    """Compute leak-free OOB natural Z-score calibration and stratum-balanced 1% FPR threshold."""
    s = np.asarray(ens_oob_nat_logits, dtype=np.float64)
    st = np.asarray(oob_nat_strata, dtype=np.int64)
    uniq, cnts = np.unique(st, return_counts=True)
    w_map = {int(u): 1.0 / (len(uniq) * float(c)) for u, c in zip(uniq, cnts)}
    w = np.asarray([w_map[int(x)] for x in st], dtype=np.float64)
    order = np.argsort(s)
    cw = np.cumsum(w[order])
    thr_1pct = float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.99)))])
    thr_2pct = float(s[order][min(len(s) - 1, int(np.searchsorted(cw, 0.98)))])
    return {
        "oob_nat_mean": float(s.mean()),
        "oob_nat_std": float(s.std()),
        "oob_thr_1pct_bal": thr_1pct,
        "oob_thr_2pct_bal": thr_2pct,
        "n_oob_nat": int(len(s)),
    }


def train_and_eval_2x2_config(
    tok_feats: torch.Tensor,
    tok_mask: torch.Tensor,
    layout: ab.MaterializedLayout,
    view_to_slot: Dict[int, int],
    ds: V4Dataset,
    sp: V4Split,
    eval_global: np.ndarray,
    eval_layout: Dict[str, Any],
    subset_layers: Sequence[int],
    n_pcs: int,
    stats_mode: str,
    n_seeds: int,
    args: argparse.Namespace,
    device: str,
    seed_base: int,
    tag: str,
    save_state_dicts: bool = False,
) -> Dict[str, Any]:
    col_indices = col_indices_for_pcs_and_stats(layout, subset_layers, n_pcs=n_pcs, stats_mode=stats_mode)
    views_tr, y_tr, w_tr, st_tr, pair_edges, pair_neg_w = sw.augment_v4_stage_a_pairs(
        sp, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
    )
    tr_slots = np.array([view_to_slot[int(v)] for v in views_tr.tolist()], dtype=np.int64)
    ev_slots = np.array([view_to_slot[int(v)] for v in eval_global.tolist()], dtype=np.int64)
    on_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_nat_global.tolist()], dtype=np.int64)
    os_slots = np.array([view_to_slot[int(v)] for v in sp.oob_val_syn_global.tolist()], dtype=np.int64)

    def _oob_fn(sn: np.ndarray, ss: np.ndarray) -> Dict[str, float]:
        return v27.compute_oob_val_metrics_v27(
            sn, ss, sp.oob_val_syn_cell_ids, sp.oob_val_nat_strata, sp.oob_val_syn_is_hard
        )

    dev_s = str(tok_feats.device) if tok_feats.device.type == "cuda" else str(device)
    if dev_s.startswith("cuda"):
        torch.cuda.set_device(torch.device(dev_s))

    seed_entries: List[Dict[str, Any]] = []
    seed_sds: List[Dict[str, torch.Tensor]] = []
    for s_i in range(n_seeds):
        seed_val = int(seed_base + 1009 * s_i)
        t_s = time.time()
        net, final_tau = hd27.train_v27_clean_head(
            tok_feats=tok_feats,
            tok_mask=tok_mask,
            labels=y_tr,
            train_slots=tr_slots,
            sample_weights=w_tr,
            stratum_ids=st_tr,
            col_indices=col_indices,
            d_model=int(args.head_d_model),
            n_heads=int(args.head_n_heads),
            conv_kernel=int(args.head_conv_kernel),
            dropout=float(args.head_dropout),
            epochs=int(args.head_epochs),
            batch_size=int(args.head_batch_size),
            lr=float(args.head_lr),
            weight_decay=float(args.head_wd),
            pair_edges=pair_edges if bool(args.head_paired_co_batch) else None,
            pair_neg_weights=pair_neg_w if bool(args.head_paired_co_batch) else None,
            paired_co_batch=bool(args.head_paired_co_batch),
            paired_loss_weight=float(args.head_paired_loss_weight),
            paired_margin=float(args.head_paired_margin),
            oob_nat_slots=on_slots,
            oob_syn_slots=os_slots,
            oob_score_fn=_oob_fn,
            select_mode=str(args.head_select_mode),
            device=dev_s,
            seed=seed_val,
        )
        ev_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=ev_slots, col_indices=col_indices, device=dev_s
        )
        on_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=on_slots, col_indices=col_indices, device=dev_s
        )
        os_p = hd27.predict_v27_clean_head(
            net, tok_feats, tok_mask, slots=os_slots, col_indices=col_indices, device=dev_s
        )
        m_oob = _oob_fn(on_p, os_p)
        best_ep = int(getattr(net, "best_oob_epoch_", int(args.head_epochs)))
        n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        if save_state_dicts:
            seed_sds.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
        del net
        if dev_s.startswith("cuda"):
            torch.cuda.empty_cache()

        print(
            f"  [{tag} s{s_i} d_in={len(col_indices)} params={n_params:,}] best_ep={best_ep}/{args.head_epochs} "
            f"oob_cb_pauc2={m_oob['oob_cb_pauc2']:.4f} oob@1%={m_oob['oob_tpr1'] * 100:.2f}% "
            f"({time.time() - t_s:.1f}s)",
            flush=True,
        )
        seed_entries.append(
            {
                "seed": seed_val,
                "n_params": n_params,
                "best_oob_epoch": best_ep,
                "final_tau": float(final_tau),
                "oob_metrics": m_oob,
                "eval_logits": ev_p.astype(np.float32),
                "oob_nat_logits": on_p.astype(np.float32),
            }
        )

    ev_ens = np.mean([e["eval_logits"] for e in seed_entries], axis=0).astype(np.float32)
    on_ens = np.mean([e["oob_nat_logits"] for e in seed_entries], axis=0).astype(np.float32)

    syn_ens, nat_ens, sc_ens, nc_ens = sw.unpack_eval_logits(ev_ens, eval_layout)
    ev_m_ens = sw.eval_fold_metrics_v4(
        ds=ds, sp=sp, syn_by_cell=syn_ens, nat_scores=nat_ens,
        syn_crop_scores=sc_ens, nat_crop_scores=nc_ens, oob_nat_scores=on_ens,
    )
    per_cell_ens = ev_m_ens.pop("per_cell", {})
    per_seed_test = []
    for e in seed_entries:
        syn_s, nat_s, sc_s, nc_s = sw.unpack_eval_logits(e["eval_logits"], eval_layout)
        ms = sw.eval_fold_metrics_v4(
            ds=ds, sp=sp, syn_by_cell=syn_s, nat_scores=nat_s,
            syn_crop_scores=sc_s, nat_crop_scores=nc_s, oob_nat_scores=e["oob_nat_logits"],
        )
        ms.pop("per_cell", None)
        per_seed_test.append(ms)

    oob_te_fpr = float(ev_m_ens.get("oob_calibration", {}).get("test_fpr_bal_at_oob_bal1", float("nan")))
    print(
        f"  => [{tag} ENS-{n_seeds} d_in={len(col_indices)}] "
        f"TEST pA2(bal)={ev_m_ens['cb_pauc2_bal']:.4f} TPR@1={ev_m_ens['cb_tpr1_bal']*100:.2f}% "
        f"DarkFPR={ev_m_ens['fpr_stratum_at_bal1'].get('DarkMatter_Metagenomic', float('nan'))*100:.2f}% "
        f"OOB->TeFPR={oob_te_fpr*100:.2f}%",
        flush=True,
    )
    out = {
        "split_version": ds.split_version,
        "split_sha256": ds.split_sha256,
        "oob_shards": int(args.oob_shards),
        "layers": sorted(int(l) for l in subset_layers),
        "n_pcs_per_layer": int(n_pcs),
        "stats_mode": str(stats_mode),
        "config_id": make_2x2_config_id(subset_layers, n_pcs, stats_mode),
        "d_in": int(len(col_indices)),
        "d_model": int(args.head_d_model),
        "n_params": int(seed_entries[0]["n_params"]),
        "n_seeds": int(n_seeds),
        "eval_layout": eval_layout,
        "eval_global": eval_global,
        "oob_nat_strata": sp.oob_val_nat_strata,
        "seeds": seed_entries,
        "ens_eval_logits": ev_ens,
        "ens_oob_nat_logits": on_ens,
        "ens_test_metrics": ev_m_ens,
        "ens_per_cell": per_cell_ens,
        "per_seed_test_metrics": per_seed_test,
    }
    if save_state_dicts:
        out["seed_state_dicts"] = seed_sds
    return out


def build_factorial_configs(args: argparse.Namespace) -> List[Tuple[List[int], int, str]]:
    layer_sets = [
        sorted(sw.parse_int_list(tok))
        for tok in str(args.layer_sets).split(";")
        if tok.strip()
    ]
    pcs_list = sw.parse_int_list(args.pcs_grid)
    stats_modes = sw.parse_str_list(args.stats_modes)
    cfgs: List[Tuple[List[int], int, str]] = []
    seen = set()
    for ls in layer_sets:
        for npc in pcs_list:
            for sm in stats_modes:
                cid = make_2x2_config_id(ls, npc, sm)
                if cid not in seen:
                    seen.add(cid)
                    cfgs.append((ls, npc, sm))
    return cfgs


def run_2x2(
    args: argparse.Namespace,
    esm_loader_fn: Optional[Callable[[str, Sequence[int]], Tuple[Any, Any, List[int], int]]] = None,
) -> None:
    out_dir = Path(args.out_dir)
    main_dir = out_dir / "main"
    gen_dir = out_dir / "gen"
    ckpt_dir = out_dir / "checkpoints"
    for d in (out_dir, main_dir, gen_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    cfgs = build_factorial_configs(args)
    all_layers = sorted({l for ls, _, _ in cfgs for l in ls})
    max_pcs = max(npc for _, npc, _ in cfgs)
    folds = sw.parse_int_list(args.folds)
    gen_protos = sw.parse_str_list(args.gen_protocols)
    oob_shards = int(args.oob_shards)
    devices = sw.resolve_devices(args.devices)
    dev0 = devices[0]

    prepare_views = args.phase != "aggregate"
    ds = load_v4_dataset(
        split_dir=Path(args.v4_split_dir),
        prepare_views=prepare_views,
        crop_jitter_prob=float(args.crop_jitter_prob),
        seed=int(args.seed),
        verify_provenance=True,
    )
    if not args.skip_split_gate:
        run_pre_gpu_split_gate(
            split_dir=Path(args.v4_split_dir),
            ds=ds,
            require_recorded_provenance=True,
            oob_shards_count=oob_shards,
            run_adversarial=False,
            quiet=False,
        )

    if args.phase == "aggregate":
        run_2x2_aggregate(ds, args, out_dir)
        return

    # Determine pending work
    pending_folds: List[int] = []
    for fi in folds:
        need_f = False
        for ls, npc, sm in cfgs:
            p = main_dir / f"fold{fi}__{make_2x2_config_id(ls, npc, sm)}.pt"
            if not (args.resume and p.is_file()):
                need_f = True
                break
        if need_f:
            pending_folds.append(fi)
    pending_gen = []
    for proto in gen_protos:
        for ls, npc, sm in cfgs:
            p = gen_dir / f"{proto}__{make_2x2_config_id(ls, npc, sm)}.pt"
            if not (args.resume and p.is_file()):
                pending_gen.append((proto, ls, npc, sm))

    if not pending_folds and not pending_gen:
        print("[2x2] All folds & gen protocols already complete; aggregating!", flush=True)
        run_2x2_aggregate(ds, args, out_dir)
        return

    fold_local_basis = bool(getattr(args, "fold_local_basis", False))
    shared_cache = None
    if not fold_local_basis:
        shared_cache = ab.extract_esm2_multilayer_cache(
            ds=ds,
            layers=all_layers,
            devices=devices,
            batch_size=int(args.extract_batch_size),
            k_basis=int(args.k_basis),
            samples_per_nat=int(args.samples_per_nat),
            basis_exclude_folds=(0,),
            seed=int(args.seed),
            esm_loader_fn=esm_loader_fn,
        )

    ordered_folds = list(pending_folds)
    if pending_gen and 0 not in ordered_folds:
        ordered_folds.insert(0, 0)
    elif 0 in ordered_folds:
        ordered_folds.remove(0)
        ordered_folds.insert(0, 0)

    for fi in ordered_folds:
        if fold_local_basis:
            basis_excl = (int(fi),)
            cache = ab.extract_esm2_multilayer_cache(
                ds=ds,
                layers=all_layers,
                devices=devices,
                batch_size=int(args.extract_batch_size),
                k_basis=int(args.k_basis),
                samples_per_nat=int(args.samples_per_nat),
                basis_exclude_folds=basis_excl,
                seed=int(args.seed),
                esm_loader_fn=esm_loader_fn,
            )
        else:
            basis_excl = (0,)
            cache = shared_cache
        assert cache is not None
        n_bg = int(cache.n_naturals)

        sp_full = build_v4_split(ds, test_fold=fi, protocol="full", oob_shards_count=oob_shards)
        eval_global, eval_layout = sw.build_eval_view_layout(ds, sp_full, include_crops=True)
        nat_tr = sp_full.neg_canon_global[sp_full.neg_canon_global < n_bg].astype(np.int64)
        views_tr, _, _, _, _, _ = sw.augment_v4_stage_a_pairs(
            sp_full, ds.crop_view_of, crop_weight_share=float(args.crop_jitter_prob)
        )
        union_views = np.unique(
            np.concatenate([views_tr, sp_full.oob_val_nat_global, sp_full.oob_val_syn_global, eval_global])
        )
        view_to_slot = {int(v): i for i, v in enumerate(union_views.tolist())}

        print(
            f"\n=== [2x2 Fold {fi}] Materializing {all_layers} @ {max_pcs} PCs/layer "
            f"on {len(union_views):,} views (basis_exclude_folds={basis_excl}) ===",
            flush=True,
        )
        if bool(args.save_checkpoints):
            layout, tok_t, mask_t, fold_preproc = ab.materialize_fold_multilayer_tensor(
                cache=cache,
                nat_train_indices=nat_tr,
                target_indices=union_views,
                n_pcs=max_pcs,
                device=dev0,
                return_preproc=True,
            )
        else:
            layout, tok_t, mask_t = ab.materialize_fold_multilayer_tensor(
                cache=cache, nat_train_indices=nat_tr, target_indices=union_views, n_pcs=max_pcs, device=dev0
            )
            fold_preproc = None

        if fi in pending_folds:
            for c_i, (ls, npc, sm) in enumerate(cfgs):
                cid = make_2x2_config_id(ls, npc, sm)
                mp = main_dir / f"fold{fi}__{cid}.pt"
                if args.resume and mp.is_file():
                    obj = torch.load(mp, map_location="cpu", weights_only=False)
                    sw.verify_artifact_provenance(obj, ds, oob_shards, str(mp))
                    print(f"  [2x2-Resume] Skipping Fold {fi} {cid}", flush=True)
                    continue
                obj = train_and_eval_2x2_config(
                    tok_feats=tok_t, tok_mask=mask_t, layout=layout, view_to_slot=view_to_slot,
                    ds=ds, sp=sp_full, eval_global=eval_global, eval_layout=eval_layout,
                    subset_layers=ls, n_pcs=npc, stats_mode=sm, n_seeds=int(args.seeds),
                    args=args, device=dev0, seed_base=int(args.seed) + 21000 + 1000 * fi + 59 * c_i,
                    tag=f"F{fi}-{cid}", save_state_dicts=bool(args.save_checkpoints),
                )
                obj["fold"] = fi
                obj["protocol"] = "full"
                obj["basis_exclude_folds"] = list(basis_excl)
                if "seed_state_dicts" in obj:
                    col_indices = col_indices_for_pcs_and_stats(layout, ls, n_pcs=npc, stats_mode=sm)
                    ckpt_payload: Dict[str, Any] = {
                        "split_version": ds.split_version,
                        "split_sha256": ds.split_sha256,
                        "oob_shards": int(oob_shards),
                        "fold": int(fi),
                        "config_id": cid,
                        "layers": sorted(int(l) for l in ls),
                        "n_pcs_per_layer": int(npc),
                        "stats_mode": str(sm),
                        "d_in": int(len(col_indices)),
                        "d_model": int(args.head_d_model),
                        "head_n_heads": int(args.head_n_heads),
                        "head_conv_kernel": int(args.head_conv_kernel),
                        "head_dropout": float(args.head_dropout),
                        "col_indices": list(col_indices),
                        "basis_exclude_folds": list(basis_excl),
                        "oob_calibration": compute_oob_calibration(
                            obj["ens_oob_nat_logits"], obj["oob_nat_strata"]
                        ),
                        "seed_state_dicts": obj.pop("seed_state_dicts"),
                    }
                    if fold_preproc is not None:
                        ckpt_payload["preprocessor"] = slice_preproc_for_config(
                            fold_preproc, subset_layers=ls, n_pcs=npc, col_indices=col_indices
                        )
                    sw.atomic_torch_save(
                        ckpt_payload,
                        ckpt_dir / f"fold{fi}__{cid}_ckpt.pt",
                    )
                sw.atomic_torch_save(obj, mp)

        if fi == 0 and pending_gen:
            for p_idx, proto in enumerate(gen_protos):
                sp_p = build_v4_split(ds, test_fold=0, protocol=proto, oob_shards_count=oob_shards)
                nat_tr_p = sp_p.neg_canon_global[sp_p.neg_canon_global < n_bg].astype(np.int64)
                assert np.array_equal(nat_tr_p, nat_tr)
                ev_g_p, ev_lay_p = sw.build_eval_view_layout(ds, sp_p, include_crops=False)
                for c_i, (ls, npc, sm) in enumerate(cfgs):
                    cid = make_2x2_config_id(ls, npc, sm)
                    gp = gen_dir / f"{proto}__{cid}.pt"
                    if args.resume and gp.is_file():
                        obj = torch.load(gp, map_location="cpu", weights_only=False)
                        sw.verify_artifact_provenance(obj, ds, oob_shards, str(gp))
                        continue
                    obj = train_and_eval_2x2_config(
                        tok_feats=tok_t, tok_mask=mask_t, layout=layout, view_to_slot=view_to_slot,
                        ds=ds, sp=sp_p, eval_global=ev_g_p, eval_layout=ev_lay_p,
                        subset_layers=ls, n_pcs=npc, stats_mode=sm, n_seeds=int(args.gen_seeds),
                        args=args, device=dev0, seed_base=int(args.seed) + 51000 + 211 * p_idx + 59 * c_i,
                        tag=f"F0-{proto}-{cid}", save_state_dicts=False,
                    )
                    obj["fold"] = 0
                    obj["protocol"] = proto
                    sw.atomic_torch_save(obj, gp)

        del tok_t, mask_t, fold_preproc
        if fold_local_basis:
            del cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if shared_cache is not None:
        del shared_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    run_2x2_aggregate(ds, args, out_dir)


def run_2x2_aggregate(ds: V4Dataset, args: argparse.Namespace, out_dir: Path) -> None:
    main_dir = out_dir / "main"
    gen_dir = out_dir / "gen"
    oob_shards = int(args.oob_shards)

    by_cfg_fold: Dict[str, Dict[int, Dict[str, Any]]] = {}
    cfg_meta: Dict[str, Dict[str, Any]] = {}
    oof_rows: Dict[Tuple[int, int], Dict[str, float]] = {}

    for p in sorted(main_dir.glob("fold*__*.pt")):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(p))
        fi = int(obj["fold"])
        cid = str(obj["config_id"])
        by_cfg_fold.setdefault(cid, {})[fi] = obj
        cfg_meta[cid] = {
            "layers": obj["layers"],
            "n_pcs_per_layer": int(obj["n_pcs_per_layer"]),
            "stats_mode": obj["stats_mode"],
            "d_in": int(obj["d_in"]),
            "n_params": int(obj["n_params"]),
            "n_seeds": int(obj["n_seeds"]),
        }
        ev_lay = obj["eval_layout"]
        ev_g = np.asarray(obj["eval_global"], dtype=np.int64)
        logits = np.asarray(obj["ens_eval_logits"], dtype=np.float32)
        na, nb = ev_lay["nat_slice"]
        for gi, val in zip(ev_g[na:nb].tolist(), logits[na:nb].tolist()):
            oof_rows.setdefault((fi, int(gi)), {})[cid] = float(val)
        for _c, (ca, cb) in ev_lay["cell_slices"].items():
            for gi, val in zip(ev_g[ca:cb].tolist(), logits[ca:cb].tolist()):
                oof_rows.setdefault((fi, int(gi)), {})[cid] = float(val)

    gen_by_cfg: Dict[str, Dict[str, Dict[str, Any]]] = {}
    all_protos = set()
    for p in sorted(gen_dir.glob("*__*.pt")):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        sw.verify_artifact_provenance(obj, ds, oob_shards, str(p))
        proto = str(obj["protocol"])
        cid = str(obj["config_id"])
        gen_by_cfg.setdefault(cid, {})[proto] = obj
        all_protos.add(proto)

    all_folds = sorted({fi for fdict in by_cfg_fold.values() for fi in fdict.keys()})
    matched_folds = [fi for fi in all_folds if all(fi in fdict for fdict in by_cfg_fold.values())] if by_cfg_fold else []

    main_summary: Dict[str, Dict[str, Any]] = {}
    for cid, fdict in sorted(by_cfg_fold.items()):
        folds_use = matched_folds if matched_folds else sorted(fdict.keys())
        m_fold = {fi: fdict[fi]["ens_test_metrics"] for fi in folds_use}
        agg = sw._mean_std_across_folds(m_fold, folds_use)
        agg["homolog_pauc2_bal_mean"] = float(np.mean([ab._homolog_mean_pauc2(fdict[fi]["ens_per_cell"]) for fi in folds_use]))
        agg["struct_pauc2_bal_mean"] = float(np.mean([ab._struct_mean_pauc2(fdict[fi]["ens_per_cell"]) for fi in folds_use]))
        agg["dark_fpr_mean"] = float(
            np.mean([float(fdict[fi]["ens_test_metrics"]["fpr_stratum_at_bal1"].get("DarkMatter_Metagenomic", float("nan"))) for fi in folds_use])
        )
        seed_paucs = [float(sm["cb_pauc2_bal"]) for fi in folds_use for sm in fdict[fi]["per_seed_test_metrics"]]
        agg["single_seed_pauc2_bal_mean"] = float(np.mean(seed_paucs)) if seed_paucs else float("nan")
        agg["per_fold_pauc2_bal"] = {str(fi): round(float(fdict[fi]["ens_test_metrics"]["cb_pauc2_bal"]), 4) for fi in folds_use}
        agg["meta"] = cfg_meta[cid]
        agg["folds"] = folds_use
        main_summary[cid] = agg

    sorted_protos = sorted(all_protos)
    gen_summary: Dict[str, Dict[str, Any]] = {}
    for cid, pdict in sorted(gen_by_cfg.items()):
        entry: Dict[str, Any] = {}
        loao_p, loao_t = [], []
        for proto in sorted_protos:
            if proto in pdict:
                m = pdict[proto]["ens_test_metrics"]
                entry[proto] = {"cb_pauc2_bal": float(m["cb_pauc2_bal"]), "cb_tpr1_bal": float(m["cb_tpr1_bal"])}
                if proto.startswith("loao_"):
                    loao_p.append(float(m["cb_pauc2_bal"]))
                    loao_t.append(float(m["cb_tpr1_bal"]))
        entry["loao_mean_pauc2_bal"] = float(np.mean(loao_p)) if loao_p else float("nan")
        entry["loao_mean_tpr1_bal"] = float(np.mean(loao_t)) if loao_t else float("nan")
        gen_summary[cid] = entry

    lines: List[str] = []
    lines.append("=" * 150)
    lines.append(
        f"ESM-2 650M v4.4 2x2 FROZEN-HEAD FACTORIAL REPORT "
        f"(version={ds.split_version}, sha256={ds.split_sha256[:16]}..., d_model={args.head_d_model})"
    )
    lines.append("=" * 150)

    if main_summary:
        lines.append(f"\n1. FULL 5-FOLD CV COMPARISON (Matched Folds={matched_folds}):")
        lines.append(
            f"  {'Config':34s} | {'d_in':>4s} | {'CB pA2(bal)':>13s} | {'1-sd pA2':>8s} | {'TPR@1(bal)':>11s} | "
            f"{'TPR@1(maxS)':>11s} | {'NonESM':>6s} | {'Struct':>6s} | {'Homol':>6s} | {'DarkFPR':>7s} | {'CropNat':>7s} | {'OOB->Te':>7s}"
        )
        lines.append("  " + "-" * 144)
        for cid in sorted(main_summary.keys(), key=lambda c: main_summary[c]["cb_pauc2_bal_mean"], reverse=True):
            a = main_summary[cid]
            lines.append(
                f"  {cid:34s} | {a['meta']['d_in']:4d} | "
                f"{a['cb_pauc2_bal_mean']:.4f}±{a['cb_pauc2_bal_std']:.4f} | "
                f"{a['single_seed_pauc2_bal_mean']:8.4f} | "
                f"{a['cb_tpr1_bal_mean']*100:5.2f}±{a['cb_tpr1_bal_std']*100:4.2f}% | "
                f"{a['cb_tpr1_maxst_mean']*100:10.2f}% | "
                f"{a['non_esm_23_pauc2_bal_mean']:6.4f} | "
                f"{a['struct_pauc2_bal_mean']:6.4f} | "
                f"{a['homolog_pauc2_bal_mean']:6.4f} | "
                f"{a['dark_fpr_mean']*100:6.2f}% | "
                f"{a['crop_nat_fpr_at_bal1_mean']*100:6.2f}% | "
                f"{a['realized_fpr_bal_at_oob1_mean']*100:6.2f}%"
            )

    if gen_summary and sorted_protos:
        lines.append("\n2. FOLD-0 GENERALIZATION (4-ARCH LOAO + STRICT-LOFO):")
        hdr = f"  {'Config':34s} | " + " | ".join(f"{p.replace('loao_', '').replace('lofo_', ''):>13s}" for p in sorted_protos) + f" | {'LOAO-4 Mean':>13s}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for cid in sorted(gen_summary.keys(), key=lambda c: gen_summary[c]["loao_mean_pauc2_bal"], reverse=True):
            e = gen_summary[cid]
            cells = [
                f"{e[p]['cb_pauc2_bal']:.4f}({e[p]['cb_tpr1_bal']*100:4.1f}%)" if p in e else f"{'---':>13s}"
                for p in sorted_protos
            ]
            ms = f"{e['loao_mean_pauc2_bal']:.4f}({e['loao_mean_tpr1_bal']*100:4.1f}%)"
            lines.append(f"  {cid:34s} | " + " | ".join(cells) + f" | {ms:>13s}")

    rep_p = out_dir / "factorial_report.txt"
    sum_p = out_dir / "factorial_summary.json"
    oof_p = out_dir / "oof_predictions_head_2x2.tsv"
    rep_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sum_p.write_text(
        json.dumps(
            {
                "split_version": ds.split_version,
                "split_sha256": ds.split_sha256,
                "oob_shards": oob_shards,
                "config": vars(args),
                "matched_folds": matched_folds,
                "main_summary": main_summary,
                "gen_summary": gen_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    all_cids = sorted(by_cfg_fold.keys())
    with open(oof_p, "w", encoding="utf-8") as f:
        f.write("\t".join(["v4_idx", "fold", "role", "cell_or_stratum"] + all_cids) + "\n")
        for (fi, gi), vals in sorted(oof_rows.items()):
            role = ds.roles[gi]
            cos = ds.cells[gi] if ds.labels[gi] == 1 else ds.nat_strata[gi]
            f.write("\t".join([str(gi), str(fi), role, cos] + [f"{vals[c]:.6f}" if c in vals else "" for c in all_cids]) + "\n")
    print(f"\n[2x2-Aggregate] Wrote:\n  - {rep_p}\n  - {sum_p}\n  - {oof_p}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ESM-2 650M v4.4 2x2 Head Factorial (Layers x PCs).")
    ap.add_argument("--phase", type=str, default="all", choices=("all", "aggregate"))
    ap.add_argument("--v4-split-dir", type=str, default=str(V4_DIR_DEFAULT))
    ap.add_argument("--out-dir", type=str, default=str(ROUND2_DIR / "esm2_v44_head_2x2"))
    ap.add_argument("--oob-shards", type=int, default=1, choices=(1, 2))
    ap.add_argument("--devices", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop-jitter-prob", type=float, default=0.35)
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--skip-split-gate", action="store_true")

    ap.add_argument("--layer-sets", type=str, default="6,32,33;6,12,32,33")
    ap.add_argument("--pcs-grid", type=str, default="32,64")
    ap.add_argument("--stats-modes", type=str, default="logit2")
    ap.add_argument("--k-basis", type=int, default=128)
    ap.add_argument("--samples-per-nat", type=int, default=20)
    ap.add_argument("--extract-batch-size", type=int, default=128)
    ap.add_argument("--folds", type=str, default="0,1,2,3,4")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gen-protocols", type=str, default=DEFAULT_GEN_PROTOCOLS)
    ap.add_argument("--gen-seeds", type=int, default=3)
    ap.add_argument("--save-checkpoints", dest="save_checkpoints", action="store_true", default=True)
    ap.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false")
    ap.add_argument(
        "--fold-local-basis",
        action="store_true",
        default=False,
        help="Fit the unsupervised PCA basis B_l separately per fold (basis_exclude_folds=(fi,)) for zero test-fold overlap.",
    )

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
    run_2x2(args)


if __name__ == "__main__":
    main()
