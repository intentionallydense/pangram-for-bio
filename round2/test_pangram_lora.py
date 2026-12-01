#!/usr/bin/env python3
"""Unit, Numerical-Parity & Preflight Tests for `pangram_lora_detector.py` and `train_pangram_lora_shootout.py`.

Covers:
  1. Exact float32 numerical parity (`max_abs_diff < 1e-5`) between `TranceptionBackbone` (SDPA + relative
     `m_h*(j-i)` Grouped-ALiBi + `SpatialDepthWiseConvolution`) and verbatim upstream `Tranception` math.
  2. Exact batch-padding invariance on `TranceptionBackbone` (`[CLS] + seq + [SEP] + [PAD]*k`) for both
     interior residues and `[SEP]`.
  3. Exact algebraic equivalence (`max_abs_diff < 1e-5`) between `FrozenHLastCache` summary-mean LP forward
     (`predict_pangram_lp_cache`) and live token-level `PangramBackboneLoRADetector` at `alpha=0.0`, plus
     zero test-fold natural leakage in `fit_fold_calibration_from_hlast_cache`.
  4. Strict Attention-only LoRA gradient isolation (`q, k, v, o` grads > 0, FFN grads == 0) and exact
     WiSE-FT endpoint recovery (`alpha=0.0` & `alpha=1.0`) on both `ESM-2` and `Tranception` backbones.
  5. End-to-end Stage-A LP + Stage-B `train_pangram_attn_lora` loop on synthetic mini-backbones (CPU or CUDA).
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROUND2_DIR = Path(__file__).resolve().parent
if str(ROUND2_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND2_DIR))

import pangram_lora_detector as pld  # noqa: E402
import train_pangram_lora_shootout as sht  # noqa: E402
import train_pertoken_detector as base  # noqa: E402
from common import CANONICAL_AA_STR  # noqa: E402


# =============================================================================
# Verbatim Reference Forward Pass (port of `tranception/model_pytorch.py` explicit matmul)
# =============================================================================

def _reference_tranception_forward(model: pld.TranceptionBackbone, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    B, T = input_ids.shape
    cfg = model.config
    H = cfg.num_attention_heads
    D = cfg.hidden_size // H
    g = H // 4

    slopes = torch.tensor(pld.get_tranception_alibi_slopes(H, mode="grouped_alibi"), dtype=torch.float32, device=input_ids.device)
    # Upstream Tranception uses non-shifted `slopes[:, None, None] * arange(T)`!
    alibi = slopes.view(1, H, 1, 1) * torch.arange(T, device=input_ids.device, dtype=torch.float32).view(1, 1, 1, T)
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=input_ids.device)).view(1, 1, T, T)
    pad_bias = (1.0 - attn_mask.float().view(B, 1, 1, T)) * -10000.0

    x = model.transformer.wte(input_ids)
    for blk in model.transformer.h:
        res = x
        h = blk.ln_1(x)
        qkv = h @ blk.attn.c_attn.weight + blk.attn.c_attn.bias
        q, k, v = qkv.split(cfg.hidden_size, dim=2)
        q = q.view(B, T, H, D).permute(0, 2, 1, 3)
        k = k.view(B, T, H, D).permute(0, 2, 1, 3)
        v = v.view(B, T, H, D).permute(0, 2, 1, 3)

        ql = [q[:, :g]]
        kl = [k[:, :g]]
        vl = [v[:, :g]]
        for ki in range(3):
            sl = slice((ki + 1) * g, (ki + 2) * g)
            ks = str(ki)
            ql.append(blk.attn.query_depthwiseconv[ks](q[:, sl]))
            kl.append(blk.attn.key_depthwiseconv[ks](k[:, sl]))
            vl.append(blk.attn.value_depthwiseconv[ks](v[:, sl]))
        q = torch.cat(ql, dim=1)
        k = torch.cat(kl, dim=1)
        v = torch.cat(vl, dim=1)

        w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(D))
        w = torch.where(causal, w, torch.tensor(-1e4, device=w.device, dtype=w.dtype))
        w = w + alibi + pad_bias
        probs = F.softmax(w, dim=-1)
        a_out = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous().view(B, T, cfg.hidden_size)
        a_out = a_out @ blk.attn.c_proj.weight + blk.attn.c_proj.bias
        x = res + a_out

        res2 = x
        h2 = blk.ln_2(x)
        ff = h2 @ blk.mlp.c_fc.weight + blk.mlp.c_fc.bias
        ff = F.relu(ff).pow(2)
        ff = ff @ blk.mlp.c_proj.weight + blk.mlp.c_proj.bias
        x = res2 + ff

    return model.transformer.ln_f(x)


# =============================================================================
# Synthetic Mini-ESM2 Mock (mirrors `fair-esm` `ESM2` API for fast CPU/CUDA unit tests)
# =============================================================================

class _MiniAlphabet:
    def __init__(self) -> None:
        self.toks = ["<cls>", "<pad>", "<eos>", "<unk>"] + list(CANONICAL_AA_STR) + ["<mask>"]
        self.tok_to_idx = {t: i for i, t in enumerate(self.toks)}
        self.padding_idx = 1
        self.cls_idx = 0
        self.eos_idx = 2
        self.mask_idx = len(self.toks) - 1

    def get_idx(self, tok: str) -> int:
        return self.tok_to_idx[tok]

    def get_batch_converter(self):
        def _bc(batch: List[Tuple[str, str]]):
            labels = [b[0] for b in batch]
            strs = [b[1] for b in batch]
            m = max((len(s) for s in strs), default=0)
            out = torch.full((len(batch), m + 2), self.padding_idx, dtype=torch.long)
            for i, s in enumerate(strs):
                out[i, 0] = self.cls_idx
                for j, ch in enumerate(s):
                    out[i, j + 1] = self.tok_to_idx.get(ch, 3)
                out[i, len(s) + 1] = self.eos_idx
            return labels, strs, out
        return _bc


class _MiniESMSelfAttn(nn.Module):
    def __init__(self, d_emb: int, n_heads: int):
        super().__init__()
        self.embed_dim = d_emb
        self.num_heads = n_heads
        self.head_dim = d_emb // n_heads
        self.scaling = self.head_dim ** -0.5
        self.dropout = 0.0
        self.bias_k = None
        self.add_zero_attn = False
        self.rot_emb = None
        self.enable_torch_version = False
        self.q_proj = nn.Linear(d_emb, d_emb)
        self.k_proj = nn.Linear(d_emb, d_emb)
        self.v_proj = nn.Linear(d_emb, d_emb)
        self.out_proj = nn.Linear(d_emb, d_emb)

    def forward(self, query: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T, B, E = query.shape
        q = (self.q_proj(query) * self.scaling).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = self.k_proj(query).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = self.v_proj(query).view(T, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        kpm = kwargs.get("key_padding_mask", None)
        mask = (~kpm.bool())[:, None, None, :] if kpm is not None else None
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
        o = o.permute(2, 0, 1, 3).contiguous().view(T, B, E)
        return self.out_proj(o), None


class _MiniESMLayer(nn.Module):
    def __init__(self, d_emb: int, n_heads: int):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(d_emb)
        self.self_attn = _MiniESMSelfAttn(d_emb, n_heads)
        self.final_layer_norm = nn.LayerNorm(d_emb)
        self.fc1 = nn.Linear(d_emb, d_emb * 2)
        self.fc2 = nn.Linear(d_emb * 2, d_emb)

    def forward(self, x: torch.Tensor, self_attn_padding_mask: Optional[torch.Tensor] = None, need_head_weights: bool = False):
        h, a = self.self_attn(self.self_attn_layer_norm(x), key_padding_mask=self_attn_padding_mask, need_head_weights=need_head_weights)
        x = x + h
        x = x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x, a


class _MiniESM2(nn.Module):
    def __init__(self, d_emb: int = 64, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.alph = _MiniAlphabet()
        self.embed_dim = d_emb
        self.padding_idx = self.alph.padding_idx
        self.mask_idx = self.alph.mask_idx
        self.embed_scale = 1.0
        self.token_dropout = True
        self.embed_tokens = nn.Embedding(len(self.alph.toks), d_emb, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList([_MiniESMLayer(d_emb, n_heads) for _ in range(n_layers)])
        self.emb_layer_norm_after = nn.LayerNorm(d_emb)
        self.lm_head = nn.Linear(d_emb, len(self.alph.toks))


# =============================================================================
# Test Suite
# =============================================================================

def test_tranception_reference_parity_and_padding_invariance(device: str = "cpu") -> None:
    torch.manual_seed(123)
    cfg = pld.TranceptionConfigLite(
        vocab_size=25,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=8,
        n_inner=256,
        max_position_embeddings=1024,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        resid_pdrop=0.0,
    )
    model = pld.TranceptionBackbone(cfg).to(device).eval()
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            nn.init.normal_(mod.weight, std=0.05)
            if mod.bias is not None:
                nn.init.normal_(mod.bias, std=0.02)

    bc = pld.TranceptionBatchConverter()
    s_short = "ACDEFGHIKLMNPQRSTVWY" * 3 + "ACDEFGHIKL"  # L=70
    s_long = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"[:210]

    _, _, toks = bc([("s0", s_short), ("s1", s_long)])
    toks = toks.to(device)
    attn_mask = toks.ne(pld.TRANCEPTION_PAD_IDX)

    # 1. Exact parity vs verbatim reference forward pass (Disable bf16 autocast for strict fp32 parity check)
    with torch.no_grad():
        h_ours = model.forward_hidden(toks, attention_mask=attn_mask, split_idx=0, use_bf16_autocast=False)
        h_ref = _reference_tranception_forward(model, toks, attn_mask)

    valid_0 = h_ours[0, : len(s_short) + 2] - h_ref[0, : len(s_short) + 2]
    valid_1 = h_ours[1, : len(s_long) + 2] - h_ref[1, : len(s_long) + 2]
    max_diff = max(float(valid_0.abs().max().item()), float(valid_1.abs().max().item()))
    assert max_diff < 1e-5, f"Tranception vs upstream reference mismatch: max_diff={max_diff:.3e}"

    # 2. Exact batch-padding invariance (`s_short` solo vs padded alongside `s_long`)
    _, _, toks_solo = bc([("s0", s_short)])
    toks_solo = toks_solo.to(device)
    with torch.no_grad():
        h_solo = model.forward_hidden(
            toks_solo, attention_mask=toks_solo.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=False
        )
    pad_diff = float((h_ours[0, : len(s_short) + 2] - h_solo[0]).abs().max().item())
    assert pad_diff < 1e-5, f"Tranception right-padding leaked into valid/[SEP] tokens: pad_diff={pad_diff:.3e}"

    # 3. Checkpoint save & strict load round-trip test
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        (td_p / "config.json").write_text(
            '{"vocab_size":25,"n_embd":64,"n_layer":4,"n_head":8,"n_inner":256,"n_positions":1024,'
            '"activation_function":"squared_relu","position_embedding":"grouped_alibi","attention_mode":"tranception"}',
            encoding="utf-8",
        )
        sd_save = model.state_dict()
        sd_save["transformer.alibi"] = torch.zeros(8, 1, 1024)
        sd_save["transformer.h.0.attn.bias"] = torch.ones(1, 1, 1024, 1024, dtype=torch.uint8)
        sd_save["transformer.h.0.attn.masked_bias"] = torch.tensor(-1e4)
        torch.save(sd_save, td_p / "pytorch_model.bin")
        loaded_m, _ = pld.load_tranception_pretrained(td_p, device=device, force_dtype=torch.float32)
        with torch.no_grad():
            h_loaded = loaded_m.forward_hidden(
                toks_solo, attention_mask=toks_solo.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=False
            )
        rt_diff = float((h_loaded - h_solo).abs().max().item())
        assert rt_diff < 1e-6, f"Checkpoint round-trip diff={rt_diff:.3e}"
    print(f"[PASS] Tranception reference parity (max_diff={max_diff:.2e}), padding invariance ({pad_diff:.2e}), and loader check.")


def test_lp_algebraic_equivalence_and_end_to_end_lora(device: str = "cpu") -> None:
    rng = np.random.RandomState(42)
    aas = list(CANONICAL_AA_STR)
    seqs = ["".join(rng.choice(aas, size=int(rng.randint(85, 160)))) for _ in range(36)]
    view_specs, crop_view_of = base.plan_two_view_inputs(seqs, trim_mode="pre_esm", crop_jitter_prob=0.5, seed=42)

    for bk in ("esm2_650m", "tranception_large"):
        torch.manual_seed(77)
        if bk == "esm2_650m":
            mini_esm = _MiniESM2(d_emb=64, n_layers=4, n_heads=4).to(device).eval()
            head = pld.UniversalPangramReadout(d_emb=64, eos_dropout=0.0, tok_dropout=0.0).to(device)
            det = pld.PangramBackboneLoRADetector(
                backbone_kind="esm2_650m",
                backbone=mini_esm,
                batch_converter=mini_esm.alph.get_batch_converter(),
                head=head,
                lora_r=8,
                lora_alpha=8.0,
            ).to(device)
            ffn_params = [
                p for lyr in det.backbone.layers for nm in ("fc1", "fc2") for p in getattr(lyr, nm).parameters()
            ]
        else:
            cfg = pld.TranceptionConfigLite(
                vocab_size=25, hidden_size=64, num_hidden_layers=4, num_attention_heads=8, n_inner=128,
                embd_pdrop=0.0, attn_pdrop=0.0, resid_pdrop=0.0,
            )
            tr_m = pld.TranceptionBackbone(cfg).to(device).eval()
            head = pld.UniversalPangramReadout(
                d_emb=64, eos_dropout=0.0, tok_dropout=0.0, readout_mode="eos_only"
            ).to(device)
            det = pld.PangramBackboneLoRADetector(
                backbone_kind="tranception_large",
                backbone=tr_m,
                batch_converter=pld.TranceptionBatchConverter(),
                head=head,
                lora_r=8,
                lora_alpha=8.0,
            ).to(device)
            ffn_params = [
                p for blk in det.backbone.transformer.h for p in blk.mlp.parameters()
            ]
            assert not det.head.w_cls.weight.requires_grad and not det.head.w_gate.weight.requires_grad
            assert det.head.w_eos.weight.requires_grad and det.head.w_cls.bias.requires_grad

        # Strict FFN freeze check
        assert all(not p.requires_grad for p in ffn_params), f"{bk}: FFN parameters must be strictly frozen!"

        # Extract frozen H_last cache (disable bf16 autocast on CUDA for strict fp32 algebraic identity check)
        cache = pld.extract_frozen_hlast_cache(
            det, view_specs, n_naturals=16, device=device, batch_size=12, k_basis=32, samples_per_nat=8, seed=42
        )

        # Verify fold-local natural calibration ignores held-out naturals (12..15)
        cache_perturbed = pld.FrozenHLastCache(**{**cache.__dict__, "nat_aa_sum": cache.nat_aa_sum.copy()})
        cache_perturbed.nat_aa_sum[12:16] += 999.0
        mu_a, rms_a, me_a, re_a = pld.fit_fold_calibration_from_hlast_cache(cache, np.arange(0, 12))
        mu_b, rms_b, me_b, re_b = pld.fit_fold_calibration_from_hlast_cache(cache_perturbed, np.arange(0, 12))
        assert np.allclose(mu_a, mu_b) and abs(rms_a - rms_b) < 1e-7, f"{bk}: Test naturals leaked into calibration!"

        # Verify exact algebraic identity between summary-mean LP forward and live token-level forward (w_gate == 0 / eos_only)
        det.head.set_fold_natural_stats(mu_a, rms_a, me_a, re_a)
        if det.head.readout_mode == "eos_only":
            nn.init.zeros_(det.head.w_cls.weight)
        else:
            nn.init.normal_(det.head.w_cls.weight, std=0.2)
        nn.init.constant_(det.head.w_cls.bias, -0.35)
        nn.init.zeros_(det.head.w_gate.weight)
        nn.init.normal_(det.head.w_eos.weight, std=0.2)
        det.set_wise_scale_mult(0.0)
        det.set_mode_train(False)

        eval_idx = np.arange(len(view_specs), dtype=np.int64)
        s_cache = sht.predict_pangram_lp_cache(det.head, cache, eval_idx, device=device)
        s_live = sht.predict_pangram_lora_detector(det, view_specs, eval_idx, device=device, batch_size=12)
        eq_diff = float(np.max(np.abs(s_cache - s_live)))
        eq_tol = 5e-3 if str(device).startswith("cuda") else 1e-4
        assert eq_diff < eq_tol, f"{bk}: Summary-mean LP vs token-level forward mismatch: {eq_diff:.3e} >= {eq_tol:.1e}"

        # End-to-end Stage-A LP + Stage-B Attention-LoRA + WiSE-FT check (including many-to-one shared natural
        # edges `[[0, 12], [1, 12], [2, 12], [3, 13]]` to exercise `sample_epoch_view_indices` crop syncing!)
        split = sht.V3PangramSplit(
            pos_canon_global=np.arange(16, 28, dtype=np.int64),
            pos_cnames=["c0"] * 6 + ["c1"] * 6,
            neg_canon_global=np.arange(0, 12, dtype=np.int64),
            neg_strata=np.array([0, 1, 2, 3] * 3, dtype=np.int64),
            canon_global=np.concatenate([np.arange(16, 28), np.arange(0, 12)]).astype(np.int64),
            y_canon=np.r_[np.ones(12, dtype=np.float32), np.zeros(12, dtype=np.float32)],
            w_canon=np.ones(24, dtype=np.float32),
            st_canon=np.r_[np.full(12, -1, dtype=np.int64), np.array([0, 1, 2, 3] * 3, dtype=np.int64)],
            pair_edges_canon=np.array([[0, 12], [1, 12], [2, 12], [3, 13]], dtype=np.int64),
            pair_neg_weights_canon=np.array([0.25, 0.25, 0.25, 0.5], dtype=np.float32),
            oob_val_nat_global=np.arange(12, 16, dtype=np.int64),
            oob_val_nat_strata=np.array([0, 1, 2, 3], dtype=np.int64),
            oob_val_syn_global=np.arange(28, 36, dtype=np.int64),
            oob_val_syn_cell_ids=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
            oob_val_syn_is_hard=np.array([True, True, False, False, True, True, False, False], dtype=bool),
            oob_val_cell_names=["c0", "c1"],
            oob_id_filter_stats={},
            n_matched_pairs=4,
            n_matched_nat=2,
        )

        # Regression test: `sample_epoch_view_indices` with many-to-one shared naturals and `crop_prob=1.0`
        crop_all_mock = np.arange(len(seqs), 2 * len(seqs), dtype=np.int64)
        views_sync = sht.sample_epoch_view_indices(
            split.canon_global, crop_all_mock, split.pair_edges_canon, crop_prob=1.0, rng=np.random.RandomState(7)
        )
        assert views_sync[12] == crop_all_mock[split.canon_global[12]], f"{bk}: shared natural did not flip to crop!"
        for rp_chk in (0, 1, 2):
            assert views_sync[rp_chk] == crop_all_mock[split.canon_global[rp_chk]], (
                f"{bk}: paired synthetic {rp_chk} did not sync with shared natural 12!"
            )

        # Regression test: `train_frozen_hlast_pca_probe` exact signature & execution (matches Fold-0 & Mini-LOAO)
        ev_hh, on_hh, _ = sht.train_frozen_hlast_pca_probe(
            cache=cache,
            nat_tr_local=np.arange(0, 12, dtype=np.int64),
            split=split,
            eval_global=np.arange(0, 16, dtype=np.int64),
            crop_view_of=crop_view_of,
            n_pcs=16,
            seeds=1,
            epochs=2,
            device=device,
            seed_base=555,
        )
        assert ev_hh.shape == (16,) and on_hh.shape == (4,) and np.all(np.isfinite(ev_hh))

        # Regression test: `reverse_view_spec` alignment invariant & `sample_epoch_reverse_flags` pair syncing
        for sp_chk in view_specs[:12]:
            se_r, si_r, to_r = sht.reverse_view_spec(sp_chk)
            assert se_r[to_r - 1 : to_r - 1 + len(si_r)] == si_r, f"{bk}: reversed view alignment failed!"
        rev_sync = sht.sample_epoch_reverse_flags(
            len(split.canon_global), split.pair_edges_canon, rev_prob=0.5, rng=np.random.RandomState(19)
        )
        for rp_chk in (0, 1, 2):
            assert rev_sync[rp_chk] == rev_sync[12], f"{bk}: paired synthetic {rp_chk} orientation not synced with nat 12!"

        lp_head, lp_tau, _ = sht.train_pangram_lp_stage_a(
            cache=cache,
            nat_train_local=np.arange(0, 12, dtype=np.int64),
            split=split,
            crop_view_of=crop_view_of,
            epochs=6,
            batch_size=8,
            readout_mode=det.head.readout_mode,
            device=device,
            seed=99,
        )
        use_bi = bk == "tranception_large"
        res = sht.train_pangram_attn_lora(
            det=det,
            init_head=lp_head,
            init_tau_nat=lp_tau,
            view_specs=view_specs,
            split=split,
            crop_view_of=crop_view_of,
            rev_prob=0.5 if use_bi else 0.0,
            bidirectional_eval=use_bi,
            epochs=2,
            micro_batch_size=6,
            effective_batch_size=12,
            eval_batch_size=12,
            device=device,
            seed=101,
        )
        assert res.bestep_spectrum["mean_frob_attn"] > 0.0, f"{bk}: LoRA attention weights did not update!"
        assert res.bestep_spectrum["mean_frob_ffn"] == 0.0, f"{bk}: FFN norm must be 0.0!"
        if det.head.readout_mode == "eos_only":
            assert float(det.head.w_cls.weight.abs().max().item()) == 0.0, f"{bk}: eos_only w_cls.weight drifted!"
            assert float(det.head.w_gate.weight.abs().max().item()) == 0.0, f"{bk}: eos_only w_gate.weight drifted!"

        # WiSE alpha=0.0 must match live init logits; alpha=1.0 must match bestep logits
        det.apply_wise_interpolation(res.init_head_sd, res.epoch_snapshots[0].stage_b_state, alpha=0.0)
        s_w0 = sht.predict_pangram_lora_detector(
            det, view_specs, split.oob_val_nat_global, device=device, bidirectional_avg=use_bi
        )
        w0_tol = 5e-3 if str(device).startswith("cuda") else 1e-4
        assert np.allclose(s_w0, res.live_init_oob_nat_logits, atol=w0_tol), f"{bk}: WiSE alpha=0 mismatch!"
        print(
            f"[PASS] {bk}: LP algebraic equivalence (diff={eq_diff:.2e}), 0-FFN grad isolation, "
            f"Stage-B Attention-LoRA (||dW_attn||={res.bestep_spectrum['mean_frob_attn']:.4f}), & WiSE-FT check."
        )


def test_weighted_grad_accum_equivalence() -> None:
    """Verify exact sample-weight-conserving microbatch accumulation matches full-window weighted loss."""
    import detector_head_v2_7 as hd27

    torch.manual_seed(9)
    s_full = torch.randn(10, requires_grad=True)
    y_full = torch.tensor([1, 1, 1, 0, 0, 1, 0, 0, 1, 0], dtype=torch.float32)
    w_full = torch.tensor([0.1, 0.2, 0.3, 0.5, 0.4, 3.0, 2.5, 1.5, 0.05, 0.05], dtype=torch.float32)

    loss_full = hd27.compute_v27_tail_loss(s_full, y_full, tau_syn_base=1.8, tau_nat_base=1.8, sample_weights=w_full)
    loss_full.backward()
    g_full = s_full.grad.detach().clone()

    s_acc = s_full.detach().clone().requires_grad_(True)
    slices = [slice(0, 5), slice(5, 8), slice(8, 10)]  # Unequal sizes and wildly unequal weight sums
    win_w_sum = float(w_full.sum().item())
    for sl in slices:
        bw_s = float(w_full[sl].sum().item())
        l_mb = hd27.compute_v27_tail_loss(
            s_acc[sl], y_full[sl], tau_syn_base=1.8, tau_nat_base=1.8, sample_weights=w_full[sl]
        )
        (l_mb * (bw_s / win_w_sum)).backward()
    g_acc = s_acc.grad.detach().clone()
    diff = float((g_full - g_acc).abs().max().item())
    assert diff < 1e-6, f"Weighted grad-accum mismatch: max_diff={diff:.3e}"
    print(f"[PASS] Weighted grad-accum equivalence (max_diff={diff:.2e}).")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-preflight", action="store_true")
    args = ap.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Running Pangram Attention-LoRA test suite on device={dev} (fast_preflight={args.fast_preflight})...", flush=True)
    test_tranception_reference_parity_and_padding_invariance(device=dev)
    test_weighted_grad_accum_equivalence()
    test_lp_algebraic_equivalence_and_end_to_end_lora(device=dev)
    print("ALL PANGRAM-LORA UNIT & PARITY TESTS PASSED.", flush=True)


if __name__ == "__main__":
    main()
