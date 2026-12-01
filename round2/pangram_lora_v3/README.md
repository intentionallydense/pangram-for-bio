# Pangram-Style Attention-Only LoRA + `H_last` Readout Shootout (`pangram_lora_v3`)

## Purpose & Provenance
Head-to-head Fold-0 benchmark testing a universal, backbone-agnostic **Pangram-style detector wrapper** (inspired by *Pangram 4 Technical Report*, `arXiv:2607.27183`) across two fundamentally different pLM pretraining paradigms:

- **GPU 0 — `ESM-2 650M`** (`esm2_t33_650M_UR50D`, 33-layer bidirectional MLM, `d_emb=1280`):
  - Attention-only LoRA (`q_proj, k_proj, v_proj, out_proj`, `r=16, alpha=16, dropout=0.10`, **zero** FFN `fc1/fc2` adapters) on `L12..33` (`0.5x` early LR taper on `L12..15`).
- **GPU 1 — `Tranception_Large`** (`OATML-Markslab/Tranception_Large`, 36-layer causal autoregressive pLM with Grouped-ALiBi + multi-scale `SpatialDepthWiseConvolution` on heads `5..19`, `d_emb=1280`):
  - Pure-PyTorch loader (`TranceptionBackbone` in `round2/pangram_lora_detector.py`) verified to `<1e-6` float32 parity with upstream `tranception/model_pytorch.py`, using relative `m_h * (j - i)` ALiBi offsets to preserve full `bfloat16` mantissa precision across long sequences.
  - Attention-only LoRA (`c_attn` split into 3 independent `q, k, v` rank-16 adapters + `c_proj` `out` rank-16 adapter, **zero** FFN `mlp.c_fc/c_proj` adapters) on `L13..36` (`0.5x` early LR taper on `L13..16`).
- **Universal Last-Layer Readout (`UniversalPangramReadout`, 3,841 trainable parameters):**
  - Reads **only** `H_last` (zero intermediate layer taps, zero vocab-logit requirements).
  - Fold-local per-AA hidden-state centering (`mu_aa`, `inv_rms_tok`) + `<eos>`/`[SEP]` centering (`mu_eos`, `inv_rms_eos`) fitted strictly on training naturals.
  - Warm-started via exact algebraic LP-FT (`w_gate=0` linear probe warmup on frozen `H_last`, followed by 3 epochs of joint Attention-LoRA + readout fine-tuning under OOB-anchored `StratumNatQuantileTracker` + `compute_v27_tail_loss`, plus all-epoch `WiSE-FT` interpolation selected on `<25%-ID` MMseqs2 OOB `cb_pAUC@2%`).

## Code & Scripts
- Detector & pure-PyTorch Tranception module: `round2/pangram_lora_detector.py`
- 2-GPU Fold-0 + Clean W5.5 + Mini-LOAO trainer & aggregator: `round2/train_pangram_lora_shootout.py`
- Parity & unit tests: `round2/test_pangram_lora.py`
- Vast.ai orchestration: `vast/pangram_lora_config.sh`, `vast/pangram_lora_run.sh`, `vast/pangram_lora_remote.sh`, `vast/pangram_lora_teardown.sh`

## Exact Data & Split Parity (Zero Lockbox Touch)
Uses the exact `v3 + add_bg` Waves 2–7.1 + `AuxNatV26` + `matched_family_pairs_v3_w71` Fold-0 split, sample weights, template-sibling natural exclusions, and Clean Wave-5.5 `<25%-ID` manifest (`2,522` clean / `2,682` total seqs across 13 cells), aligned byte-for-byte on `global_idx` with `round2/v3_run5_backup/oof_predictions_v3.tsv` (`ESM-2 v3` frozen `188d` head). Zero viral/pilot lockbox files are touched.

## Outputs in This Directory
- `shootout_report.txt` — Full side-by-side Fold-0 Part-B, Clean W5.5, subgroup calibration, MMseqs2 `>=25%-ID` synthetic-homolog FP audit, Mini-LOAO (`PoET-2`, `EvoDiff`, `Dayhoff`, `ProtMamba`), per-cell deltas, and cross-backbone correlation report.
- `shootout_summary.json` — Structured metrics JSON.
- `oof_predictions_pangram_f0.tsv` & `wave55_predictions_pangram_f0.tsv` — Sequence-level Fold-0 and Wave-5.5 predictions (`global_idx`-aligned).
- `esm2_650m/` & `tranception_large/` — Per-backbone `results_fold0.pt`, checkpoints, and GPU logs.
- `systemd.log` & `vast_pangram_lora_runner.log` — Isolated `systemd-run --user` and Vast runner logs.
