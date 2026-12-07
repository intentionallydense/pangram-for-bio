# Unified `v4.4` Jointly `<25%-ID`-Clustered 5-Fold Split (`round2/v4_split/`)

## Purpose & Provenance
Single-source-of-truth dataset & split for all upcoming **multi-way detector-base shootouts**, **iso-compute architecture comparisons**, **classical/frozen baselines**, and **generalization (`LOAO` / `Strict-LOFO` / `Strict-LOCO`)** evaluations in `pangram-bio`.

Built reproducibly from the existing filtered Round-2 through Wave-7.2 sequence pools + `natural_strata_12k.fasta` + `natural_aux_hardmine_v26.fasta` + `natural_matched_family_v3_w71.fasta` with **zero model evaluation on any viral lockbox** (`pg2_fulldist_clean` retains the 200 unconditional sequences merged into Wave-5 Part-B; the other 19 old `sequences_pilot/` ablation files are completely outside `v4`).

## Scripts & Tests
- **Viral reference builder:** [`round2/build_viral_natural_reference.py`](/home/iodide/projects/pangram-bio/round2/build_viral_natural_reference.py) ([`round2/README_viral_natural_reference.md`](/home/iodide/projects/pangram-bio/round2/README_viral_natural_reference.md))
- **Unified split builder (`v4.4`):** [`round2/build_v4_unified_split.py`](/home/iodide/projects/pangram-bio/round2/build_v4_unified_split.py)
- **End-to-end `v4.4` rebuild & forensic audit runner:** [`round2/run_v44_rebuild_and_audit.sh`](/home/iodide/projects/pangram-bio/round2/run_v44_rebuild_and_audit.sh)
- **Hard pre-GPU split & provenance gate:** [`round2/pre_gpu_split_gate.py`](/home/iodide/projects/pangram-bio/round2/pre_gpu_split_gate.py)
- **Single-source loader + SHA-256 verifier:** [`round2/v4_split/v4_split_loader.py`](/home/iodide/projects/pangram-bio/round2/v4_split/v4_split_loader.py)
- **Independent forensic audit:** [`round2/audit_v4_split_health.py`](/home/iodide/projects/pangram-bio/round2/audit_v4_split_health.py)
- **Pre-GPU deep leakage & classical baseline audit:** [`round2/audit_v4_pre_gpu.py`](/home/iodide/projects/pangram-bio/round2/audit_v4_pre_gpu.py) ([`README_v4_pre_gpu_audit.md`](/home/iodide/projects/pangram-bio/round2/v4_split/README_v4_pre_gpu_audit.md))
- **Invariant & shootout wiring tests:** [`round2/test_v4_unified_split.py`](/home/iodide/projects/pangram-bio/round2/test_v4_unified_split.py) (**9/9 PASS**)
- **Shootout integration:** [`round2/train_pangram_lora_shootout.py`](/home/iodide/projects/pangram-bio/round2/train_pangram_lora_shootout.py) (`--split-version v4 --v4-split-dir round2/v4_split`; runs `pre_gpu_split_gate` on load, stamps & verifies `split_sha256` across `FrozenHLastCache`, `results_fold*.pt`, `shootout_summary.json`, and `shootout_report.txt`)

## Generated Artifacts in This Directory (`v4.4`)
- `v4_sequences.tsv` (`107,331` active rows: `33,712` unbiased `bg_nat` at contiguous indices `0..33,711`, `65,839` `syn` across all 31 cells with `min_cell_fold_n = 103`, `7,780` `mf_train_only` naturals)
- `v4_matched_pairs.tsv` (`25,095` active 1:1 synthetic–natural matched-family pairs, **100% same-component and same-shard**, including verified `Post2021_Temporal` + `Excised_Domains` Wave-7.2 mirrors)
- `v4_viral_exclusions.tsv` (`13,048` strictly symmetric viral exclusions against `viral_ref_sprot_clean.fasta` + `viral_ref_large_nr90.fasta`, `0` `manifest_flag_only`)
- `v4_split_metadata.json` (cryptographic `provenance` block `split_sha256 = cbdd01a5dedb3ea1...`, `v44_build_params`, fold×cell, fold×stratum, `fold_neff`, and generalization-protocol metadata)

## What `v4.4` Fixed Over `v4.2` / `v4.3`
1. **Zero strong partial-domain cross-fold leaks (`2.A.1`, `212 -> 0`):** Added `--strong-onesided-id 0.30 --strong-onesided-evalue 1e-15` to the full all-vs-all `uf_m0` graph in `build_v4_unified_split.py` (clean full rebuild including Wave 7.2 + homolog prompt-sibling bridge screening). Fold-0 cross-fold `e <= 1e-20` and `fid >= 0.30 & e <= 1e-15` partial-domain leaks dropped to **`0 / 0 / 0 / 0`** across all four class pairs while keeping `max_component_size = 423` (zero hairball).
2. **`K = 5` per-`(cell, component)` cap on mode-collapsed DPLM-2 uncond cells:** Retains all novel Wave-7.2 families while capping redundant clones at `<= 5/component` (`409` dropped in `dplm2_650m_uncond`, `537` in `dplm2_650m_uncond_soft`, `144` stranded `mf_train_only` pruned) and repacking evenly across 5 folds:
   - `dplm2_650m_uncond`: `N = 891` (`[178, 178, 178, 179, 178]`), `354` comps, `tot_Neff`: `110.5 -> 251.1` (`2.3×`), per-fold `N_eff = [50.5, 49.5, 50.0, 50.3, 50.9]`.
   - `dplm2_650m_uncond_soft`: `N = 1,052` (`[211, 210, 210, 211, 210]`), `503` comps, `tot_Neff`: `99.2 -> 333.1` (`3.4×`), Fold-3 `N_eff`: `8.7 -> 66.9` (`7.7×`).
   - Joint Wave-7.2 + Wave-7.1 pure-SHA Q(L) balancing boosted `zymctrl_base` to `519` (`[104, 103, 104, 104, 104]`, `min_cell_f = 103`, `wPos max/min: 5.04× -> 3.17×`, `posESS = 91.2%`).
3. **Higher-`N_eff` 1-shard OOB subfold selection (`2.A.2`):** `_pick_best_oob_subfold()` in `v4_split_loader.py` deterministically selects the higher-`N_eff` subfold of `oob_fold` (Fold 0 picks `shard 3`: `natNeff = 2,757 / allNeff = 3,071` vs `shard 2`'s `1,100 / 553`; every fold's 1-shard OOB now has `natNeff >= 2,090`).
4. **Water-filled `w_bg` + `8%` global `bg` floor (`2.A.3`):** `_waterfill_bg_weights()` eliminates paired `bg_nat` double-dipping and duplicate per-epoch visits while preserving exact `25.0/25.0/25.0/25.0%` per-stratum totals across all 33 protocols (`full`: `mf_scale = 1.00`, `negESS`: `69.2% -> 74.0%`, `Pre/Exc` unpaired ratio `7.5× -> 3.4×`, `max_w`: `6.26 -> 4.83`; `lofo_diffusion_strict`: `mf_scale = 0.91`, `negESS = 74.5%`, `Pre2021 bg = 8.0%`, ratio `10.6× -> 3.5×`).

## What `v4.3` Added Over `v4.2`
1. **Pinned-shard append-only Wave 7.2 + unlocked Wave 7.1 ZymCTRL ingestion (`+3,134` clean `syn` rows):**
   - Preserves rows `0..104,473` (`v4.2`) byte-for-byte with zero shard reshuffling (`base_split_sha256 = 5f9327d2f2b67087...`).
   - Bidirectional `--alignment-mode 3` viral scrubbing (`sprot_clean` `-s 7.5` + `large_nr90` `-s 5.7`, exact natural-scrub symmetry) caught and removed `1,955` viral candidates missed by Wave 7.2's mode-2 `sprot_clean`-only filter.
   - Bidirectional `--alignment-mode 3` zero-bridging gate (including homolog prompt siblings in `clusters_*_w72_*.json`, exact `(pdb, ctx, ec, acc)` templates, `fid>=0.48` 1-sided, and `fid>=0.35 & max_cov>=0.80 & e<=1e-10` single-domain containment) dropped `358` cross-shard bridges (`72` multi-shard homolog prompt clusters) -> **`0` cross-shard bridges**.
   - Leak-free Q(L) balancing unlocked `zymctrl_base` (`322 -> 479`, `[96, 95, 96, 96, 96]` across folds; min per-fold cell count jumped `64 -> 95`) and `zymctrl_fulldist` (`995 -> 1,105`, `KS=0.0730`), while boosting `dplm2_650m_uncond` (`657 -> 1,138`), `dplm2_650m_uncond_soft` (`862 -> 1,429`), and `Post2021`/`Excised` matched structure/homolog cells (`+1,819` pairs).
2. **Cryptographic `split_sha256` provenance + hard `pre_gpu_split_gate.py`:**
   - Every `load_v4_dataset()` verifies TSV SHA-256s against `v4_split_metadata.json['provenance']` (`split_sha256 = d939d558aa3bf33b...`).
   - `pre_gpu_split_gate.py` enforces pinned-base immutability, duplicate/length hygiene, 5-fold zero-leakage, 18-protocol negative weight parity (`25/25/25/25%`), and Fold `N_eff` before any `train_pangram_lora_shootout.py` worker or `vast/pangram_lora_run.sh` GPU rental.
   - Also fixed missing `V4Split.oob_id_filter_stats` (`train_pangram_lora_shootout.py` worker checkpoint save) and added `round2/v4_split/` staging to `vast/pangram_lora_run.sh`.

## What `v4.2` Fixed Over `v4.1`
1. **Zero exact-parent cross-fold leaks (`85 -> 0`):** Fixed `build_v4_unified_split.py` to retain all `1,022` active–active matched pairs whose natural lives in `AuxV26`/`Nat12k` (`22,021 -> 23,043` active pairs, `0` cross-shard) AND indexed natural FASTA `acc=`/`pdb=`/`template=` headers into the template graph (`0` cross-fold `syn(pdb/ctx) <-> nat(acc/pdb)` leaks).
2. **Zero `>=50%`-ID 1-sided truncated-copy / excised-domain leaks (`619 -> 0`):** Added tiered `>=50%`-ID 1-sided edges (`max(qcov,tcov)>=0.50`) alongside bidirectional `cov_mode=0` (`25%..50%` ID), keeping max component size at `364` (zero hairball) and Fold-0 `N_eff = 3,946.5` (`2,280–3,947` across folds).
3. **Exact `(nat_stratum, wave)` fold & 10-shard balance:** Added `(nat_stratum, wave)` (`w=3.0`) to hierarchical packing (`fold p=1.000`, `10-shard p=1.000`, `aux26%` span `<= 0.21 pp` across all 4 strata vs `10.5 pp` in `v4.1`).
4. **Aligned training, OOB selection, Stage-B cropping, and reporting:**
   - Balanced OOB checkpoint/WiSE-FT selection (`compute_oob_val_metrics_v27`) and Stage-B `tau_nat` anchoring (`update_from_oob_nat`) to 25%/stratum natural weighting, and replaced the inverted `oob_val_syn_is_hard` weighting with uniform `cb_pauc2_bal` across all active cells.
   - Balanced total training negative mass (`w_bg + w_mf`) to ~`25/25/25/25` across strata after accounting for matched-family negative weights.
   - Fixed the Stage-B `0.35 × 0.35 = 10.3%` double-Bernoulli cropping bug with pair-synced load-time Stage-A views (`~1.35×` cache) + dynamic on-the-fly pair-synced Stage-B cropping (true `35%` per epoch, `0` asymmetric eligible pairs).
   - Updated `shootout_report.txt` to make balanced `_bal` metrics, `family_slices` (including conditioning-macro `neutral_19`), and `Nat12k`-vs-`AuxV26` FPR primary, fixed Section 2b to exclude OOB synthetics and use `--alignment-mode 3`, and exposed `--gen-protocols` for all `lofo_*`/`loco_*` protocols.
   - Extended `construct_normalizer.py` with Met-cleaved N-term vector caps (`GSS`/`GGS`/`GSHM`/`GSH`/`GS`/`G` before tags/proteases) and switched `audit_v4_pre_gpu.py` adversarial validation to `GroupKFold(component_id)`.

## What `v4.1` Fixed Over `v4.0`
1. **Fixed silent MMseqs2 `--alignment-mode 2` bug:** Added `--alignment-mode 3` (exact Smith-Waterman backtrace `fident`) and `-e 5e-2` buffer across both viral scrubbing and all-vs-all clustering (`--cov-mode 0`, `min(qcov, tcov) >= 0.50` to prevent single-linkage multi-domain hairballs). Bidirectional cross-fold leakage dropped to **`0.02%–0.10%`** (`0` hits `>=50%-ID`) across all four train/test class pairs.
2. **Strictly symmetric large natural viral scrubbing (`c30_e5e2`):** Removed the asymmetric `manifest_flag_only` shortcut (`2,582` syn-only drops in `v4.0`) and scrubbed all `syn`, `bg_nat`, and `mf_train_only` identically against `viral_ref_sprot_clean.fasta` (`17,695`, `-s 7.5`) + `viral_ref_large_nr90.fasta` (`367,757` RefSeq Viral + PDB viral + clean Swiss-Prot NR90 clusters, `-s 5.7`) at `>=25%-ID, max(qcov,tcov)>=0.30, e<=5e-2, --alignment-mode 3`. Removed `12,446` viral/phage sequences symmetrically (`2,732` `bg_nat`, `8,796` `syn`, `916` `mf_train_only`); residual Fold-0 `c30` viral rate is **`0.01%`** identically on train `syn` and train `nat` (`0` `>=50%-ID`).
3. **Hierarchical `N_eff`-balanced packing + per-`(cell, wave)` balance:** Replaced naive 10-shard packing (which stacked the #1 and #2 largest components into Fold 0, crushing Fold-0 `N_eff` to `467.9`) with 2-stage fold->subfold packing optimizing global & per-cell $\sum c^2$ plus per-`(cell, wave)` mixes. Fold-0 `N_eff` jumped **5.0× (`467.9 -> 2,343.1`)**, `progen2_xlarge_base` Fold-0 adversarial AUC dropped `0.607 -> 0.525`, `dplm2_650m_uncond` 5-fold TPR std halved (`±9.4% -> ±4.4%`), and `kmer23_tfidf_lr` Fold-0 gap vanished (`+0.0081 -> +0.0002`).
4. **Stratum-balanced eval metrics:** Added exact 25%/stratum `pb_cb_pauc2_bal`, `pb_tpr1_pool_bal`, balanced `family_slices`, balanced LOAO metrics, and `Nat12k`-vs-`AuxV26` per-stratum FPR logging in `train_pangram_lora_shootout.py` while retaining all `6,684` unbiased test naturals per fold (`2.79×` v3) for statistical power.

## Verified `v4.0` -> `v4.1` -> `v4.2` Audit Summary (Fold 0 & 5-Fold)
| Audit Metric | `v3` | `v4.0` | `v4.1` | `v4.2` |
|---|---:|---:|---:|---:|
| Active corpus (`bg_nat` / `syn` / `mf_only`) | 39.9k / 61k | 36,386 / 67,833 / 9,730 | 33,697 / 62,853 / 7,924 | **33,697 / 62,853 / 7,924** |
| Active matched pairs (same-shard) | — | — | 22,021 (`1,022` dropped) | **23,043 (100% same-shard)** |
| Exact / construct-trimmed dups / template leaks | 0 / 0 / 19.5% | 0 / 0 / 0.00% | 0 / 0 / 0.00% (`85` nat-acc leaks) | **0 / 0 / 0.00% (`0` nat-acc leaks)** |
| `eval_syn` vs `train_syn` (`bidir` / `1-sided >=50%-ID`) | 41.7% / — | 4.02%* / — | 0.10% / >0 | **0.11% / 0** (`--alignment-mode 3`) |
| `eval_nat` vs `train_nat` (`bidir` / `1-sided >=50%-ID`) | 12.9% / — | 2.95%* / — | 0.09% / >0 | **0.16% / 0** |
| `eval_syn` vs `train_nat` / `eval_nat` vs `train_syn` (`>=50%` 1-sided) | 30.8% / 9.4% | 2.00%* / 2.80%* | 0.02% / 0.07% (`619` corpus 1-sided `>=50%`) | **0.04% / 0.09% (`0` `>=50%` 1-sided)** |
| Residual viral rate (`train_syn` / `train_nat`, `c30`) | 4.5% / 0.17% | 0.42% / 0.11% (`c50` only) | 0.01% / 0.01% (`0 >=50%-ID`) | **0.02% / 0.01% (`0 >=50%-ID`)** |
| Fold-0 Kish `N_eff` (Folds 0–4 range) | — | `467.9` (`468–3,342`) | `2,343.1` (`2,343–3,927`) | **`3,946.5` (`2,280–3,947`)** |
| `(nat_stratum, wave)` fold/10-shard balance | — | — | `aux26%` span `10.5 pp` | **`p=1.000`, span `<= 0.21 pp`** |
| Train negative stratum weights (all 18 protocols) | — | — | `20.3%–29.4%` (`±9.1 pp`) | **`25.0/25.0/25.0/25.0%` (`0.00 pp`)** |
| Stage-A / Stage-B cropping (matched-pair sync) | — | — | `38.4%` asym / `10.3%` eff rate | **`0.00%` asym / `35%` per-epoch** |
| Within-cell F0 train-vs-test 28d HGB AUC (10 cells) | `0.69–0.74` | — | — | **`0.472–0.541` (chance)** |
| 4-backbone Bonferroni MDE (`CB pAUC@2%` F0 / 5F) | `±0.0419` / `±0.0188` | `±0.0231` / `±0.0103` | `±0.0241` / `±0.0108` | **`±0.0240` / `±0.0107`** |

*\*`v4.0` used `cov_mode=2` with `--alignment-mode 2`, missing hundreds of `e<=1e-4` bidirectional homologs; `v4.1` uses `--alignment-mode 3` + `cov_mode=0` (`0.02%–0.10%` bidirectional, `1.9%–3.9%` 1-sided partial multi-domain).*

## Usage
```python
from round2.v4_split.v4_split_loader import load_v4_dataset, build_v4_split

ds = load_v4_dataset("round2/v4_split", prepare_views=False)
sp = build_v4_split(ds, test_fold=0, protocol="full", oob_shards_count=1)
# Shootout CLI:
#   python round2/train_pangram_lora_shootout.py --split-version v4 --backbone esm2_650m --fold 0
```
