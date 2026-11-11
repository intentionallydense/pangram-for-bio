# Round-2 generation pilot — concrete cell matrix

**Goal.** Map which generation dials/protocols actually move the detector (composition,
identity-to-natural, detectability), so the production grid can be pruned to the axes that
matter. This is a *pilot*: small N, one probe per orthogonal dial, deliberately spanning
**protocols** (conditioning regimes), not just temperature.

**N per cell:** 200 post-filter sequences.
**Host:** `shan@spark-5bb2` (NVIDIA GB10). Scripts live at `~/plm_gen/round2/` (kept in sync
with the repo `round2/`; edit in repo, `rsync` to Spark, run there).
**Output:** `~/plm_gen/sequences_pilot/<cell>.fasta`. Every header carries `cell=<id>` plus the
cell's dial values, so detectability can later be sliced by protocol.
**Conditioning:** structure cells reuse the **same first-K templates** from
`manifest.afdb_pools[model]` across cells of a model, so a dial probe is a controlled contrast
(same backbones, one knob changed). Baselines already exist in `sequences_round2/` and are not
regenerated unless listed below.

Validity gate (`common.is_valid_synthetic_seq`) and the ≥0.90 recovery reject are unchanged from
production unless a cell says otherwise.

---

## Tier 1 — runnable by parametrizing existing code (13 cells, no new tools)

| # | cell | model (script) | env | key settings | probes |
|---|------|----------------|-----|--------------|--------|
| 1 | `pg2_base` | ProtGPT2 (ar) | gptsovits | T=1.0, top_k=950, rep=1.2 | baseline (= production) |
| 2 | `pg2_reppen_off` | ProtGPT2 (ar) | gptsovits | T=1.0, top_k=950, **rep=1.0** | repetition penalty on/off |
| 3 | `pg2_fulldist` | ProtGPT2 (ar) | gptsovits | T=1.0, **top_k=0 (full)**, rep=1.2 | nucleus/top-k vs full distribution |
| 4 | `evo_base` | EvoDiff (diff) | evodiff_env | T=1.0, order=random | baseline |
| 5 | `evo_temp08` | EvoDiff (diff) | evodiff_env | **T=0.8** (temp scaling added), order=random | temperature (newly enabled) |
| 6 | `sap_t68` | SaProt (struct) | gptsovits | **temps=0.6,0.8** | raised temp floor (near-copy escape) |
| 7 | `mpnn_t35` | ProteinMPNN (struct) | gptsovits | v_48_020, **temps=0.3,0.5**, bb_noise=0.0 | raised temp floor |
| 8 | `mpnn_v002` | ProteinMPNN (struct) | gptsovits | **v_48_002**, temps=0.3,0.5 | low-noise weight variant |
| 9 | `mpnn_v030` | ProteinMPNN (struct) | gptsovits | **v_48_030**, temps=0.3,0.5 | high-noise weight variant |
| 10 | `mpnn_bbnoise` | ProteinMPNN (struct) | gptsovits | v_48_020, temps=0.3,0.5, **bb_noise=0.2** | inference-time backbone noise |
| 11 | `if1_t68` | ESM-IF1 (struct) | evodiff_env | **temps=0.6,0.8** | raised temp floor |
| 12 | `esm3_t710` | ESM-3 (struct) | esm3_env | **temps=0.7,1.0**, steps=cosine(min(L,64)) | raised temp floor |
| 13 | `esm3_fewsteps` | ESM-3 (struct) | esm3_env | temps=0.7,1.0, **steps=8** | few-step vs iterative schedule |

Cells 7–10 share one backbone set; 8/9/10 differ from 7 by exactly one knob.

## Tier 2 — need new protocol code, tools already present (7 cells)

| # | cell | model (script) | env | protocol | notes |
|---|------|----------------|-----|----------|-------|
| 14 | `pg2_primed` | ProtGPT2 (ar) | gptsovits | primed-on-natural | seed first 15% of a length-matched natural N-terminus, continue |
| 15 | `evo_scaffold` | EvoDiff (diff) | evodiff_env | scaffolded/inpainting | fix 30% of positions to a natural seq, generate the rest |
| 16 | `evo_order_entropy`| EvoDiff (diff) | evodiff_env | decoding order | lowest-entropy-first unmasking vs random |
| 17 | `sap_iter` | SaProt (struct) | gptsovits | iterative fill | 3 rounds of mask-predict (Gibbs) vs 1-shot, temps=0.6,0.8 |
| 18 | `mpnn_partial` | ProteinMPNN (struct) | gptsovits | partial redesign | fix 50% native positions (`--fixed_positions`), redesign rest, v_48_020, temps=0.3,0.5 |
| 19 | `if1_partial` | ESM-IF1 (struct) | evodiff_env | partial redesign | condition on 50% native residues, sample the rest, temps=0.6,0.8 |
| 20 | `esm3_condtrack` | ESM-3 (struct) | esm3_env | richer conditioning | structure **+ SS8 secondary-structure track**, temps=0.7,1.0 |

## Tier 3 — PARKED (needs RFdiffusion; not in this round)

De-novo / hallucinated-backbone cells for SaProt, ProteinMPNN, ESM-IF1, ESM-3. Deferred per
decision 2026-11-08: build + run Tier 1 and Tier 2 only.

---

## Mechanics

Each cell is one invocation of the existing `gen_*` script with pilot overrides:

```
--pilot --pilot-out ~/plm_gen/sequences_pilot/<cell>.fasta --pilot-n 200 --pilot-tag <cell> [dial flags]
```

Pilot mode changes only: output path, N, header tag, and the listed dials. With no pilot flags
the scripts reproduce the exact production behavior. Driver: `round2/run_pilot.sh`
(tag → script + env + flags). Tier 2 is launched only after Tier 1 completes.

After generation: run `identity_filter.py` over the pilot dir to confirm the raised-floor cells
clear the near-copy band, and compare per-cell AA composition / length / detectability deltas.

**Provenance:** inputs = `~/plm_gen/inputs_round2/manifest.json` (+ pools, Natural_SwissProt_Disjoint.fasta).
Outputs = `~/plm_gen/sequences_pilot/*.fasta`. Seeds derive from `manifest.seeds[model]` + a
per-cell offset so cells are reproducible and mutually distinct.
