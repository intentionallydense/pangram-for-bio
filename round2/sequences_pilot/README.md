# Round-2 generation pilot — sequences

**Generated:** 2026-11-08/09 on the NVIDIA Spark (`shan@spark-5bb2`), a shared
inference box. Pulled to tin on 2026-11-09.

**What this is:** 20 cells of the generation-pilot matrix, N=200 post-filter
sequences per cell (4,000 total). Purpose: map which generation dials and
conditioning protocols actually move the detector, so the production grid can
be pruned. Full matrix + rationale in `../pilot_plan.md`.

**How made:** `../run_pilot.sh` driving `../gen_ar_models.py`,
`../gen_diffusion_models.py`, `../gen_structure_models.py` (the `--pilot`
override layer; without `--pilot` these reproduce production exactly). Scripts
on Spark were kept byte-identical to tin (rsync + md5 verified). Each sequence
passed `common.is_valid_synthetic_seq`; structure models additionally reject
near-perfect recovery (rec >= 0.90) EXCEPT the two partial-redesign cells,
which deliberately keep high identity (ceiling 1.01).

**Headers** carry provenance per sequence, incl. `cell=<tag>`, model, protocol,
temperature/dials, and (structure models) `rec=`/`seq_recovery=`.

## Cells (tag — model — knob under test)

### Tier 1 — dials on the six models (unconditional / inverse-fold-native)
- `pg2_base`        ProtGPT2      T=1.0, top-k=950, rep_pen=1.2 (reference)
- `pg2_reppen_off`  ProtGPT2      rep_pen=1.0 (repetition penalty off)
- `pg2_fulldist`    ProtGPT2      top-k=0 (full distribution)
- `evo_base`        EvoDiff       T=1.0, random decode order
- `evo_temp08`      EvoDiff       T=0.8
- `sap_t68`         SaProt        T in {0.6,0.8}, inverse-fold native
- `mpnn_t35`        ProteinMPNN   v_48_020, T in {0.3,0.5}, bb_noise=0.0
- `mpnn_v002`       ProteinMPNN   v_48_002 (low training noise)
- `mpnn_v030`       ProteinMPNN   v_48_030 (high training noise)
- `mpnn_bbnoise`    ProteinMPNN   v_48_020, bb_noise=0.2 (inference noise)
- `if1_t68`         ESM-IF1       T in {0.6,0.8}
- `esm3_t710`       ESM-3         T in {0.7,1.0}, default steps
- `esm3_fewsteps`   ESM-3         T in {0.7,1.0}, 8 unmasking steps

### Tier 2 — conditioning protocols
- `pg2_primed`        ProtGPT2    primed/continuation, prime_frac=0.15 of a natural N-terminus
- `evo_scaffold`      EvoDiff     scaffolded, 30% positions pinned to a natural donor
- `evo_order_entropy` EvoDiff     entropy (lowest-first) decode order
- `sap_iter`          SaProt      iterative Gibbs mask-predict, 3 rounds
- `mpnn_partial`      ProteinMPNN partial redesign, 50% positions fixed to native
- `if1_partial`       ESM-IF1     partial redesign, 50% positions fixed to native
- `esm3_condtrack`    ESM-3       conditioning track: structure + derived SS8

Tier 3 (de-novo backbone / RFdiffusion) is parked — not generated.

## Notes
- EvoDiff cells and some inverse-fold cells hit transient CUDA OOM on the
  shared box (something else spiked during model load); the driver retries with
  backoff and all cells reached 200. These are environment hiccups, not bugs.
- `logs/` holds the per-cell generation logs.

## Next
- `../identity_filter.py` over this dir: confirm the high-identity cells
  (`mpnn_partial`, `if1_partial`, and to a lesser degree the primed/scaffold
  cells) land where expected in the near-copy band, and that the de-novo cells
  clear it.
- Per-cell composition / identity-to-natural / detectability deltas vs
  `pg2_base` reference.
