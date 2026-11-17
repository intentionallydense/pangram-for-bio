# Quarantine: ProtMamba Q(L) length-skew bug

**Created:** 2026-11-17
**Reason:** These artifacts were produced by (or computed from) a generation bug
that skewed ProtMamba's output length distribution. They are kept here for
provenance but **must not be read as valid results.**

## The bug

`round2/gen_ar_models.py::run_protmamba` sorted *all* homolog clusters globally
by context-token length to minimize batch left-padding:

```python
encoded_prompts.sort(key=lambda x: len(x[1]))   # buggy
```

It then filled its sequence quota (`cluster_goal`) by walking batches in order
and stopping once it had enough. Because ProtMamba's generated length tracks its
context length, early stopping meant it only ever sampled **short-context
clusters**, so the output length distribution was skewed short and never matched
the target Q(L).

**Fix:** replace the global sort with `common.window_sort` (shuffle globally,
sort only within local padding windows) + raise `cluster_goal`. Committed
alongside this quarantine; the fixed cell is `protmamba_qlfix`.

## Evidence (median sequence length)

| set                                   |   n  | median | mean | p90 |
|---------------------------------------|------|--------|------|-----|
| natural target Q(L)                   | 3000 |  241   | 251  | 432 |
| `protmamba_base` (BUGGED)             |  200 |  130   | 136  | 176 |
| `sequences/ProtMamba.fasta` (round-1) | 1000 |   88   | 119  | 180 |
| `protmamba_qlfix` (FIXED)             |  200 |  259   | 260  | 437 |

A sweep of every wave3/wave4 cell found `protmamba_base` to be the **only**
length-skew suspect in the grid. `_fulldist` variants are a deliberate decoding
choice (top-k=0), not a bug; `evo_640m_qlfix` matches Q(L) and has no bugged
counterpart.

## What is quarantined here

- `sequences_wave3/protmamba_base.fasta`                    (bugged data)
- `sequences_wave3/.emb_cache/protmamba_base_*_raw.npz`     (embeddings of bugged data)
- `round1_sequences/ProtMamba.fasta`                         (round-1, same pre-fix path, median 88)

## What is NOT quarantined (clean / already excluded)

- The 27-cell pool, 47-cell grid, and all pooled/LOCO/LOAO averages use
  `protmamba_qlfix` and explicitly exclude `W3_superseded`
  (`grand_pooled_benchmark.py`), so the headline numbers never included the bug.
- `ablate_identity_thresholds.py` already excludes `protmamba_base`.

## Downstream text that still reflects the bug (verify before citing)

- `arch_coverage_SOTA_2026-11.md` — "detectors generalize except protmamba_base,
  which collapses to chance." That collapse is a length-distribution-shift
  artifact; the fixed `protmamba_qlfix` transfers normally (held-out resid
  ~0.77–0.78, mid-pack). The "ProtMamba is a zero-day evader" claim does not
  survive the fix.
- The five `sequences_wave3/*.txt` result reports contain a `protmamba_base`
  row; each now carries a banner pointing here.
