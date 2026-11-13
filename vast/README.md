# vast/ — rent a GPU, compute ESM2 embeddings, pull them back, destroy it

Division of labor: the rented box does **only** ESM2-650M embedding extraction
(tin has no GPU and its ESM-weights download host is blocked). Classifier fitting
runs on tin from the pulled-back `.emb_cache` (`esm2_probe.py` loads ESM2 lazily,
so cached fits need neither weights nor network).

## First job this unblocks
Fit #3, **round2 → wave3 transfer** (the cross-family detector-transfer number).
tin only has round2 `mstart` embeddings; this computes the `raw` ones on GPU,
pulls them to `sequences_round2/.emb_cache/`, and also writes
`sequences_wave3/esm2_transfer_from_round2.txt`. tin can then re-fit locally.

## How to run (spends money — needs sylvestris's go each time)
```
with-secret vastai_api_key -- bash vast/run.sh
```
That injects `VAST_API_KEY` for the whole run (one approval; the watchdog inherits
it). `run.sh` = provision → wait for ssh → push code+inputs → embed on GPU →
rsync caches+report back → destroy.

Read-only checks (safe):
```
with-secret vastai_api_key -- vastai show instances
with-secret vastai_api_key -- bash vast/teardown.sh   # idempotent, destroys only plm-round3
```

## Settings (`config.sh`)
- Cheapest card clearing `dph<=0.50`/hr, `gpu_ram>=16` (ESM2-650M is light). **Not**
  A100-specific, per sylvestris 2026-11-12. Hard price ceiling enforced twice.
- SSH/rsync pullback with `~/.ssh/id_ed25519` (per sylvestris). No tailnet.
- `VAST_DEADLINE_MIN=120` hard cap.

## Teardown guarantee
Two reliable tin-side layers, one best-effort instance-side layer, plus a manual
verify. The run is short (~30–60 min) and cheap (~$0.3/hr), so this is proportionate.
1. **Clean path (reliable):** `run.sh` has an EXIT/INT/TERM trap → `teardown.sh`
   destroys the labelled instance when the run ends for any reason short of SIGKILL.
2. **Watchdog (reliable):** an independent backgrounded process destroys at the
   deadline even if the orchestrator hangs; it inherits `VAST_API_KEY`, so no new
   prompt. Survives the orchestrator crashing.
3. **On-instance dead-man (BEST-EFFORT only):** the onstart tries `shutdown -P` at
   the deadline. Inside a container this may NOT stop vast billing — do not rely on
   it. It is a backstop, not a guarantee.
4. **Verify:** after any run I (or you) run `vastai show instances` and confirm the
   account is empty. If tin ever dies mid-run with the instance still up, the fix is
   one command: `with-secret vastai_api_key -- bash vast/teardown.sh`.

Every instance carries label `plm-round3`; `teardown.sh` keys off it and is safe
to run repeatedly, from any session or by hand, to clear orphans.

## Gotchas honored
- `vastai` exits 0 on API errors → scripts check output, never `$?` (`vastai_json`).
- `create --raw` returns `instance_api_key`; scripts extract only `new_contract`
  and never echo the raw blob.
- `vastai show user` can print key material → we use `show instances` instead.
- The loose `~/.config/vastai/vast_api_key` is gone; access is only via `with-secret`.

## OPEN QUESTIONS for sylvestris (flag before first real run)
- **Watchdog holds `VAST_API_KEY` in a backgrounded process env** for up to
  `VAST_DEADLINE_MIN`, so it can self-destroy if the orchestrator dies. That keeps
  the key in env longer than a single command. OK, or should the watchdog instead
  rely only on the on-instance poweroff (layer 3) and leave final destroy to a
  manual `teardown.sh`?
- Confirm the Docker image / `pip install fair-esm` on the instance is acceptable
  (it's the ephemeral rented box, not tin).

## Provenance
Scripts written 2026-11-12 for pangram-bio round-3. Driven by board #586/#587.
Reuses the pipeline shape of `round2/run_wave3_all.sh`.
