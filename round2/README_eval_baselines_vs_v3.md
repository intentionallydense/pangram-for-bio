# Apples-to-Apples v3 Baselines & Generalization Benchmark (`round2/eval_baselines_vs_v3.py`)

Lockbox-safe (strictly zero access to `round2/.natural_build/sprot_viral_holdout_ref.fasta`, `round2/sequences_pilot/`, or `>500 aa` Swiss-Prot) baseline ladder trained on the exact `v3` Waves 2–7.1 + `AuxV26` + `MF_v3_w71` (`--matched-family-bg-mode decoupled --matched-family-additive-bg`, including `colliding_syn_shas` drop and exact eval-parent/template-sibling blocking) Folds 0 & 1 splits, plus Fold-0 zero-shot generalization holdouts (`4-Arch Mini-LOAO`, `LOFO_SSM`, `LOFO_Diffusion`, `LOFO_Structure`, `LOCO_Homolog`), compared side-by-side against `v2.7`, `v3` Run 4, and latest `v3` OOF/W5.5 TSVs.

## Outputs
- `round2/eval_baselines_vs_v3_report.txt`
- `round2/eval_baselines_vs_v3_summary.json`
- `round2/baselines_v3_cache.json`

## Reproduction
```bash
# Full run (~2-4 min on CPU):
OMP_NUM_THREADS=4 /home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/eval_baselines_vs_v3.py

# Instant refresh after a new v3 training run finishes (~2s):
/home/iodide/projects/pangram-bio/.venv/bin/python -u /home/iodide/projects/pangram-bio/round2/eval_baselines_vs_v3.py --reuse-cache

# Matching GPU neural LOFO / Leave-Condition-Out holdouts in train_lora_detector_v2_7.py:
# Add `--generalization-holdouts lofo_default` (runs LOFO_SSM, LOFO_Diffusion, LOFO_Structure, LOCO_Homolog on Fold 0
# with zero-leak exclusions across Part-B, W5.5, W6, W7, W7.1 and eval-parent/sibling natural blocking).
```
