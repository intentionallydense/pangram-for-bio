#!/usr/bin/env bash
set -euo pipefail

# End-to-end Round 2 synthetic protein sequence generation pipeline on spark-5bb2.
# Produces 1,000 classifier-clean sequences x 11 models + 2,000 disjoint natural Swiss-Prot negatives.

ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$HOME/plm_gen/inputs_round2}"
OUT_DIR="${OUT_DIR:-$HOME/plm_gen/sequences_round2}"

PY_MAIN="${PY_MAIN:-$HOME/miniforge3/envs/gptsovits/bin/python}"
PY_EVODIFF="${PY_EVODIFF:-$HOME/plm_gen/envs/evodiff_env/bin/python}"
PY_ESM3="${PY_ESM3:-$HOME/plm_gen/envs/esm3_env/bin/python}"

mkdir -p "$WORK_DIR" "$OUT_DIR"

echo "=== [1/4] Building disjoint conditioning manifest & Swiss-Prot/AFDB pools ==="
"$PY_MAIN" -u "$ROUND2_DIR/build_manifest.py" \
  --work-dir "$WORK_DIR" \
  --target-count 1000

MANIFEST="$WORK_DIR/manifest.json"

echo "=== [2/4] Running structure-conditioned models on disjoint AFDB monomers ==="
"$PY_MAIN"    -u "$ROUND2_DIR/gen_structure_models.py" --model saprot  --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_MAIN"    -u "$ROUND2_DIR/gen_structure_models.py" --model mpnn    --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_EVODIFF" -u "$ROUND2_DIR/gen_structure_models.py" --model esm_if1 --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_ESM3"    -u "$ROUND2_DIR/gen_structure_models.py" --model esm3    --manifest "$MANIFEST" --out-dir "$OUT_DIR"

echo "=== [3/4] Running upgraded discrete diffusion models on independent Q(L) draws ==="
"$PY_MAIN"    -u "$ROUND2_DIR/gen_diffusion_models.py" --model dplm    --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_EVODIFF" -u "$ROUND2_DIR/gen_diffusion_models.py" --model evodiff --manifest "$MANIFEST" --out-dir "$OUT_DIR"

echo "=== [4/4] Running strict-EOS on-policy autoregressive models ==="
"$PY_MAIN"    -u "$ROUND2_DIR/gen_ar_models.py" --model protgpt2  --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_MAIN"    -u "$ROUND2_DIR/gen_ar_models.py" --model zymctrl   --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_MAIN"    -u "$ROUND2_DIR/gen_ar_models.py" --model protmamba --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_MAIN"    -u "$ROUND2_DIR/gen_ar_models.py" --model rita      --manifest "$MANIFEST" --out-dir "$OUT_DIR"
"$PY_MAIN"    -u "$ROUND2_DIR/gen_ar_models.py" --model progen2   --manifest "$MANIFEST" --out-dir "$OUT_DIR"

echo "=== Auditing Round 2 output directory ==="
"$PY_MAIN" -u "$ROUND2_DIR/audit_classifier_readiness.py" \
  --dir "$OUT_DIR" \
  --natural "$WORK_DIR/Natural_SwissProt_Disjoint.fasta" \
  --ref-sprot "$WORK_DIR/sprot_all_with_viral_ref.fasta" \
  --out "$OUT_DIR/audit_round2.txt"
