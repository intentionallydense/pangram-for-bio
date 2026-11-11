#!/usr/bin/env bash
set -euo pipefail

ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${WORK_DIR:-$HOME/plm_gen/inputs_round2}"
OUT_DIR="${OUT_DIR:-$HOME/plm_gen/sequences_round2}"
PY_MAIN="${PY_MAIN:-$HOME/miniforge3/envs/gptsovits/bin/python}"
MANIFEST="$WORK_DIR/manifest.json"

echo "=== ZymCTRL ==="
"$PY_MAIN" -u "$ROUND2_DIR/gen_ar_models.py" --model zymctrl   --manifest "$MANIFEST" --out-dir "$OUT_DIR"
echo "=== ProtMamba ==="
"$PY_MAIN" -u "$ROUND2_DIR/gen_ar_models.py" --model protmamba --manifest "$MANIFEST" --out-dir "$OUT_DIR"
echo "=== RITA ==="
"$PY_MAIN" -u "$ROUND2_DIR/gen_ar_models.py" --model rita      --manifest "$MANIFEST" --out-dir "$OUT_DIR"
echo "=== ProGen2 ==="
"$PY_MAIN" -u "$ROUND2_DIR/gen_ar_models.py" --model progen2   --manifest "$MANIFEST" --out-dir "$OUT_DIR"

echo "=== Auditing Round 2 output directory ==="
"$PY_MAIN" -u "$ROUND2_DIR/audit_classifier_readiness.py" \
  --dir "$OUT_DIR" \
  --natural "$WORK_DIR/Natural_SwissProt_Disjoint.fasta" \
  --ref-sprot "$WORK_DIR/sprot_all_with_viral_ref.fasta" \
  --out "$OUT_DIR/audit_round2.txt"
