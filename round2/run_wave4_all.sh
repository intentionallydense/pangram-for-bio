#!/usr/bin/env bash
# Wave 4 generation + evaluation driver (10 clean non-infill cells: ProtMamba length-fix + DPLM-2 + PoET-2 + ProGen3-762M + Dayhoff).
# Infill cells (progen3_762m_infill, lcplm_infill) are deferred to keep Wave 4 100% synthetic/target-generated.
set -uo pipefail

ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$HOME/plm_gen}"
ENV_ROOT="${ENV_ROOT:-$BASE_DIR/envs}"
MAIN_PY="${MAIN_PY:-/venv/main/bin/python}"
[ -x "$MAIN_PY" ] || MAIN_PY="${PY_GPT:-python3}"

export PY_GPT="${PY_GPT:-$MAIN_PY}"
export PY_DPLM2="${PY_DPLM2:-$ENV_ROOT/dplm2_env/bin/python}"
export PY_POET2="${PY_POET2:-$ENV_ROOT/poet2_env/bin/python}"
export PY_PROGEN3="${PY_PROGEN3:-$ENV_ROOT/progen3_env/bin/python}"
export PY_DAYHOFF="${PY_DAYHOFF:-$ENV_ROOT/dayhoff_env/bin/python}"

export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave4}"
export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

N="${1:-200}"
mkdir -p "$OUT_DIR" "$OUT_DIR/logs"

echo "=== [Wave 4] Starting 2-way parallel generation across 10 clean cells (N=$N) at $(date) ==="

# Stream A: ProtMamba fix + DPLM-2 + PoET-2 (6 cells)
run_stream_a() {
  for cell in protmamba_qlfix dplm2_650m_uncond dplm2_650m_invfold poet2_uncond poet2_homolog poet2_struct; do
    echo "[Stream A] Starting $cell at $(date)"
    bash "$ROUND2_DIR/run_pilot.sh" "$cell" "$N"
  done
}

# Stream B: ProGen3-762M + Dayhoff (4 cells, includes 3B Dayhoff)
run_stream_b() {
  for cell in progen3_762m_uncond progen3_762m_fulldist dayhoff_170m_uncond dayhoff_3b_homolog; do
    echo "[Stream B] Starting $cell at $(date)"
    bash "$ROUND2_DIR/run_pilot.sh" "$cell" "$N"
  done
}

run_stream_a > "$OUT_DIR/logs/_stream_a.log" 2>&1 &
PID_A=$!
run_stream_b > "$OUT_DIR/logs/_stream_b.log" 2>&1 &
PID_B=$!

wait $PID_A
wait $PID_B

echo "=== [Wave 4] All generation streams finished at $(date) ==="
ls -lh "$OUT_DIR"/*.fasta || true

NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta}"
[ -f "$NAT_REF" ] || NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
NAT_COMBINED="${NAT_COMBINED:-$ROUND2_DIR/natural_strata_combined.fasta}"
MMSEQS_BIN="${MMSEQS_BIN:-$(command -v mmseqs || echo /usr/local/bin/mmseqs)}"

if [ -x "$MMSEQS_BIN" ]; then
  echo "=== [Eval 1/4] Running MMseqs2 identity_filter.py on Wave 4 ==="
  "$MAIN_PY" -u "$ROUND2_DIR/identity_filter.py" \
    --synthetic-dir "$OUT_DIR" \
    --natural-ref "$NAT_REF" \
    --mmseqs "$MMSEQS_BIN" \
    --threads 12 \
    --out "$OUT_DIR/identity_filter_report.txt" > "$OUT_DIR/_idfilter.log" 2>&1
else
  echo "[WARN] mmseqs binary not found at $MMSEQS_BIN; skipping Eval 1/4"
fi

echo "=== [Eval 2/4] Running natural_vs_synthetic.py on Wave 4 ==="
"$MAIN_PY" -u "$ROUND2_DIR/natural_vs_synthetic.py" \
  --synthetic-dir "$OUT_DIR" \
  --natural "$NAT_COMBINED" \
  --out "$OUT_DIR/composition_detectability_report.txt" > "$OUT_DIR/_natvsyn.log" 2>&1

echo "=== [Eval 3/4] Running esm2_probe.py (Within-Wave4 CV) ==="
"$MAIN_PY" -u "$ROUND2_DIR/esm2_probe.py" \
  --synthetic-dir "$OUT_DIR" \
  --natural "$NAT_COMBINED" \
  --batch-size 32 \
  --out "$OUT_DIR/esm2_probe_wave4_internal.txt" > "$OUT_DIR/_esm2_internal.log" 2>&1

if [ -d "$BASE_DIR/sequences_round2" ]; then
  echo "=== [Eval 4a/4] Cross-Wave Transfer: Round 2 Baselines -> Wave 4 ==="
  "$MAIN_PY" -u "$ROUND2_DIR/esm2_probe.py" \
    --synthetic-dir "$BASE_DIR/sequences_round2" \
    --eval-dir "$OUT_DIR" \
    --natural "$NAT_COMBINED" \
    --batch-size 32 \
    --out "$OUT_DIR/esm2_transfer_from_round2.txt" > "$OUT_DIR/_esm2_transfer_r2.log" 2>&1
fi

if [ -d "$BASE_DIR/sequences_pilot" ]; then
  echo "=== [Eval 4b/4] Cross-Wave Transfer: Wave 1+2 Pilot -> Wave 4 ==="
  "$MAIN_PY" -u "$ROUND2_DIR/esm2_probe.py" \
    --synthetic-dir "$BASE_DIR/sequences_pilot" \
    --eval-dir "$OUT_DIR" \
    --natural "$NAT_COMBINED" \
    --batch-size 32 \
    --out "$OUT_DIR/esm2_transfer_from_wave12.txt" > "$OUT_DIR/_esm2_transfer_w12.log" 2>&1
fi

echo "=== WAVE 4 PIPELINE COMPLETE AT $(date) ==="
touch "$OUT_DIR/_ALL_DONE"
