#!/usr/bin/env bash
# Wave 5 generation + MMseqs2 identity filtering driver (12 clean delta-generation cells).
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

export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave5}"
export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave5_filtered}"
export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$FILT_DIR"

NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
if [ "${NUM_GPUS:-0}" -ge 2 ]; then
  GPU_A=0
  GPU_B=1
else
  GPU_A=0
  GPU_B=0
fi

echo "=== [Wave 5] Starting 2-way parallel generation across 12 cells (GPUs=$NUM_GPUS: A=$GPU_A, B=$GPU_B) at $(date) ==="

# Stream A: PoET-2 + ProtGPT2 + RITA-XL + ZymCTRL (6 cells)
run_stream_a() {
  export CUDA_VISIBLE_DEVICES="$GPU_A"
  local pairs=(
    "w5_poet2_homolog:700"
    "w5_poet2_struct:330"
    "poet2_fulldist:425"
    "w5_pg2_fulldist:630"
    "w5_rita_xl_fulldist:225"
    "w5_zymctrl_fulldist:230"
  )
  local pair cell n
  for pair in "${pairs[@]}"; do
    cell="${pair%%:*}"
    n="${pair##*:}"
    echo "[Stream A GPU=$CUDA_VISIBLE_DEVICES] Starting $cell (N=$n) at $(date)"
    bash "$ROUND2_DIR/run_pilot.sh" "$cell" "$n"
  done
}

# Stream B: Dayhoff-3B + DPLM-2 + ProtMamba + Dayhoff-170M + ProGen3 + ProGen2-large (6 cells)
run_stream_b() {
  export CUDA_VISIBLE_DEVICES="$GPU_B"
  local pairs=(
    "w5_dayhoff_3b_homolog:700"
    "dplm2_650m_uncond_soft:430"
    "w5_protmamba_qlfix:660"
    "dayhoff_170m_fulldist:425"
    "w5_progen3_762m_fulldist:225"
    "w5_progen2_large_fulldist:225"
  )
  local pair cell n
  for pair in "${pairs[@]}"; do
    cell="${pair%%:*}"
    n="${pair##*:}"
    echo "[Stream B GPU=$CUDA_VISIBLE_DEVICES] Starting $cell (N=$n) at $(date)"
    bash "$ROUND2_DIR/run_pilot.sh" "$cell" "$n"
  done
}

run_stream_a > "$OUT_DIR/logs/_stream_a.log" 2>&1 &
PID_A=$!
run_stream_b > "$OUT_DIR/logs/_stream_b.log" 2>&1 &
PID_B=$!

wait "$PID_A"
RC_A=$?
wait "$PID_B"
RC_B=$?

echo "=== [Wave 5] All generation streams finished (rc_a=$RC_A, rc_b=$RC_B) at $(date) ==="

EXPECTED_CELLS=(
  w5_poet2_homolog
  w5_poet2_struct
  poet2_fulldist
  w5_pg2_fulldist
  w5_rita_xl_fulldist
  w5_zymctrl_fulldist
  w5_dayhoff_3b_homolog
  dplm2_650m_uncond_soft
  w5_protmamba_qlfix
  dayhoff_170m_fulldist
  w5_progen3_762m_fulldist
  w5_progen2_large_fulldist
)

missing=0
for cell in "${EXPECTED_CELLS[@]}"; do
  fasta="$OUT_DIR/$cell.fasta"
  if [ -f "$fasta" ]; then
    cnt=$(grep -c '^>' "$fasta" 2>/dev/null || echo 0)
    echo "  [OK  ] $cell.fasta ($cnt seqs)"
  else
    echo "  [MISS] $cell.fasta"
    missing=$((missing + 1))
  fi
done
ls -lh "$OUT_DIR"/*.fasta 2>/dev/null || true

NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta}"
[ -f "$NAT_REF" ] || NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
MMSEQS_BIN="${MMSEQS_BIN:-$(command -v mmseqs || echo /usr/local/bin/mmseqs)}"

if [ ! -x "$MMSEQS_BIN" ]; then
  echo "[ERROR] mmseqs binary not found at $MMSEQS_BIN; cannot run identity filtering"
  exit 1
fi

echo "=== [Wave 5 Eval 1/2] Running MMseqs2 identity_filter.py ==="
"$MAIN_PY" -u "$ROUND2_DIR/identity_filter.py" \
  --synthetic-dir "$OUT_DIR" \
  --natural-ref "$NAT_REF" \
  --mmseqs "$MMSEQS_BIN" \
  --threads 12 \
  --out "$OUT_DIR/identity_filter_report.txt" > "$OUT_DIR/_idfilter.log" 2>&1 || {
    echo "[ERROR] identity_filter.py failed; see $OUT_DIR/_idfilter.log"
    exit 1
  }

echo "=== [Wave 5 Eval 2/2] Filtering near-natural sequences (<0.90) -> $FILT_DIR ==="
"$MAIN_PY" -u "$ROUND2_DIR/filter_identity.py" \
  --syn-dir "$OUT_DIR" \
  --flagged "$OUT_DIR/identity_filter_report.txt.flagged.tsv" \
  --out-dir "$FILT_DIR" \
  --max-near-nat-id 0.90 > "$FILT_DIR/_filter_identity.log" 2>&1 || {
    echo "[ERROR] filter_identity.py failed; see $FILT_DIR/_filter_identity.log"
    exit 1
  }

if [ "$missing" -gt 0 ]; then
  echo "[WARN] $missing/12 expected FASTAs were missing; skipping _ALL_DONE marker"
  exit 1
fi

echo "=== WAVE 5 PIPELINE COMPLETE AT $(date) ==="
touch "$FILT_DIR/_ALL_DONE"
