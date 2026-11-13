#!/usr/bin/env bash
set -uo pipefail

export PY_GPT=/venv/main/bin/python
export PY_EVO=/venv/main/bin/python
export PY_ESM3=/venv/main/bin/python
export OUT_DIR=/root/plm_gen/sequences_wave3
export MANIFEST=/root/plm_gen/inputs_round2/manifest.json
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs"

echo "=== [Wave 3] Starting 2-way parallel generation on A100-40GB ($(date)) ==="

# Stream A: Diffusion + EvoDiff + ZymCTRL
run_stream_a() {
  for cell in evo_38m_base evo_640m_qlfix dplm_150m_base dplm_650m_base zymctrl_base zymctrl_fulldist dplm_3b_base; do
    echo "[Stream A] Starting $cell at $(date)"
    bash /root/plm_gen/round2/run_pilot.sh "$cell" 200
  done
}

# Stream B: Autoregressive (RITA + ProGen2 scales & protocols)
run_stream_b() {
  for cell in rita_m_base rita_xl_base rita_xl_fulldist progen2_small_base progen2_large_base progen2_large_fulldist progen2_xlarge_base; do
    echo "[Stream B] Starting $cell at $(date)"
    bash /root/plm_gen/round2/run_pilot.sh "$cell" 200
  done
}

run_stream_a > "$OUT_DIR/logs/_stream_a.log" 2>&1 &
PID_A=$!
run_stream_b > "$OUT_DIR/logs/_stream_b.log" 2>&1 &
PID_B=$!

wait $PID_A
wait $PID_B

# Ensure evo_38m_base is generated before running evaluation
bash /root/plm_gen/round2/run_pilot.sh evo_38m_base 200 >> "$OUT_DIR/logs/_stream_a.log" 2>&1

echo "=== [Wave 3] All generation streams finished at $(date) ==="
ls -lh "$OUT_DIR"/*.fasta

echo "=== [Eval 1/4] Running MMseqs2 identity_filter.py on Wave 3 ==="
/venv/main/bin/python -u /root/plm_gen/round2/identity_filter.py \
  --synthetic-dir "$OUT_DIR" \
  --natural-ref /root/plm_gen/inputs_round2/sprot_nonviral_50_500.fasta \
  --mmseqs /usr/local/bin/mmseqs \
  --threads 12 \
  --out "$OUT_DIR/identity_filter_report.txt" > "$OUT_DIR/_idfilter.log" 2>&1

echo "=== [Eval 2/4] Running natural_vs_synthetic.py on Wave 3 ==="
/venv/main/bin/python -u /root/plm_gen/round2/natural_vs_synthetic.py \
  --synthetic-dir "$OUT_DIR" \
  --natural /root/plm_gen/round2/natural_strata_combined.fasta \
  --out "$OUT_DIR/composition_detectability_report.txt" > "$OUT_DIR/_natvsyn.log" 2>&1

echo "=== [Eval 3/4] Running esm2_probe.py (Within-Wave3 CV + Train on Round2 -> Test on Wave3) ==="
/venv/main/bin/python -u /root/plm_gen/round2/esm2_probe.py \
  --synthetic-dir "$OUT_DIR" \
  --natural /root/plm_gen/round2/natural_strata_combined.fasta \
  --batch-size 32 \
  --out "$OUT_DIR/esm2_probe_wave3_internal.txt" > "$OUT_DIR/_esm2_internal.log" 2>&1

echo "=== [Eval 4a/4] Cross-Wave Transfer: Train on Round 2 Baselines (6 models x 1000) -> Test on Wave 3 ==="
/venv/main/bin/python -u /root/plm_gen/round2/esm2_probe.py \
  --synthetic-dir /root/plm_gen/sequences_round2 \
  --eval-dir "$OUT_DIR" \
  --natural /root/plm_gen/round2/natural_strata_combined.fasta \
  --batch-size 32 \
  --out "$OUT_DIR/esm2_transfer_from_round2.txt" > "$OUT_DIR/_esm2_transfer_r2.log" 2>&1

echo "=== [Eval 4b/4] Cross-Wave Transfer: Train on Wave 1+2 Pilot (20 cells x 200) -> Test on Wave 3 ==="
/venv/main/bin/python -u /root/plm_gen/round2/esm2_probe.py \
  --synthetic-dir /root/plm_gen/sequences_pilot \
  --eval-dir "$OUT_DIR" \
  --natural /root/plm_gen/round2/natural_strata_combined.fasta \
  --batch-size 32 \
  --out "$OUT_DIR/esm2_transfer_from_wave12.txt" > "$OUT_DIR/_esm2_transfer_w12.log" 2>&1

echo "=== WAVE 3 PIPELINE COMPLETE AT $(date) ==="
touch "$OUT_DIR/_ALL_DONE"
