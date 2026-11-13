#!/usr/bin/env bash
# Round-2 generation pilot driver (runs on spark-5bb2).
#   ./run_pilot.sh tier1 [N]      # 13 Tier-1 cells
#   ./run_pilot.sh tier2 [N]      # 7 Tier-2 cells (run after Tier 1)
#   ./run_pilot.sh <cell> [N]     # a single named cell
# N = post-filter sequences per cell (default 200). See pilot_plan.md for the matrix.
set -uo pipefail

# The Spark is a shared inference box; reduce fragmentation OOMs and keep our footprint modest.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SEL="${1:-tier1}"
N="${2:-200}"

ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT_DIR:-$HOME/plm_gen/sequences_pilot}"
LOGS="$OUT/logs"
MANIFEST="${MANIFEST:-$HOME/plm_gen/inputs_round2/manifest.json}"
mkdir -p "$OUT" "$LOGS"

PY_GPT="${PY_GPT:-$HOME/miniforge3/envs/gptsovits/bin/python}"
PY_EVO="${PY_EVO:-$HOME/plm_gen/envs/evodiff_env/bin/python}"
PY_ESM3="${PY_ESM3:-$HOME/plm_gen/envs/esm3_env/bin/python}"

AR="$ROUND2_DIR/gen_ar_models.py"
DIFF="$ROUND2_DIR/gen_diffusion_models.py"
STRUCT="$ROUND2_DIR/gen_structure_models.py"

# tag | env | script | model | extra-flags
CELLS=(
  # ---- Tier 1 ----
  "pg2_base|$PY_GPT|$AR|protgpt2|--temp 1.0 --top-k 950 --rep-penalty 1.2|1"
  "pg2_reppen_off|$PY_GPT|$AR|protgpt2|--temp 1.0 --top-k 950 --rep-penalty 1.0|1"
  "pg2_fulldist|$PY_GPT|$AR|protgpt2|--temp 1.0 --top-k 0 --rep-penalty 1.2|1"
  "evo_base|$PY_EVO|$DIFF|evodiff|--temp 1.0 --decode-order random|1"
  "evo_temp08|$PY_EVO|$DIFF|evodiff|--temp 0.8 --decode-order random|1"
  "sap_t68|$PY_GPT|$STRUCT|saprot|--temps 0.6 0.8|1"
  "mpnn_t35|$PY_GPT|$STRUCT|mpnn|--mpnn-variant v_48_020 --mpnn-sampling-temp 0.3 0.5 --mpnn-bb-noise 0.0|1"
  "mpnn_v002|$PY_GPT|$STRUCT|mpnn|--mpnn-variant v_48_002 --mpnn-sampling-temp 0.3 0.5|1"
  "mpnn_v030|$PY_GPT|$STRUCT|mpnn|--mpnn-variant v_48_030 --mpnn-sampling-temp 0.3 0.5|1"
  "mpnn_bbnoise|$PY_GPT|$STRUCT|mpnn|--mpnn-variant v_48_020 --mpnn-sampling-temp 0.3 0.5 --mpnn-bb-noise 0.2|1"
  "if1_t68|$PY_EVO|$STRUCT|esm_if1|--temps 0.6 0.8|1"
  "esm3_t710|$PY_ESM3|$STRUCT|esm3|--temps 0.7 1.0|1"
  "esm3_fewsteps|$PY_ESM3|$STRUCT|esm3|--temps 0.7 1.0 --esm3-steps 8|1"
  # ---- Tier 2 ----
  "pg2_primed|$PY_GPT|$AR|protgpt2|--protocol primed --prime-frac 0.15 --temp 1.0|2"
  "evo_scaffold|$PY_EVO|$DIFF|evodiff|--protocol scaffold --scaffold-frac 0.3 --temp 1.0|2"
  "evo_order_entropy|$PY_EVO|$DIFF|evodiff|--decode-order entropy --temp 1.0|2"
  "sap_iter|$PY_GPT|$STRUCT|saprot|--protocol iter --saprot-iters 3 --temps 0.6 0.8|2"
  "mpnn_partial|$PY_GPT|$STRUCT|mpnn|--protocol partial --partial-frac 0.5 --mpnn-variant v_48_020 --mpnn-sampling-temp 0.3 0.5|2"
  "if1_partial|$PY_EVO|$STRUCT|esm_if1|--protocol partial --partial-frac 0.5 --temps 0.6 0.8|2"
  "esm3_condtrack|$PY_ESM3|$STRUCT|esm3|--protocol condtrack --temps 0.7 1.0|2"
  # ---- Tier 3 (Wave 3: Missing Families + Multi-Scale Extremes + Full-Dist vs Truncated) ----
  "progen2_small_base|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-small --temps 0.85 0.95 --top-p 0.95 --rep-penalty 1.15|3"
  "progen2_large_base|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temps 0.85 0.95 --top-p 0.95 --rep-penalty 1.15|3"
  "progen2_large_fulldist|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temp 1.0 --top-p 1.0 --rep-penalty 1.0|3"
  "progen2_xlarge_base|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-xlarge --temps 0.85 0.95 --top-p 0.95 --rep-penalty 1.15|3"
  "rita_m_base|$PY_GPT|$AR|rita|--rita-id lightonai/RITA_m --temps 0.9 1.0 --top-p 0.95 --rep-penalty 1.15|3"
  "rita_xl_base|$PY_GPT|$AR|rita|--rita-id lightonai/RITA_xl --temps 0.9 1.0 --top-p 0.95 --rep-penalty 1.15|3"
  "rita_xl_fulldist|$PY_GPT|$AR|rita|--rita-id lightonai/RITA_xl --temp 1.0 --top-p 1.0 --rep-penalty 1.0|3"
  "dplm_150m_base|$PY_GPT|$DIFF|dplm|--dplm-id airkingbd/dplm_150m --temp 1.0|3"
  "dplm_650m_base|$PY_GPT|$DIFF|dplm|--dplm-id airkingbd/dplm_650m --temp 1.0|3"
  "dplm_3b_base|$PY_GPT|$DIFF|dplm|--dplm-id airkingbd/dplm_3b --temp 1.0|3"
  "evo_38m_base|$PY_EVO|$DIFF|evodiff|--evodiff-size 38M --temp 1.0 --decode-order random|3"
  "evo_640m_qlfix|$PY_EVO|$DIFF|evodiff|--evodiff-size 640M --temp 1.0 --decode-order random|3"
  "zymctrl_base|$PY_GPT|$AR|zymctrl|--temp 0.95 --top-k 9 --rep-penalty 1.2|3"
  "zymctrl_fulldist|$PY_GPT|$AR|zymctrl|--temp 1.0 --top-k 0 --rep-penalty 1.0|3"
  "protmamba_base|$PY_GPT|$AR|protmamba|--temp 0.92 --top-p 0.95|3"
)

ATTEMPTS="${ATTEMPTS:-3}"      # retry a cell this many times (transient OOM on the shared box)
BACKOFF="${BACKOFF:-90}"       # seconds to wait between attempts

run_cell() {
  IFS='|' read -r tag env script model flags tier <<< "$1"
  local out="$OUT/$tag.fasta" log="$LOGS/$tag.log"
  local have=0
  [ -f "$out" ] && have=$(grep -c '^>' "$out" 2>/dev/null || echo 0)
  if [ "$have" -ge "$N" ]; then
    echo "[SKIP] $tag already has $have>=$N seqs"
    return 0
  fi
  local attempt
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "[RUN ] $tag (tier $tier, attempt $attempt/$ATTEMPTS) -> $out  (log: $log)"
    # shellcheck disable=SC2086
    "$env" -u "$script" --model "$model" --pilot --pilot-tag "$tag" \
        --pilot-out "$out" --pilot-n "$N" --manifest "$MANIFEST" $flags \
        > "$log" 2>&1
    local rc=$?
    local got=0; [ -f "$out" ] && got=$(grep -c '^>' "$out" 2>/dev/null || echo 0)
    if [ $rc -eq 0 ] && [ "$got" -ge "$N" ]; then
      echo "[DONE] $tag -> $got seqs"
      return 0
    fi
    if grep -qiE "out of memory|CUDA error" "$log"; then
      echo "[OOM ] $tag attempt $attempt (got=$got, rc=$rc); waiting ${BACKOFF}s then retrying"
    else
      echo "[FAIL] $tag attempt $attempt (got=$got, rc=$rc); see $log"
    fi
    [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$BACKOFF"
  done
  echo "[GIVEUP] $tag after $ATTEMPTS attempts; continuing to next cell"
  return 1
}

want_tier=""
case "$SEL" in
  tier1) want_tier=1 ;;
  tier2) want_tier=2 ;;
  tier3) want_tier=3 ;;
  all)   want_tier="123" ;;
esac

ran=0
for row in "${CELLS[@]}"; do
  tag="${row%%|*}"; tier="${row##*|}"
  if [ -n "$want_tier" ]; then
    [[ "$want_tier" == *"$tier"* ]] && { run_cell "$row"; ran=1; }
  elif [ "$tag" = "$SEL" ]; then
    run_cell "$row"; ran=1
  fi
done

if [ "$ran" -eq 0 ]; then
  echo "No cells matched '$SEL'. Use: tier1 | tier2 | tier3 | all | <cell-tag>"; exit 2
fi
echo "=== run_pilot.sh ($SEL, N=$N) complete ==="
