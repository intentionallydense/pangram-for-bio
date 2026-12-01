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
W5_INPUTS="${W5_INPUTS:-$ROUND2_DIR/inputs_cache/wave5}"
if [ ! -d "$W5_INPUTS" ] && [ -d "$(dirname "$MANIFEST")/wave5" ]; then
  W5_INPUTS="$(dirname "$MANIFEST")/wave5"
fi
W55_INPUTS="${W55_INPUTS:-$ROUND2_DIR/inputs_cache/wave55}"
if [ ! -d "$W55_INPUTS" ] && [ -d "$(dirname "$MANIFEST")/wave55" ]; then
  W55_INPUTS="$(dirname "$MANIFEST")/wave55"
fi
mkdir -p "$OUT" "$LOGS"

PY_GPT="${PY_GPT:-$HOME/miniforge3/envs/gptsovits/bin/python}"
PY_EVO="${PY_EVO:-$HOME/plm_gen/envs/evodiff_env/bin/python}"
PY_ESM3="${PY_ESM3:-$HOME/plm_gen/envs/esm3_env/bin/python}"
PY_DPLM2="${PY_DPLM2:-$PY_GPT}"
PY_POET2="${PY_POET2:-$HOME/plm_gen/envs/poet2_env/bin/python}"
PY_PROGEN3="${PY_PROGEN3:-$HOME/plm_gen/envs/progen3_env/bin/python}"
PY_DAYHOFF="${PY_DAYHOFF:-$HOME/plm_gen/envs/dayhoff_env/bin/python}"
PY_LCPLM="${PY_LCPLM:-$HOME/plm_gen/envs/lcplm_env/bin/python}"

AR="$ROUND2_DIR/gen_ar_models.py"
DIFF="$ROUND2_DIR/gen_diffusion_models.py"
STRUCT="$ROUND2_DIR/gen_structure_models.py"
WAVE4="$ROUND2_DIR/gen_wave4_models.py"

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
  # ---- Tier 4 (Wave 4: ProtMamba length-fix + DPLM-2 + PoET-2 + ProGen3-762M + Dayhoff + LC-PLM) ----
  "protmamba_qlfix|$PY_GPT|$AR|protmamba|--temp 0.92 --top-p 0.95|4"
  "dplm2_650m_uncond|$PY_DPLM2|$DIFF|dplm2|--dplm2-id airkingbd/dplm2_650m --protocol base --dplm2-steps 300 --dplm2-sampling-strategy annealing@2.0:0.1|4"
  "dplm2_650m_invfold|$PY_DPLM2|$DIFF|dplm2|--dplm2-id airkingbd/dplm2_650m --protocol invfold --dplm2-steps 300 --dplm2-sampling-strategy annealing@2.0:0.1|4"
  "poet2_uncond|$PY_POET2|$WAVE4|poet2|--protocol base --temp 1.0 --top-p 0.95|4"
  "poet2_homolog|$PY_POET2|$WAVE4|poet2|--protocol homolog --temp 1.0 --top-p 0.95|4"
  "poet2_struct|$PY_POET2|$WAVE4|poet2|--protocol struct --temp 1.0 --top-p 0.95|4"
  "progen3_762m_uncond|$PY_PROGEN3|$WAVE4|progen3|--progen3-id Profluent-Bio/progen3-762m --protocol base --temps 0.85 0.95 --top-p 0.95|4"
  "progen3_762m_fulldist|$PY_PROGEN3|$WAVE4|progen3|--progen3-id Profluent-Bio/progen3-762m --protocol base --temp 1.0 --top-p 1.0|4"
  "dayhoff_170m_uncond|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-170m-UR90 --protocol base --temp 1.0 --top-p 0.95|4"
  "dayhoff_3b_homolog|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-3b-GR-HM-c --protocol homolog --temp 1.0 --top-p 0.95|4"
  # ---- Tier 5 (Wave 5: Clean Delta-Generation Cells) ----
  "w5_poet2_homolog|$PY_POET2|$WAVE4|poet2|--protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W5_INPUTS/clusters_poet2_w5.json --fresh-lengths|5"
  "w5_dayhoff_3b_homolog|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-3b-GR-HM-c --protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W5_INPUTS/clusters_dayhoff_w5.json --fresh-lengths|5"
  "w5_protmamba_qlfix|$PY_GPT|$AR|protmamba|--temp 0.92 --top-p 0.95 --clusters-json $W5_INPUTS/clusters_protmamba_w5.json --fresh-lengths|5"
  "dplm2_650m_uncond_soft|$PY_DPLM2|$DIFF|dplm2|--dplm2-id airkingbd/dplm2_650m --protocol base --dplm2-steps 300 --dplm2-sampling-strategy annealing@2.0:1.0|5"
  "w5_pg2_fulldist|$PY_GPT|$AR|protgpt2|--temp 1.0 --top-k 0 --rep-penalty 1.2 --fresh-lengths|5"
  "w5_progen2_large_fulldist|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|5"
  "w5_rita_xl_fulldist|$PY_GPT|$AR|rita|--rita-id lightonai/RITA_xl --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|5"
  "w5_progen3_762m_fulldist|$PY_PROGEN3|$WAVE4|progen3|--progen3-id Profluent-Bio/progen3-762m --protocol base --temp 1.0 --top-p 1.0 --fresh-lengths|5"
  "w5_zymctrl_fulldist|$PY_GPT|$AR|zymctrl|--temp 1.0 --top-k 0 --rep-penalty 1.0 --exclude-ecs $W5_INPUTS/exclude_zymctrl_ecs.txt --fresh-lengths|5"
  "poet2_fulldist|$PY_POET2|$WAVE4|poet2|--protocol base --temp 1.0 --top-p 1.0 --top-k 0 --fresh-lengths|5"
  "dayhoff_170m_fulldist|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-170m-UR90 --protocol base --temp 1.0 --top-p 1.0 --fresh-lengths|5"
  "w5_poet2_struct|$PY_POET2|$WAVE4|poet2|--protocol struct --temp 1.0 --top-p 0.95 --exclude-accs $W5_INPUTS/exclude_poet2_struct_accs.txt --fresh-lengths|5"
  # ---- Tier 5.5 (Wave 5.5: Big Hard-Generator Oversampling Pool on Disjoint <25%-ID Inputs) ----
  "w55_poet2_fulldist|$PY_POET2|$WAVE4|poet2|--protocol base --temp 1.0 --top-p 1.0 --top-k 0 --fresh-lengths|55"
  "w55_poet2_fulldist_a|$PY_POET2|$WAVE4|poet2|--protocol base --temp 1.0 --top-p 1.0 --top-k 0 --fresh-lengths|55"
  "w55_poet2_fulldist_b|$PY_POET2|$WAVE4|poet2|--protocol base --temp 1.0 --top-p 1.0 --top-k 0 --fresh-lengths|55"
  "w55_evodiff_640m|$PY_EVO|$DIFF|evodiff|--evodiff-size 640M --temp 1.0 --decode-order random --fresh-lengths|55"
  "w55_evodiff_640m_a|$PY_EVO|$DIFF|evodiff|--evodiff-size 640M --temp 1.0 --decode-order random --fresh-lengths|55"
  "w55_evodiff_640m_b|$PY_EVO|$DIFF|evodiff|--evodiff-size 640M --temp 1.0 --decode-order random --fresh-lengths|55"
  "w55_poet2_homolog_a|$PY_POET2|$WAVE4|poet2|--protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W55_INPUTS/clusters_poet2_w55_a.json --fresh-lengths|55"
  "w55_poet2_homolog_b|$PY_POET2|$WAVE4|poet2|--protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W55_INPUTS/clusters_poet2_w55_b.json --fresh-lengths|55"
  "w55_poet2_homolog_c|$PY_POET2|$WAVE4|poet2|--protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W55_INPUTS/clusters_poet2_w55_c.json --fresh-lengths|55"
  "w55_dayhoff_170m_fulldist|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-170m-UR90 --protocol base --temp 1.0 --top-p 1.0 --fresh-lengths|55"
  "w55_dayhoff_3b_homolog|$PY_DAYHOFF|$WAVE4|dayhoff|--dayhoff-id microsoft/Dayhoff-3b-GR-HM-c --protocol homolog --temp 1.0 --top-p 0.95 --clusters-json $W55_INPUTS/clusters_dayhoff_w55.json --fresh-lengths|55"
  "w55_pg2_fulldist|$PY_GPT|$AR|protgpt2|--temp 1.0 --top-k 0 --rep-penalty 1.2 --fresh-lengths|55"
  "w55_zymctrl_fulldist|$PY_GPT|$AR|zymctrl|--temp 1.0 --top-k 0 --rep-penalty 1.0 --exclude-ecs $W55_INPUTS/exclude_zymctrl_ecs_w55.txt --fresh-lengths|55"
  "w55_rita_xl_fulldist|$PY_GPT|$AR|rita|--rita-id lightonai/RITA_xl --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|55"
  "w55_progen3_762m_fulldist|$PY_PROGEN3|$WAVE4|progen3|--progen3-id Profluent-Bio/progen3-762m --protocol base --temp 1.0 --top-p 1.0 --fresh-lengths|55"
  "w55_progen2_large_fulldist|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|55"
  "w55_progen2_large_fulldist_a|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|55"
  "w55_progen2_large_fulldist_b|$PY_GPT|$AR|progen2|--progen2-id hugohrban/progen2-large --temp 1.0 --top-p 1.0 --rep-penalty 1.0 --fresh-lengths|55"
  "w55_protmamba_qlfix|$PY_GPT|$AR|protmamba|--temp 0.92 --top-p 0.95 --clusters-json $W55_INPUTS/clusters_protmamba_w55.json --fresh-lengths|55"
  "w55_poet2_struct_a|$PY_POET2|$WAVE4|poet2|--protocol struct --temp 1.0 --top-p 0.95 --afdb-json $W55_INPUTS/afdb_poet2_struct_w55_a.json --fresh-lengths|55"
  "w55_poet2_struct_b|$PY_POET2|$WAVE4|poet2|--protocol struct --temp 1.0 --top-p 0.95 --afdb-json $W55_INPUTS/afdb_poet2_struct_w55_b.json --fresh-lengths|55"
  "w55_esm_if1|$PY_EVO|$STRUCT|esm_if1|--afdb-json $W55_INPUTS/afdb_esm_if1_w55.json --fresh-lengths|55"
  # ---- Deferred Infill (50% natural / 50% synthetic) ----
  "progen3_762m_infill|$PY_PROGEN3|$WAVE4|progen3|--progen3-id Profluent-Bio/progen3-762m --protocol infill --temps 0.85 0.95 --top-p 0.95|infill"
  "lcplm_infill|$PY_LCPLM|$WAVE4|lcplm|--protocol infill --mask-mode span --infill-frac 0.5 --lcplm-steps 16 --temp 1.0 --top-p 0.95|infill"
)

ATTEMPTS="${ATTEMPTS:-3}"      # retry a cell this many times (transient OOM on the shared box)
BACKOFF="${BACKOFF:-90}"       # seconds to wait between attempts

run_cell() {
  IFS='|' read -r tag env script model flags tier <<< "$1"
  local out="$OUT/$tag.fasta" log="$LOGS/$tag.log"
  local have=0
  if [ -f "$out" ]; then
    have=$(grep -c '^>' "$out" 2>/dev/null || true)
    have="${have:-0}"
  fi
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
    local got=0
    if [ -f "$out" ]; then
      got=$(grep -c '^>' "$out" 2>/dev/null || true)
      got="${got:-0}"
    fi
    if [ $rc -eq 0 ] && [ "$got" -ge "$N" ]; then
      echo "[DONE] $tag -> $got seqs"
      return 0
    fi
    if [ $rc -eq 0 ] && [ "$got" -gt 0 ] && ! grep -qiE "out of memory|CUDA error|URLError|HTTPError|Timeout" "$log"; then
      echo "[FAIL] $tag deterministic input pool exhausted ($got/$N seqs, rc=0); aborting without redundant retry"
      return 1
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
  tier1)  want_tier=1 ;;
  tier2)  want_tier=2 ;;
  tier3)  want_tier=3 ;;
  tier4)  want_tier=4 ;;
  tier5)  want_tier=5 ;;
  tier55) want_tier=55 ;;
  infill) want_tier=infill ;;
  all)    want_tier="1234" ;;
esac

ran=0
for row in "${CELLS[@]}"; do
  tag="${row%%|*}"; tier="${row##*|}"
  if [ -n "$want_tier" ]; then
    if [ "$want_tier" = "1234" ]; then
      [[ "$tier" == "1" || "$tier" == "2" || "$tier" == "3" || "$tier" == "4" ]] && { run_cell "$row"; ran=1; }
    else
      [ "$tier" = "$want_tier" ] && { run_cell "$row"; ran=1; }
    fi
  elif [ "$tag" = "$SEL" ]; then
    run_cell "$row"; ran=1
  fi
done

if [ "$ran" -eq 0 ]; then
  echo "No cells matched '$SEL'. Use: tier1 | tier2 | tier3 | tier4 | tier5 | infill | all | <cell-tag>"; exit 2
fi
echo "=== run_pilot.sh ($SEL, N=$N) complete ==="
