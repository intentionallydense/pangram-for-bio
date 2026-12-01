#!/usr/bin/env bash
# Wave 6 Starved-Cell & Stubborn-Evader Oversampling + Strict <0.90 Near-Natural & Holdout Filtering Driver.
#
# Self-contained (does NOT modify run_pilot.sh or any Wave 1-5.5 script):
#   1. Prepares per-shard Q(L)-sampled manifests for DPLM jobs (bypassing manifest['target_lengths']['DPLM'][:1000] cap).
#   2. Runs a dynamic multi-GPU work queue ordered longest-first across 24 jobs (13 canonical cells, 17,480 raw seqs).
#   3. Merges sharded FASTAs into 13 canonical `w6_<cell>.fasta` files with `is_valid_synthetic_seq` enforcement.
#   4. Runs `identity_filter.py` + `filter_identity.py` (`near_nat_id < 0.90` vs full Swiss-Prot + 12k + AuxV26 +
#      viral holdout + 100% of Wave-6 conditioning prompts in `$W6_INPUTS/*.json`, matching Waves 1-5.5 parity!).
#   5. Runs exact-sequence dedup against all Waves 1-5.5 / naturals / virals / prompts + MMseqs2 `<0.90` dedup
#      against locked Part-B + Wave-5.5 15% stress holdout + MMseqs2 `<0.90` (`-c 0.80`) internal dedup
#      into `sequences_wave6_filtered/w6_<cell>.fasta` + `_ALL_DONE`.
#      (Conditioning input templates in `inputs_cache/wave6/` are already <25%-ID disjoint from all holdouts.)
#
# Modes:
#   bash round2/run_wave6_all.sh                         # full multi-GPU generation + post-gen <0.90 filtering
#   bash round2/run_wave6_all.sh --filter-only           # post-gen merge + <0.90 near-natural/holdout/internal filtering only
#   bash round2/run_wave6_all.sh --prepare-manifests-only # build & verify per-shard DPLM Q(L) manifests only
set -uo pipefail

MODE="${1:-full}"
ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_REPO_ROOT="$(cd "$ROUND2_DIR/.." && pwd)"
BASE_DIR="${BASE_DIR:-$HOME/plm_gen}"
[ -d "$BASE_DIR" ] || BASE_DIR="$LOCAL_REPO_ROOT"
ENV_ROOT="${ENV_ROOT:-$BASE_DIR/envs}"
REPO_ROOT="${REPO_ROOT:-$BASE_DIR/repos}"
INPUT_ROOT="${INPUT_ROOT:-$BASE_DIR/inputs}"

MAIN_PY="${MAIN_PY:-$ENV_ROOT/dplm2_env/bin/python}"
[ -x "$MAIN_PY" ] || MAIN_PY="$LOCAL_REPO_ROOT/.venv/bin/python"
[ -x "$MAIN_PY" ] || MAIN_PY="${PY_GPT:-python3}"

export PY_GPT="${PY_GPT:-$MAIN_PY}"
export PY_EVO="${PY_EVO:-$MAIN_PY}"
export PY_DPLM="${PY_DPLM:-$MAIN_PY}"
export PY_POET2="${PY_POET2:-$ENV_ROOT/poet2_env/bin/python}"
export PY_DAYHOFF="${PY_DAYHOFF:-$ENV_ROOT/dayhoff_env/bin/python}"

export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave6}"
export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave6_filtered}"
export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
[ -f "$MANIFEST" ] || MANIFEST="$ROUND2_DIR/inputs_cache/manifest.json"
export W6_INPUTS="${W6_INPUTS:-$BASE_DIR/inputs_round2/wave6}"
[ -d "$W6_INPUTS" ] || W6_INPUTS="$ROUND2_DIR/inputs_cache/wave6"

DPLM_SRC="${DPLM_SRC:-$REPO_ROOT/dplm/src}"
[ -d "$DPLM_SRC" ] || DPLM_SRC="$ROUND2_DIR/repos_cache/dplm/src"
EVODIFF_REPO="${EVODIFF_REPO:-$REPO_ROOT/evodiff}"
[ -d "$EVODIFF_REPO" ] || EVODIFF_REPO="$ROUND2_DIR/repos_cache/evodiff"
POET2_REPO="${POET2_REPO:-$REPO_ROOT/PoET-2}"
POET2_CKPT="${POET2_CKPT:-$INPUT_ROOT/poet2/poet-2.ckpt}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

AR_SCRIPT="$ROUND2_DIR/gen_ar_models.py"
DIFF_SCRIPT="$ROUND2_DIR/gen_diffusion_models.py"
WAVE4_SCRIPT="$ROUND2_DIR/gen_wave4_models.py"

EXPECTED_CELLS=(
  w6_dplm_650m_base
  w6_evo_640m_qlfix
  w6_evo_38m_base
  w6_progen2_xlarge_base
  w6_dplm_150m_base
  w6_poet2_homolog
  w6_dayhoff_3b_homolog
  w6_protmamba_qlfix
  w6_poet2_struct
  w6_poet2_fulldist
  w6_EvoDiff
  w6_pg2_fulldist_clean
  w6_dayhoff_170m_fulldist
)

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$OUT_DIR/.manifests" "$FILT_DIR"

# Build per-shard Q(L)-sampled manifest files for DPLM jobs so `run_dplm` draws fresh i.i.d. Q(L)
# lengths for any N without truncating at `len(manifest['target_lengths']['DPLM']) == 1000`.
prepare_dplm_manifests() {
  "$MAIN_PY" - "$MANIFEST" "$OUT_DIR/.manifests" "$ROUND2_DIR" <<'PY'
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
round2_dir = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(round2_dir))
from common import pilot_seed_offset, resolve_input_path, sample_target_lengths

base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
pmf = {int(k): float(v) for k, v in base_manifest["q_length_pmf"].items()}
dplm_seed_base = int(base_manifest["seeds"]["DPLM"])
ref_fa = resolve_input_path(
    base_manifest.get("ref_memorization_fasta"),
    str(manifest_path),
    ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
)
out_dir.mkdir(parents=True, exist_ok=True)

dplm_jobs = [
    ("w6_dplm_650m_base_a", 800),
    ("w6_dplm_650m_base_b", 800),
    ("w6_dplm_150m_base_a", 600),
    ("w6_dplm_150m_base_b", 600),
]
for jtag, jn in dplm_jobs:
    m_copy = dict(base_manifest)
    m_copy["target_lengths"] = dict(base_manifest["target_lengths"])
    jseed = dplm_seed_base + pilot_seed_offset(jtag)
    m_copy["target_lengths"]["DPLM"] = sample_target_lengths(pmf, jn, seed=jseed + 31)
    if ref_fa is not None and Path(ref_fa).exists():
        m_copy["ref_memorization_fasta"] = str(Path(ref_fa).resolve())
    dest = out_dir / f"{jtag}.json"
    dest.write_text(json.dumps(m_copy), encoding="utf-8")
    print(f"[Manifest] Prepared {dest.name}: N={jn} fresh Q(L) lengths (seed={jseed + 31})")
PY
}

prepare_dplm_manifests || exit 1
if [ "$MODE" = "--prepare-manifests-only" ]; then
  exit 0
fi

# Dispatch a single Wave-6 job (with OOM backoff retries matching run_pilot.sh) without modifying run_pilot.sh
ATTEMPTS="${ATTEMPTS:-3}"
BACKOFF="${BACKOFF:-90}"

run_w6_job() {
  local tag="$1"
  local n="$2"
  local out="$OUT_DIR/${tag}.fasta"
  local log="$OUT_DIR/logs/${tag}.log"
  local have=0
  if [ -f "$out" ]; then
    have=$(grep -c '^>' "$out" 2>/dev/null || true)
    have="${have:-0}"
  fi
  if [ "$have" -ge "$n" ]; then
    echo "[SKIP] $tag already has $have>=$n seqs"
    return 0
  fi

  local py_bin="" script_path="" model_arg="" job_manifest="$MANIFEST"
  local extra_args=()

  case "$tag" in
    w6_dplm_650m_base_a|w6_dplm_650m_base_b)
      py_bin="$PY_DPLM"; script_path="$DIFF_SCRIPT"; model_arg="dplm"
      job_manifest="$OUT_DIR/.manifests/${tag}.json"
      extra_args=(--dplm-src "$DPLM_SRC" --dplm-id "airkingbd/dplm_650m" --temp 1.0 --fresh-lengths)
      ;;
    w6_dplm_150m_base_a|w6_dplm_150m_base_b)
      py_bin="$PY_DPLM"; script_path="$DIFF_SCRIPT"; model_arg="dplm"
      job_manifest="$OUT_DIR/.manifests/${tag}.json"
      extra_args=(--dplm-src "$DPLM_SRC" --dplm-id "airkingbd/dplm_150m" --temp 1.0 --fresh-lengths)
      ;;
    w6_evo_640m_qlfix_a|w6_evo_640m_qlfix_b|w6_EvoDiff_a|w6_EvoDiff_b)
      py_bin="$PY_EVO"; script_path="$DIFF_SCRIPT"; model_arg="evodiff"
      extra_args=(--evodiff-repo "$EVODIFF_REPO" --evodiff-size "640M" --temp 1.0 --decode-order "random" --fresh-lengths)
      ;;
    w6_evo_38m_base)
      py_bin="$PY_EVO"; script_path="$DIFF_SCRIPT"; model_arg="evodiff"
      extra_args=(--evodiff-repo "$EVODIFF_REPO" --evodiff-size "38M" --temp 1.0 --decode-order "random" --fresh-lengths)
      ;;
    w6_progen2_xlarge_base_a|w6_progen2_xlarge_base_b|w6_progen2_xlarge_base_c|w6_progen2_xlarge_base_d)
      py_bin="$PY_GPT"; script_path="$AR_SCRIPT"; model_arg="progen2"
      extra_args=(--progen2-id "hugohrban/progen2-xlarge" --temps 0.85 0.95 --top-p 0.95 --rep-penalty 1.15 --fresh-lengths)
      ;;
    w6_pg2_fulldist_clean)
      py_bin="$PY_GPT"; script_path="$AR_SCRIPT"; model_arg="protgpt2"
      extra_args=(--temp 1.0 --top-k 0 --rep-penalty 1.2 --fresh-lengths)
      ;;
    w6_protmamba_qlfix)
      py_bin="$PY_GPT"; script_path="$AR_SCRIPT"; model_arg="protmamba"
      extra_args=(--temp 0.92 --top-p 0.95 --clusters-json "$W6_INPUTS/clusters_protmamba_w6.json" --fresh-lengths)
      ;;
    w6_poet2_homolog_a|w6_poet2_homolog_b|w6_poet2_homolog_c)
      local sfx="${tag##*_}"
      py_bin="$PY_POET2"; script_path="$WAVE4_SCRIPT"; model_arg="poet2"
      extra_args=(--poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --protocol "homolog" --temp 1.0 --top-p 0.95 --clusters-json "$W6_INPUTS/clusters_poet2_w6_${sfx}.json" --fresh-lengths)
      ;;
    w6_poet2_struct_a|w6_poet2_struct_b)
      local sfx="${tag##*_}"
      py_bin="$PY_POET2"; script_path="$WAVE4_SCRIPT"; model_arg="poet2"
      extra_args=(--poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --protocol "struct" --temp 1.0 --top-p 0.95 --afdb-json "$W6_INPUTS/afdb_poet2_struct_w6_${sfx}.json" --fresh-lengths)
      ;;
    w6_poet2_fulldist_a|w6_poet2_fulldist_b)
      py_bin="$PY_POET2"; script_path="$WAVE4_SCRIPT"; model_arg="poet2"
      extra_args=(--poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --protocol "base" --temp 1.0 --top-p 1.0 --top-k 0 --fresh-lengths)
      ;;
    w6_dayhoff_3b_homolog)
      py_bin="$PY_DAYHOFF"; script_path="$WAVE4_SCRIPT"; model_arg="dayhoff"
      extra_args=(--dayhoff-id "microsoft/Dayhoff-3b-GR-HM-c" --protocol "homolog" --temp 1.0 --top-p 0.95 --clusters-json "$W6_INPUTS/clusters_dayhoff_w6.json" --fresh-lengths)
      ;;
    w6_dayhoff_170m_fulldist)
      py_bin="$PY_DAYHOFF"; script_path="$WAVE4_SCRIPT"; model_arg="dayhoff"
      extra_args=(--dayhoff-id "microsoft/Dayhoff-170m-UR90" --protocol "base" --temp 1.0 --top-p 1.0 --fresh-lengths)
      ;;
    *)
      echo "[ERROR] Unknown Wave-6 job tag: $tag" >&2
      return 2
      ;;
  esac

  local attempt rc got
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "[RUN ] $tag (N=$n, attempt $attempt/$ATTEMPTS) -> $out (log: $log)"
    "$py_bin" -u "$script_path" \
      --model "$model_arg" \
      --pilot \
      --pilot-tag "$tag" \
      --pilot-out "$out" \
      --pilot-n "$n" \
      --manifest "$job_manifest" \
      "${extra_args[@]}" > "$log" 2>&1
    rc=$?
    got=0
    if [ -f "$out" ]; then
      got=$(grep -c '^>' "$out" 2>/dev/null || true)
      got="${got:-0}"
    fi
    if [ "$rc" -eq 0 ] && [ "$got" -ge "$n" ]; then
      echo "[DONE] $tag -> $got seqs"
      return 0
    fi
    if [ "$rc" -eq 0 ] && [ "$got" -gt 0 ] && ! grep -qiE "out of memory|CUDA error|URLError|HTTPError|Timeout" "$log"; then
      echo "[FAIL] $tag deterministic input pool exhausted ($got/$n seqs, rc=0); aborting without redundant retry" >&2
      return 1
    fi
    if grep -qiE "out of memory|CUDA error" "$log"; then
      echo "[OOM ] $tag attempt $attempt (got=$got, rc=$rc); waiting ${BACKOFF}s then retrying"
    else
      echo "[FAIL] $tag attempt $attempt (got=$got, rc=$rc); see $log"
    fi
    [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$BACKOFF"
  done
  echo "[GIVEUP] $tag after $ATTEMPTS attempts" >&2
  return 1
}

rm -f "$FILT_DIR/_ALL_DONE"

if [ "$MODE" != "--filter-only" ]; then
  NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
  [ "${NUM_GPUS:-0}" -lt 1 ] && NUM_GPUS=1

  MIN_GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -n 1 || echo 24000)
  if [ "${MIN_GPU_MIB:-24000}" -ge 44000 ]; then
    WORKERS_PER_GPU=2
  else
    WORKERS_PER_GPU=1
  fi
  N_WORKERS="${W6_WORKERS:-$(( NUM_GPUS * WORKERS_PER_GPU ))}"
  if [ "$NUM_GPUS" -ge 2 ] || [ "${MIN_GPU_MIB:-24000}" -ge 44000 ]; then
    [ "$N_WORKERS" -lt 2 ] && N_WORKERS=2
  else
    [ "$N_WORKERS" -lt 1 ] && N_WORKERS=1
  fi
  [ "$N_WORKERS" -gt 8 ] && N_WORKERS=8

  # Ordered longest wall-clock first, with 6.4B ProGen2-xlarge shards staggered across
  # even and odd slots (indices 1, 4, 7, 10) and interleaved against low-VRAM PoET-2
  # shards so no two xlarge shards start on the same GPU, and EvoDiff shards placed
  # after the initial wave so background Zenodo oaar-38M/640M Range downloads finish
  # with zero GPU idle time.
  JOBS_SPEC=(
    "w6_dayhoff_3b_homolog:1000"
    "w6_progen2_xlarge_base_a:300"
    "w6_poet2_struct_a:300"
    "w6_poet2_homolog_a:360"
    "w6_progen2_xlarge_base_b:300"
    "w6_poet2_struct_b:300"
    "w6_poet2_homolog_b:360"
    "w6_progen2_xlarge_base_c:300"
    "w6_dplm_650m_base_a:800"
    "w6_poet2_homolog_c:360"
    "w6_progen2_xlarge_base_d:300"
    "w6_dplm_650m_base_b:800"
    "w6_EvoDiff_a:1000"
    "w6_evo_640m_qlfix_a:800"
    "w6_EvoDiff_b:1000"
    "w6_evo_640m_qlfix_b:800"
    "w6_evo_38m_base:1200"
    "w6_dplm_150m_base_a:600"
    "w6_dayhoff_170m_fulldist:1500"
    "w6_dplm_150m_base_b:600"
    "w6_poet2_fulldist_a:1000"
    "w6_protmamba_qlfix:1000"
    "w6_poet2_fulldist_b:1000"
    "w6_pg2_fulldist_clean:1500"
  )

  QUEUE_DIR="$OUT_DIR/.queue"
  rm -rf "$QUEUE_DIR"
  mkdir -p "$QUEUE_DIR"
  printf '%s\n' "${JOBS_SPEC[@]}" > "$QUEUE_DIR/jobs.txt"
  echo "0" > "$QUEUE_DIR/cursor.txt"

  echo "=== [Wave 6] Starting dynamic queue (${#JOBS_SPEC[@]} jobs, GPUs=$NUM_GPUS, min_vram=${MIN_GPU_MIB}MiB, workers=$N_WORKERS) at $(date -u +%FT%TZ) ==="

  next_job() {
    (
      flock -x 9
      local idx total line
      idx=$(cat "$QUEUE_DIR/cursor.txt")
      total=$(wc -l < "$QUEUE_DIR/jobs.txt")
      if [ "$idx" -ge "$total" ]; then
        exit 1
      fi
      line=$(sed -n "$((idx + 1))p" "$QUEUE_DIR/jobs.txt")
      echo "$((idx + 1))" > "$QUEUE_DIR/cursor.txt"
      printf '%s\n' "$line"
    ) 9>"$QUEUE_DIR/lock"
  }

  run_worker() {
    local wid="$1"
    local gpu_id=$(( wid % NUM_GPUS ))
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    local job cell n rc=0
    while job="$(next_job)"; do
      cell="${job%%:*}"
      n="${job##*:}"
      if [[ "$cell" == *_[abcd] ]]; then
        local base_cell="${cell%_[abcd]}"
        local merged_fa="$OUT_DIR/${base_cell}.fasta"
        local arch_fa="$OUT_DIR/.shards/${cell}.fasta"
        if [ -f "$merged_fa" ] && [ "$(grep -c '^>' "$merged_fa" 2>/dev/null || true)" -ge 100 ]; then
          echo "[Worker $wid GPU=$gpu_id] SKIP $cell (merged ${base_cell}.fasta already present)"
          continue
        fi
        if [ -f "$arch_fa" ] && [ "$(grep -c '^>' "$arch_fa" 2>/dev/null || true)" -ge "$n" ]; then
          cp -p "$arch_fa" "$OUT_DIR/${cell}.fasta"
          echo "[Worker $wid GPU=$gpu_id] RESTORED archived shard $cell ($n seqs)"
          continue
        fi
      fi

      local ckpt_dir="${OAAR_CKPT_DIR:-${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints}"
      if [ "$cell" = "w6_evo_38m_base" ]; then
        local oaar38="${ckpt_dir}/oaar-38M.tar"
        local waited38=0
        while [ "$(stat -c%s "$oaar38" 2>/dev/null || echo 0)" != "454881175" ]; do
          if [ -f "$BASE_DIR/.oaar_38m.failed" ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: background oaar-38M.tar download failed" >&2
            return 1
          fi
          if [ ! -f "$BASE_DIR/.oaar_fetching.pid" ]; then
            echo "[Worker $wid GPU=$gpu_id] No background .oaar_fetching.pid marker; delegating oaar-38M fetch to EvoDiff."
            break
          fi
          if ! kill -0 "$(cat "$BASE_DIR/.oaar_fetching.pid" 2>/dev/null || echo 0)" 2>/dev/null && [ "$(stat -c%s "$oaar38" 2>/dev/null || echo 0)" != "454881175" ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: background oaar fetcher exited before oaar-38M.tar completed" >&2
            return 1
          fi
          if [ "$waited38" -ge 2700 ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: timed out (45m) waiting for oaar-38M.tar" >&2
            return 1
          fi
          echo "[Worker $wid GPU=$gpu_id] Waiting 15s for verified oaar-38M.tar (${waited38}s elapsed)..."
          sleep 15
          waited38=$(( waited38 + 15 ))
        done
      elif [[ "$cell" == w6_evo_640m_qlfix_* ]] || [[ "$cell" == w6_EvoDiff_* ]]; then
        local oaar640="${ckpt_dir}/oaar-640M.tar"
        local waited640=0
        while [ "$(stat -c%s "$oaar640" 2>/dev/null || echo 0)" != "7716114912" ]; do
          if [ -f "$BASE_DIR/.oaar_640m.failed" ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: background oaar-640M.tar download failed" >&2
            return 1
          fi
          if [ ! -f "$BASE_DIR/.oaar_fetching.pid" ]; then
            echo "[Worker $wid GPU=$gpu_id] No background .oaar_fetching.pid marker; delegating oaar-640M fetch to EvoDiff."
            break
          fi
          if ! kill -0 "$(cat "$BASE_DIR/.oaar_fetching.pid" 2>/dev/null || echo 0)" 2>/dev/null && [ "$(stat -c%s "$oaar640" 2>/dev/null || echo 0)" != "7716114912" ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: background oaar fetcher exited before oaar-640M.tar completed" >&2
            return 1
          fi
          if [ "$waited640" -ge 3600 ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR: timed out (60m) waiting for oaar-640M.tar" >&2
            return 1
          fi
          echo "[Worker $wid GPU=$gpu_id] Waiting 20s for verified oaar-640M.tar (${waited640}s elapsed)..."
          sleep 20
          waited640=$(( waited640 + 20 ))
        done
      fi

      echo "[Worker $wid GPU=$gpu_id] Starting $cell (N=$n) at $(date -u +%FT%TZ)"
      if [[ "$cell" == "w6_dayhoff_3b_homolog" ]] || [[ "$cell" == w6_progen2_xlarge_base_* ]]; then
        # Serialize >=3B models per physical GPU so WORKERS_PER_GPU=2 on 48GB GPUs never OOMs two 3B-6.4B jobs together!
        local job_ok=0
        (
          flock -x 8
          run_w6_job "$cell" "$n"
        ) 8>"$QUEUE_DIR/heavy_gpu_${gpu_id}.lock" && job_ok=1 || job_ok=0
        if [ "$job_ok" -ne 1 ]; then
          echo "[Worker $wid GPU=$gpu_id] ERROR on heavy job $cell (N=$n)" >&2
          rc=1
        fi
      else
        if ! run_w6_job "$cell" "$n"; then
          echo "[Worker $wid GPU=$gpu_id] ERROR on $cell (N=$n)" >&2
          rc=1
        fi
      fi
      echo "[Worker $wid GPU=$gpu_id] Finished $cell at $(date -u +%FT%TZ)"
    done
    return "$rc"
  }

  PIDS=()
  for (( w=0; w<N_WORKERS; w++ )); do
    run_worker "$w" > "$OUT_DIR/logs/_worker_${w}.log" 2>&1 &
    PIDS+=("$!")
  done

  FAIL_WORKERS=0
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      FAIL_WORKERS=$(( FAIL_WORKERS + 1 ))
    fi
  done

  echo "=== [Wave 6] Generation workers finished (failed_workers=$FAIL_WORKERS) at $(date -u +%FT%TZ) ==="
  if [ "$FAIL_WORKERS" -gt 0 ]; then
    echo "[ERROR] $FAIL_WORKERS Wave 6 generation worker(s) reported errors; aborting before shard merge." >&2
    exit 1
  fi
fi

# Merge all sharded Wave-6 FASTAs into their canonical `w6_<cell>.fasta` files (archiving raw shards non-destructively)
"$MAIN_PY" - "$OUT_DIR" "$ROUND2_DIR" <<'PY' || exit 1
from pathlib import Path
import shutil
import sys

out_dir = Path(sys.argv[1])
round2_dir = Path(sys.argv[2])
sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

shard_archive = out_dir / ".shards"
shard_archive.mkdir(parents=True, exist_ok=True)
SHARD_GROUPS = [
    ("w6_poet2_homolog", "PoET2", ["w6_poet2_homolog_a.fasta", "w6_poet2_homolog_b.fasta", "w6_poet2_homolog_c.fasta"]),
    ("w6_poet2_struct", "PoET2", ["w6_poet2_struct_a.fasta", "w6_poet2_struct_b.fasta"]),
    ("w6_poet2_fulldist", "PoET2", ["w6_poet2_fulldist_a.fasta", "w6_poet2_fulldist_b.fasta"]),
    ("w6_EvoDiff", "EvoDiff", ["w6_EvoDiff_a.fasta", "w6_EvoDiff_b.fasta"]),
    ("w6_evo_640m_qlfix", "EvoDiff", ["w6_evo_640m_qlfix_a.fasta", "w6_evo_640m_qlfix_b.fasta"]),
    (
        "w6_progen2_xlarge_base",
        "ProGen2",
        [
            "w6_progen2_xlarge_base_a.fasta",
            "w6_progen2_xlarge_base_b.fasta",
            "w6_progen2_xlarge_base_c.fasta",
            "w6_progen2_xlarge_base_d.fasta",
        ],
    ),
    ("w6_dplm_650m_base", "DPLM", ["w6_dplm_650m_base_a.fasta", "w6_dplm_650m_base_b.fasta"]),
    ("w6_dplm_150m_base", "DPLM", ["w6_dplm_150m_base_a.fasta", "w6_dplm_150m_base_b.fasta"]),
]

for cell_name, prefix, shard_names in SHARD_GROUPS:
    shard_paths = [out_dir / sn for sn in shard_names]
    merged_out = out_dir / f"{cell_name}.fasta"
    if merged_out.exists() and merged_out.stat().st_size > 0 and not any(fp.exists() for fp in shard_paths):
        print(f"[Merge] Existing merged {merged_out.name} present and shards already archived; keeping.")
        continue
    missing_shards = [fp.name for fp in shard_paths if not (fp.exists() and fp.stat().st_size > 0)]
    if missing_shards:
        raise RuntimeError(f"Missing or empty shard(s) for {cell_name}: {missing_shards}")
    seen = set()
    merged = []
    for fp in shard_paths:
        for hdr, seq in parse_fasta(fp):
            if is_valid_synthetic_seq(seq) and seq not in seen:
                seen.add(seq)
                parts = hdr.split(maxsplit=1)
                meta = parts[1] if len(parts) > 1 else hdr
                for sfx in ("_a", "_b", "_c", "_d"):
                    meta = meta.replace(f"cell={cell_name}{sfx}", f"cell={cell_name}")
                merged.append((meta, seq))
    if not merged:
        raise RuntimeError(f"0 valid sequences after merging shards for {cell_name}")
    with open(merged_out, "w", encoding="utf-8") as fh:
        for i, (meta, seq) in enumerate(merged, 1):
            fh.write(f">{prefix}_{i:04d} {meta}\n{seq}\n")
    print(f"[Merge] Wrote {len(merged)} deduplicated valid sequences -> {merged_out}")
    for fp in shard_paths:
        shutil.move(str(fp), str(shard_archive / fp.name))
PY

MIN_RAW_SEQS="${W6_MIN_RAW_SEQS:-100}"
MIN_FILT_SEQS="${W6_MIN_FILT_SEQS:-50}"

missing=0
for cell in "${EXPECTED_CELLS[@]}"; do
  fasta="$OUT_DIR/$cell.fasta"
  if [ -f "$fasta" ]; then
    cnt=$(grep -c '^>' "$fasta" 2>/dev/null || true)
    cnt="${cnt:-0}"
    if [ "$cnt" -lt "$MIN_RAW_SEQS" ]; then
      echo "  [SHORT] $cell.fasta ($cnt seqs < $MIN_RAW_SEQS minimum)" >&2
      missing=$((missing + 1))
    else
      echo "  [OK  ] $cell.fasta ($cnt seqs)"
    fi
  else
    echo "  [MISS] $cell.fasta" >&2
    missing=$((missing + 1))
  fi
done
if [ "$missing" -gt 0 ]; then
  echo "[ERROR] $missing/13 expected Wave 6 raw FASTAs missing or under-populated; aborting before MMseqs2" >&2
  exit 1
fi

MMSEQS_BIN="${MMSEQS_BIN:-$(command -v mmseqs || true)}"
if [ -z "$MMSEQS_BIN" ] || [ ! -x "$MMSEQS_BIN" ]; then
  for _cand_mm in \
    "/usr/local/bin/mmseqs" \
    "$ROUND2_DIR/.natural_build/bin_x86_64/mmseqs/bin/mmseqs" \
    "$ROUND2_DIR/inputs_cache/bin/mmseqs/bin/mmseqs"; do
    if [ -x "$_cand_mm" ]; then
      MMSEQS_BIN="$_cand_mm"
      break
    fi
  done
fi
if [ -z "$MMSEQS_BIN" ] || [ ! -x "$MMSEQS_BIN" ]; then
  echo "[ERROR] mmseqs binary not found; cannot run Wave 6 identity filtering" >&2
  exit 1
fi

BASE_NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_all_with_viral_ref.fasta}"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_all_with_viral_ref.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
NAT_12K_REF="${NAT_12K_REF:-$ROUND2_DIR/natural_strata_12k.fasta}"
NAT_AUX_V26_REF="${NAT_AUX_V26_REF:-$ROUND2_DIR/natural_aux_hardmine_v26.fasta}"
VIRAL_HOLDOUT_REF="${VIRAL_HOLDOUT_REF:-$ROUND2_DIR/.natural_build/sprot_viral_holdout_ref.fasta}"

# Keep `.fa` extension so `identity_filter.py` (`syn_dir.glob("*.fasta")`) skips it!
# Include 100% of Wave-6 conditioning prompts (`$W6_INPUTS/*.json`) PLUS 100% of sibling cluster
# members in `$W6_INPUTS/*.fasta*` so both direct prompt copies AND un-prompted TrEMBL sibling
# ortholog reconstructions (>=0.90-ID) are caught!
COMBINED_NAT_REF="$OUT_DIR/.combined_nat_ref.fa"
"$MAIN_PY" - "$BASE_NAT_REF" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W6_INPUTS" "$ROUND2_DIR" "$COMBINED_NAT_REF" <<'PY' || exit 1
import gzip
import json
from pathlib import Path
import sys

round2_dir = Path(sys.argv[6]).resolve()
sys.path.insert(0, str(round2_dir))
from common import parse_fasta

w6_inputs_dir = Path(sys.argv[5])
out_path = Path(sys.argv[7])

def iter_fasta_any(path: Path):
    if path.suffix == ".gz":
        hdr = None
        chunks = []
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as gfh:
            for line in gfh:
                s = line.strip()
                if not s:
                    continue
                if s.startswith(">"):
                    if hdr is not None:
                        yield hdr, "".join(chunks)
                    hdr = s[1:].strip()
                    chunks = []
                else:
                    chunks.append(s)
            if hdr is not None:
                yield hdr, "".join(chunks)
    else:
        yield from parse_fasta(path)

seen = set()
written = 0
w6_prompt_added = 0
w6_sibling_added = 0
with open(out_path, "w", encoding="utf-8") as out:
    for src in sys.argv[1:5]:
        p = Path(src)
        if not p.is_file():
            continue
        for hdr, seq in parse_fasta(p):
            if seq and seq not in seen:
                seen.add(seq)
                written += 1
                out.write(f">{hdr}\n{seq}\n")
    if w6_inputs_dir.is_dir():
        for jp in sorted(w6_inputs_dir.glob("*.json")):
            try:
                entries = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(entries, list):
                continue
            for idx, e in enumerate(entries, 1):
                if not isinstance(e, dict):
                    continue
                cid = str(e.get("cluster_id") or e.get("acc") or idx)
                for h_i, hs in enumerate(e.get("homologs", []), 1):
                    s = str(hs).strip()
                    if s and s not in seen:
                        seen.add(s)
                        written += 1
                        w6_prompt_added += 1
                        out.write(f">w6prompt_{jp.stem}_{cid}_h{h_i}\n{s}\n")
                ns = str(e.get("native_seq") or "").strip()
                if ns and ns not in seen:
                    seen.add(ns)
                    written += 1
                    w6_prompt_added += 1
                    out.write(f">w6prompt_{jp.stem}_{cid}_nat\n{ns}\n")
        for fp_sib in sorted(list(w6_inputs_dir.glob("*.fasta")) + list(w6_inputs_dir.glob("*.fasta.gz"))):
            for hdr, seq in iter_fasta_any(fp_sib):
                if seq and seq not in seen:
                    seen.add(seq)
                    written += 1
                    w6_sibling_added += 1
                    out.write(f">{hdr}\n{seq}\n")
if written < 10000:
    raise RuntimeError(f"Combined natural reference unexpectedly small: {written} seqs")
print(
    f"[NatRef] Built combined natural+viral+W6-prompt+sibling reference "
    f"({written:,} unique seqs, incl. +{w6_prompt_added:,} W6 prompts & +{w6_sibling_added:,} W6 cluster siblings) -> {out_path}"
)
PY

MMSEQS_THREADS="${MMSEQS_THREADS:-12}"

echo "=== [Wave 6 Eval 1/3] Running MMseqs2 identity_filter.py (near_nat_id vs Swiss-Prot + 12k + AuxV26 + Viral) ==="
"$MAIN_PY" -u "$ROUND2_DIR/identity_filter.py" \
  --synthetic-dir "$OUT_DIR" \
  --natural-ref "$COMBINED_NAT_REF" \
  --mmseqs "$MMSEQS_BIN" \
  --threads "$MMSEQS_THREADS" \
  --out "$OUT_DIR/identity_filter_report.txt" > "$OUT_DIR/_idfilter.log" 2>&1 || {
    rm -f "$COMBINED_NAT_REF"
    echo "[ERROR] identity_filter.py failed; see $OUT_DIR/_idfilter.log" >&2
    exit 1
  }
rm -f "$COMBINED_NAT_REF"

STAGE_NAT90_DIR="$OUT_DIR/.stage_near_nat90"
rm -rf "$STAGE_NAT90_DIR"
mkdir -p "$STAGE_NAT90_DIR"

echo "=== [Wave 6 Eval 2/3] Filtering near-natural sequences (<0.90) -> $STAGE_NAT90_DIR ==="
"$MAIN_PY" -u "$ROUND2_DIR/filter_identity.py" \
  --syn-dir "$OUT_DIR" \
  --flagged "$OUT_DIR/identity_filter_report.txt.flagged.tsv" \
  --out-dir "$STAGE_NAT90_DIR" \
  --max-near-nat-id 0.90 > "$FILT_DIR/_filter_near_nat90.log" 2>&1 || {
    rm -rf "$STAGE_NAT90_DIR"
    echo "[ERROR] filter_identity.py failed; see $FILT_DIR/_filter_near_nat90.log" >&2
    exit 1
  }

echo "=== [Wave 6 Eval 3/3] Enforcing exact cross-wave dedup + <0.90 holdout dedup (Part-B + W5.5 holdout) + <0.90 internal dedup -> $FILT_DIR ==="
"$MAIN_PY" - "$STAGE_NAT90_DIR" "$FILT_DIR" "$ROUND2_DIR" "$BASE_DIR" "$MMSEQS_BIN" "$MMSEQS_THREADS" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W6_INPUTS" <<'PY' || { rm -rf "$STAGE_NAT90_DIR"; exit 1; }
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

stage_dir = Path(sys.argv[1]).resolve()
filt_dir = Path(sys.argv[2]).resolve()
round2_dir = Path(sys.argv[3]).resolve()
base_dir = Path(sys.argv[4]).resolve()
mmseqs_bin = sys.argv[5]
threads = int(sys.argv[6])
nat_12k_path = Path(sys.argv[7]).resolve()
nat_aux_v26_path = Path(sys.argv[8]).resolve()
viral_holdout_path = Path(sys.argv[9]).resolve()
w6_inputs_dir = Path(sys.argv[10]).resolve()

sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

if not nat_12k_path.is_file():
    raise FileNotFoundError(f"Missing required natural_strata_12k.fasta: {nat_12k_path}")
if not viral_holdout_path.is_file():
    raise FileNotFoundError(f"Missing required sprot_viral_holdout_ref.fasta: {viral_holdout_path}")

# 1. Collect exact-dedup sequences (all Waves 1-5.5 + naturals + virals + prompts) AND locked eval holdouts
exact_forb: Set[str] = set()
nat_12k_seqs = [s for _, s in parse_fasta(nat_12k_path)]
viral_seqs = [s for _, s in parse_fasta(viral_holdout_path)]
aux_v26_seqs = [s for _, s in parse_fasta(nat_aux_v26_path)] if nat_aux_v26_path.is_file() else []
exact_forb.update(nat_12k_seqs)
exact_forb.update(viral_seqs)
exact_forb.update(aux_v26_seqs)

# Reconstruct exact 31-cell Part-B benchmark + exact 2,682-seq Wave-5.5 15% stress holdout
part_b_and_w55_holdout_seqs: List[str] = []
w5_dir = base_dir / "sequences_wave5_filtered"
if not w5_dir.is_dir():
    w5_dir = round2_dir.parent / "sequences_wave5_filtered"
w55_dir = base_dir / "sequences_wave55_filtered"
if not w55_dir.is_dir():
    w55_dir = round2_dir.parent / "sequences_wave55_filtered"

import train_pertoken_detector as tpd

cells, nat_obj = tpd.load_pertoken_benchmark_sequences(nat_12k_path, wave5_dir=w5_dir if w5_dir.is_dir() else None)
if len(cells) < 31:
    raise RuntimeError(f"Expected 31 Part-B benchmark cells for holdout guard, found {len(cells)}")
seen_locked = set(nat_obj.seqs)
for cd in cells.values():
    seen_locked.update(cd.seqs)
    part_b_and_w55_holdout_seqs.extend(cd.seqs)
    exact_forb.update(cd.seqs)

w55_holdout_count = 0
if w55_dir.is_dir() and any(w55_dir.glob("w55_*.fasta")):
    w55_pools = tpd.load_wave55_auxiliary_pool(w55_dir, cells, holdout_frac=0.15, extra_seen=seen_locked)
    for wp in w55_pools.values():
        w55_holdout_count += len(wp.eval_seqs)
        part_b_and_w55_holdout_seqs.extend(wp.eval_seqs)
        exact_forb.update(wp.eval_seqs)
        exact_forb.update(wp.mine_seqs)
    if w55_holdout_count < 2000:
        raise RuntimeError(f"Wave-5.5 holdout unexpectedly small ({w55_holdout_count} seqs) in {w55_dir}")
print(
    f"[W6Filter] Reconstructed Part-B ({len(cells)} cells) + Wave-5.5 holdout ({w55_holdout_count} seqs) "
    f"for exact & <0.90 holdout dedup (Waves 1-5.5 parity: generated synthetics bounded at <0.90, NOT <0.25)."
)

# Also add all Wave 1-6 template/prompt sequences & Waves 1-5.5 FASTAs to exact_forb
inputs_root = base_dir / "inputs_round2"
if not inputs_root.is_dir():
    inputs_root = round2_dir / "inputs_cache"

manifest_p = inputs_root / "manifest.json"
if manifest_p.is_file():
    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
    for pool in mdata.get("afdb_pools", {}).values():
        for e in pool:
            if e.get("native_seq"):
                exact_forb.add(str(e["native_seq"]))

json_globs = [inputs_root / "protmamba_clusters.json"]
for sub_w in ("wave5", "wave55"):
    if (inputs_root / sub_w).is_dir():
        json_globs.extend(sorted((inputs_root / sub_w).glob("*.json")))
if w6_inputs_dir.is_dir():
    json_globs.extend(sorted(w6_inputs_dir.glob("*.json")))
for jglob in json_globs:
    if jglob.is_file():
        for e in json.loads(jglob.read_text(encoding="utf-8")):
            for hs in e.get("homologs", []):
                exact_forb.add(str(hs))
            if e.get("native_seq"):
                exact_forb.add(str(e["native_seq"]))

for root_cand in (base_dir, round2_dir.parent):
    for sdir_name in (
        "sequences",
        "sequences_round2",
        "sequences_wave3",
        "sequences_wave4",
        "sequences_wave4_filtered",
        "sequences_wave5",
        "sequences_wave5_filtered",
        "sequences_wave55",
        "sequences_wave55_filtered",
    ):
        sd = root_cand / sdir_name
        if sd.is_dir():
            for fp in sd.glob("*.fasta"):
                for _, s in parse_fasta(fp):
                    exact_forb.add(s)
pilot_dir = round2_dir / "sequences_pilot"
if pilot_dir.is_dir():
    for fp in pilot_dir.glob("*.fasta"):
        for _, s in parse_fasta(fp):
            exact_forb.add(s)

# 2. Load staged (<0.90 near-natural filtered) Wave-6 records, enforce is_valid_synthetic_seq + exact dedup
cell_records: Dict[str, List[Tuple[str, str, str]]] = {}
qid_to_seq: Dict[str, str] = {}
seen_w6_exact: Set[str] = set()
raw_counts: Dict[str, int] = {}
q_counter = 0

for fp in sorted(stage_dir.glob("w6_*.fasta")):
    cell = fp.stem
    recs = parse_fasta(fp)
    raw_counts[cell] = len(recs)
    kept_cell: List[Tuple[str, str, str]] = []
    for hdr, seq in recs:
        if not is_valid_synthetic_seq(seq):
            continue
        if seq in exact_forb or seq in seen_w6_exact:
            continue
        seen_w6_exact.add(seq)
        q_counter += 1
        qid = f"w6q_{q_counter}"
        qid_to_seq[qid] = seq
        kept_cell.append((qid, hdr, seq))
    cell_records[cell] = kept_cell

print(f"[W6Filter] Loaded {q_counter:,} unique valid Wave-6 candidates across {len(cell_records)} cells.")
if q_counter == 0:
    raise RuntimeError("0 Wave-6 candidates survived initial exact-dedup + quality gate.")

tmp_root = Path(tempfile.mkdtemp(prefix="w6_lt90_dedup_"))
try:
    q_fa = tmp_root / "w6_queries.fa"
    with open(q_fa, "w", encoding="utf-8") as qfh:
        for qid, seq in qid_to_seq.items():
            qfh.write(f">{qid}\n{seq}\n")

    # 3a. Screen <0.90 near-duplicate synthetics against locked Part-B + W5.5 15% stress holdout
    flagged_holdout90: Set[str] = set()
    if part_b_and_w55_holdout_seqs:
        t_fa = tmp_root / "tgt_holdout.fa"
        res_tsv = tmp_root / "hits_holdout90.tsv"
        scr = tmp_root / "scr_holdout90"
        seen_t: Set[str] = set()
        n_t = 0
        with open(t_fa, "w", encoding="utf-8") as tfh:
            for s in part_b_and_w55_holdout_seqs:
                if s and s not in seen_t:
                    seen_t.add(s)
                    n_t += 1
                    tfh.write(f">t{n_t}\n{s}\n")
        if n_t > 0:
            subprocess.run(
                [
                    mmseqs_bin,
                    "easy-search",
                    str(q_fa),
                    str(t_fa),
                    str(res_tsv),
                    str(scr),
                    "-s",
                    "7.5",
                    "--min-seq-id",
                    "0.90",
                    "-c",
                    "0.80",
                    "--cov-mode",
                    "0",
                    "--format-output",
                    "query,target,fident",
                    "--threads",
                    str(threads),
                    "-v",
                    "0",
                ],
                check=True,
            )
            if res_tsv.exists():
                with open(res_tsv, "r", encoding="utf-8") as rfh:
                    for line in rfh:
                        parts = line.strip().split("\t")
                        if len(parts) < 3:
                            continue
                        qid, _, fid_s = parts[:3]
                        fid = float(fid_s)
                        if fid > 1.0:
                            fid /= 100.0
                        if fid >= 0.90:
                            flagged_holdout90.add(qid)
            print(
                f"  [MMseqs <0.90 vs PartB+W55 holdout] ({n_t:>6,} unique refs): "
                f"flagged {len(flagged_holdout90):>5,} near-duplicate Wave-6 seqs"
            )

    surv_fa = tmp_root / "w6_surv_lt90.fa"
    n_surv_holdout = 0
    with open(surv_fa, "w", encoding="utf-8") as sfh:
        for cell in sorted(cell_records):
            for qid, _, seq in cell_records[cell]:
                if qid not in flagged_holdout90:
                    n_surv_holdout += 1
                    sfh.write(f">{qid}\n{seq}\n")
    if n_surv_holdout == 0:
        raise RuntimeError("0 Wave-6 sequences survived <0.90 holdout dedup.")

    # 3b. Internal <0.90 deduplication across all surviving Wave-6 sequences via mmseqs easy-cluster
    clu_prefix = tmp_root / "w6_clu90"
    clu_scr = tmp_root / "scr_clu90"
    subprocess.run(
        [
            mmseqs_bin,
            "easy-cluster",
            str(surv_fa),
            str(clu_prefix),
            str(clu_scr),
            "--min-seq-id",
            "0.90",
            "-c",
            "0.80",
            "--cov-mode",
            "0",
            "--threads",
            str(threads),
            "-v",
            "0",
        ],
        check=True,
    )
    clu_tsv = Path(f"{clu_prefix}_cluster.tsv")
    rep_qids: Set[str] = set()
    seen_clu_reps: Set[str] = set()
    with open(clu_tsv, "r", encoding="utf-8") as cfh:
        for line in cfh:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                rep_id = parts[0]
                if rep_id not in seen_clu_reps:
                    seen_clu_reps.add(rep_id)
                    rep_qids.add(rep_id)
    print(
        f"  [MMseqs <0.90 internal dedup] {n_surv_holdout:,} clean seqs -> "
        f"{len(rep_qids):,} <0.90 cluster reps (dropped {n_surv_holdout - len(rep_qids):,})"
    )

    summary_lines = [
        f"{'Cell':<28} | {'Staged90':>8} | {'<90%Hold':>9} | {'<90%Dedup':>9}",
        "-" * 64,
    ]
    filt_dir.mkdir(parents=True, exist_ok=True)
    for cell in sorted(cell_records):
        recs_c = cell_records[cell]
        n_hold_c = sum(1 for qid, _, _ in recs_c if qid not in flagged_holdout90)
        final_c = [(hdr, seq) for qid, hdr, seq in recs_c if qid in rep_qids]
        out_fp = filt_dir / f"{cell}.fasta"
        with open(out_fp, "w", encoding="utf-8") as ofh:
            for hdr, seq in final_c:
                ofh.write(f">{hdr}\n{seq}\n")
        summary_lines.append(
            f"{cell:<28} | {raw_counts.get(cell, 0):>8} | {n_hold_c:>9} | {len(final_c):>9}"
        )

    summary_txt = "\n".join(summary_lines) + "\n"
    print("\n" + summary_txt)
    (filt_dir / "wave6_filter_summary.txt").write_text(summary_txt, encoding="utf-8")
finally:
    shutil.rmtree(tmp_root, ignore_errors=True)
PY
rm -rf "$STAGE_NAT90_DIR"

filt_missing=0
for cell in "${EXPECTED_CELLS[@]}"; do
  ffasta="$FILT_DIR/$cell.fasta"
  fcnt=0
  if [ -f "$ffasta" ]; then
    fcnt=$(grep -c '^>' "$ffasta" 2>/dev/null || true)
    fcnt="${fcnt:-0}"
  fi
  if [ ! -f "$ffasta" ] || [ "$fcnt" -lt "$MIN_FILT_SEQS" ]; then
    echo "  [FILT-MISS] $cell.fasta ($fcnt seqs < $MIN_FILT_SEQS minimum)" >&2
    filt_missing=$((filt_missing + 1))
  else
    echo "  [FILT-OK  ] $cell.fasta ($fcnt seqs)"
  fi
done
if [ "$filt_missing" -gt 0 ]; then
  echo "[ERROR] $filt_missing/13 filtered Wave 6 FASTAs missing or <$MIN_FILT_SEQS seqs; aborting before _ALL_DONE" >&2
  exit 1
fi

echo "=== WAVE 6 GENERATION (<25%-ID CONDITIONING + <0.90 SYNTHETIC IDENTITY FILTERING) COMPLETE AT $(date -u +%FT%TZ) ==="
touch "$FILT_DIR/_ALL_DONE"
