#!/usr/bin/env bash
# Wave 7 Matched-Natural Conditioning Generation (9 Waves 1-6 Conditioned Cells / 28 Shards) +
# Strict <0.90 Near-Natural, <0.25 Eval-Leakage, and Confirmed In-Family Verification Driver.
#
# Self-contained (leaves all Waves 1-6 scripts and FASTAs completely untouched):
#   1. Unpacks pre-extracted full-length & domain-sliced AFDB v4/v6 PDBs (`w7_pdbs.tar.gz`).
#   2. Runs a dynamic multi-GPU work queue across 28 shards (all 9 Waves 1-6 conditioned cells):
#      - Structure (6): w7_proteinmpnn, w7_saprot, w7_esm_if1, w7_esm3, w7_dplm2_invfold, w7_poet2_struct
#      - Homolog   (3): w7_protmamba_qlfix, w7_dayhoff_3b_homolog, w7_poet2_homolog
#   3. Merges shards into 9 canonical `w7_<cell>.fasta` files in `sequences_wave7/`.
#   4. Runs `identity_filter.py` + `filter_identity.py` (`near_nat_id < 0.90` vs Swiss-Prot + 12k +
#      AuxV26 + viral holdout + 100% of Wave-7 prompts & sibling homologs).
#   5. Runs strict bidirectional MMseqs2 `<0.25`-ID eval-leakage screening against `natural_strata_12k`,
#      `sprot_viral_holdout_ref`, `w55_holdout_clean_lt25`, and all Part-B benchmark synthetics.
#   6. Enforces exact cross-wave dedup (Waves 1-6 + naturals) + `<0.90` internal dedup (`-c 0.80`).
#   7. Runs authoritative pair confirmation against each target `AuxNatV26_*` natural, routes any
#      off-family drift to `sequences_wave7/unmatched_drift/`, and emits:
#        - `sequences_wave7_filtered/w7_<cell>.fasta` (100% confirmed 1:1 matched-family pairs)
#        - `sequences_wave7_filtered/w7_matched_pairs.tsv` (exact 30-col `matched_family_pairs_v27.tsv` schema)
#        - `sequences_wave7_filtered/wave7_filter_summary.txt`
#        - `sequences_wave7_filtered/_ALL_DONE`
#
# Modes:
#   bash round2/run_wave7_matched_nat.sh               # full multi-GPU generation + post-gen filtering
#   bash round2/run_wave7_matched_nat.sh --filter-only # post-gen merge + filtering + pair verification only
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

export PY_DPLM2="${PY_DPLM2:-$MAIN_PY}"
export PY_POET2="${PY_POET2:-$ENV_ROOT/poet2_env/bin/python}"
export PY_DAYHOFF="${PY_DAYHOFF:-$ENV_ROOT/dayhoff_env/bin/python}"
export PY_ESM3="${PY_ESM3:-$ENV_ROOT/esm3_env/bin/python}"

W7_CANARY="${W7_CANARY:-0}"
if [ "$W7_CANARY" -eq 1 ]; then
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave7_canary}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave7_canary_filtered}"
else
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave7}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave7_filtered}"
fi
export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
[ -f "$MANIFEST" ] || MANIFEST="$ROUND2_DIR/inputs_cache/manifest.json"
export W7_INPUTS="${W7_INPUTS:-$BASE_DIR/inputs_round2/wave7}"
[ -d "$W7_INPUTS" ] || W7_INPUTS="$ROUND2_DIR/inputs_cache/wave7"

DPLM_SRC="${DPLM_SRC:-$REPO_ROOT/dplm/src}"
[ -d "$DPLM_SRC" ] || DPLM_SRC="$ROUND2_DIR/repos_cache/dplm/src"
MPNN_REPO="${MPNN_REPO:-$REPO_ROOT/ProteinMPNN}"
POET2_REPO="${POET2_REPO:-$REPO_ROOT/PoET-2}"
POET2_CKPT="${POET2_CKPT:-$INPUT_ROOT/poet2/poet-2.ckpt}"
PROTMAMBA_WEIGHTS="${PROTMAMBA_WEIGHTS:-$BASE_DIR/inputs_round2/protmamba_pytorch_model.bin}"
[ -f "$PROTMAMBA_WEIGHTS" ] || PROTMAMBA_WEIGHTS="$ROUND2_DIR/inputs_cache/protmamba_pytorch_model.bin"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-$(command -v foldseek || echo /usr/local/bin/foldseek)}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GEN_SCRIPT="$ROUND2_DIR/gen_matched_nat_w7.py"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$OUT_DIR/.shards" "$FILT_DIR"

if [ -f "$W7_INPUTS/w7_pdbs.tar.gz" ]; then
  if [ ! -f "$W7_INPUTS/.pdbs_unpacked_stamp" ] || [ "$W7_INPUTS/w7_pdbs.tar.gz" -nt "$W7_INPUTS/.pdbs_unpacked_stamp" ] || [ ! -d "$W7_INPUTS/pdbs" ]; then
    echo "[Wave 7] Unpacking $W7_INPUTS/w7_pdbs.tar.gz -> $W7_INPUTS/ ..."
    tar -xzf "$W7_INPUTS/w7_pdbs.tar.gz" -C "$W7_INPUTS"
    touch "$W7_INPUTS/.pdbs_unpacked_stamp"
  fi
fi

ATTEMPTS="${ATTEMPTS:-3}"
BACKOFF="${BACKOFF:-60}"
W7_LIMIT="${W7_LIMIT:-0}"
if [ "$W7_CANARY" -eq 1 ] && [ "$W7_LIMIT" -le 0 ]; then
  W7_LIMIT=16
fi
W7_STRATIFIED_LIMIT="${W7_STRATIFIED_LIMIT:-$W7_CANARY}"

shard_target_count() {
  local jpath="$1"
  "$MAIN_PY" -c 'import json, sys; print(len(json.loads(open(sys.argv[1]).read())))' "$jpath" 2>/dev/null || echo 0
}

run_w7_shard() {
  local shard_tag="$1"
  local model_arg="$2"
  local cell_tag="$3"
  local input_json="$4"
  local py_bin="$5"
  shift 5
  local extra_args=("$@")

  local out="$OUT_DIR/${shard_tag}.fasta"
  local log="$OUT_DIR/logs/${shard_tag}.log"

  if [ ! -s "$input_json" ]; then
    echo "[SKIP] $shard_tag missing input JSON $input_json"
    return 0
  fi
  local n_targets
  n_targets="$(shard_target_count "$input_json")"
  if [ "${n_targets:-0}" -eq 0 ]; then
    echo "[SKIP] $shard_tag has 0 targets in $(basename "$input_json")"
    : > "$out"
    return 0
  fi
  if [ "$W7_LIMIT" -gt 0 ] && [ "$n_targets" -gt "$W7_LIMIT" ]; then
    n_targets="$W7_LIMIT"
  fi

  local done_marker="$OUT_DIR/.shards/${shard_tag}.done"
  local archived_out="$OUT_DIR/.shards/${shard_tag}.fasta"
  local merged_cell_out="$OUT_DIR/${cell_tag}.fasta"
  if [ -f "$done_marker" ] && { [ -s "$out" ] || [ -s "$archived_out" ] || [ -s "$merged_cell_out" ]; }; then
    local src_check="$out"
    [ -s "$src_check" ] || src_check="$archived_out"
    [ -s "$src_check" ] || src_check="$merged_cell_out"
    local have
    have=$(grep -c '^>' "$src_check" 2>/dev/null || true)
    echo "[SKIP] $shard_tag already marked done ($have seqs in $(basename "$src_check"))"
    return 0
  fi

  local limit_flags=(--limit "$W7_LIMIT")
  if [ "${W7_STRATIFIED_LIMIT:-0}" -eq 1 ] && [ "$W7_LIMIT" -gt 0 ]; then
    limit_flags+=(--stratified-limit)
  fi

  local attempt rc got
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "[RUN ] $shard_tag (model=$model_arg, targets=$n_targets, attempt $attempt/$ATTEMPTS) -> $out"
    "$py_bin" -u "$GEN_SCRIPT" \
      --model "$model_arg" \
      --input-json "$input_json" \
      --out-fasta "$out" \
      --cell-tag "$cell_tag" \
      --manifest "$MANIFEST" \
      --pdb-root "$W7_INPUTS" \
      "${limit_flags[@]}" \
      "${extra_args[@]}" > "$log" 2>&1
    rc=$?
    got=0
    if [ -f "$out" ]; then
      got=$(grep -c '^>' "$out" 2>/dev/null || true)
      got="${got:-0}"
    fi
    if [ "$rc" -eq 0 ] && [ "$got" -gt 0 ]; then
      touch "$done_marker"
      echo "[DONE] $shard_tag -> $got/$n_targets seqs"
      return 0
    fi
    if grep -qiE "out of memory|CUDA error" "$log"; then
      echo "[OOM ] $shard_tag attempt $attempt (got=$got, rc=$rc); waiting ${BACKOFF}s then retrying (checkpoint resume)"
    else
      echo "[FAIL] $shard_tag attempt $attempt (got=$got, rc=$rc); see $log"
    fi
    [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$BACKOFF"
  done
  echo "[GIVEUP] $shard_tag after $ATTEMPTS attempts" >&2
  return 1
}

dispatch_shard() {
  local tag="$1"
  local sfx="${tag##*_}"
  case "$tag" in
    w7_poet2_struct_*)
      run_w7_shard "$tag" "poet2_struct" "w7_poet2_struct" \
        "$W7_INPUTS/struct_poet2_w7_${sfx}.json" "$PY_POET2" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --temp 1.0 --top-p 0.95
      ;;
    w7_poet2_homolog_*)
      run_w7_shard "$tag" "poet2_homolog" "w7_poet2_homolog" \
        "$W7_INPUTS/clusters_poet2_w7_${sfx}.json" "$PY_POET2" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --temp 1.0 --top-p 0.95
      ;;
    w7_dayhoff_3b_homolog_*)
      run_w7_shard "$tag" "dayhoff_homolog" "w7_dayhoff_3b_homolog" \
        "$W7_INPUTS/clusters_dayhoff_w7_${sfx}.json" "$PY_DAYHOFF" \
        --dayhoff-id "microsoft/Dayhoff-3b-GR-HM-c" --temp 1.0 --top-p 0.95
      ;;
    w7_esm3_*)
      run_w7_shard "$tag" "esm3" "w7_esm3" \
        "$W7_INPUTS/struct_esm3_w7_${sfx}.json" "$PY_ESM3" \
        --temps 0.5 0.7 0.8
      ;;
    w7_esm_if1_*)
      run_w7_shard "$tag" "esm_if1" "w7_esm_if1" \
        "$W7_INPUTS/struct_esm_if1_w7_${sfx}.json" "$PY_DPLM2" \
        --temps 0.3 0.5 0.7
      ;;
    w7_dplm2_invfold_*)
      run_w7_shard "$tag" "dplm2_invfold" "w7_dplm2_invfold" \
        "$W7_INPUTS/struct_dplm2_invfold_w7_${sfx}.json" "$PY_DPLM2" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:0.1" --temp 1.0
      ;;
    w7_protmamba_qlfix_*)
      run_w7_shard "$tag" "protmamba" "w7_protmamba_qlfix" \
        "$W7_INPUTS/clusters_protmamba_w7_${sfx}.json" "$PY_DPLM2" \
        --protmamba-weights "$PROTMAMBA_WEIGHTS" --temp 0.92 --top-p 0.95
      ;;
    w7_saprot_*)
      run_w7_shard "$tag" "saprot" "w7_saprot" \
        "$W7_INPUTS/struct_saprot_w7_${sfx}.json" "$PY_DPLM2" \
        --foldseek-bin "$FOLDSEEK_BIN" --temps 0.3 0.5 0.8
      ;;
    w7_proteinmpnn_*)
      run_w7_shard "$tag" "proteinmpnn" "w7_proteinmpnn" \
        "$W7_INPUTS/struct_proteinmpnn_w7_${sfx}.json" "$PY_DPLM2" \
        --mpnn-repo "$MPNN_REPO" --mpnn-variant "v_48_020" --mpnn-sampling-temp 0.2 0.3 0.4
      ;;
    *)
      echo "[ERROR] Unknown Wave-7 shard tag: $tag" >&2
      return 2
      ;;
  esac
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
  export W7_WORKERS_PER_GPU="$WORKERS_PER_GPU"
  N_WORKERS="${W7_WORKERS:-$(( NUM_GPUS * WORKERS_PER_GPU ))}"
  [ "$N_WORKERS" -lt 1 ] && N_WORKERS=1
  [ "$N_WORKERS" -gt 8 ] && N_WORKERS=8

  if [ "$W7_CANARY" -eq 1 ]; then
    # Canary mode: 1 shard (_a) per cell across all 9 Waves 1-6 conditioned cells
    JOBS_SPEC=(
      "w7_poet2_homolog_a"
      "w7_dayhoff_3b_homolog_a"
      "w7_poet2_struct_a"
      "w7_dplm2_invfold_a"
      "w7_esm3_a"
      "w7_protmamba_qlfix_a"
      "w7_esm_if1_a"
      "w7_saprot_a"
      "w7_proteinmpnn_a"
    )
  else
    # Longest-first interleaved queue across 28 shards (9 Waves 1-6 conditioned cells:
    # 4 shards for the 5 slow/1.4B+ cells, 2 shards for the 4 fast cells)
    JOBS_SPEC=(
      "w7_poet2_homolog_a"
      "w7_dayhoff_3b_homolog_a"
      "w7_poet2_struct_a"
      "w7_dplm2_invfold_a"
      "w7_esm3_a"
      "w7_poet2_homolog_b"
      "w7_dayhoff_3b_homolog_b"
      "w7_poet2_struct_b"
      "w7_dplm2_invfold_b"
      "w7_esm3_b"
      "w7_poet2_homolog_c"
      "w7_dayhoff_3b_homolog_c"
      "w7_poet2_struct_c"
      "w7_dplm2_invfold_c"
      "w7_esm3_c"
      "w7_poet2_homolog_d"
      "w7_dayhoff_3b_homolog_d"
      "w7_poet2_struct_d"
      "w7_dplm2_invfold_d"
      "w7_esm3_d"
      "w7_protmamba_qlfix_a"
      "w7_protmamba_qlfix_b"
      "w7_esm_if1_a"
      "w7_esm_if1_b"
      "w7_saprot_a"
      "w7_saprot_b"
      "w7_proteinmpnn_a"
      "w7_proteinmpnn_b"
    )
  fi

  QUEUE_DIR="$OUT_DIR/.queue"
  rm -rf "$QUEUE_DIR"
  mkdir -p "$QUEUE_DIR"
  printf '%s\n' "${JOBS_SPEC[@]}" > "$QUEUE_DIR/jobs.txt"
  echo "0" > "$QUEUE_DIR/cursor.txt"

  echo "=== [Wave 7] Starting dynamic queue (${#JOBS_SPEC[@]} shards / 9 cells, GPUs=$NUM_GPUS, min_vram=${MIN_GPU_MIB}MiB, workers=$N_WORKERS) at $(date -u +%FT%TZ) ==="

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
    local shard rc=0
    while shard="$(next_job)"; do
      echo "[Worker $wid GPU=$gpu_id] Starting $shard at $(date -u +%FT%TZ)"
      case "$shard" in
        w7_dayhoff_3b_homolog_*|w7_dplm2_invfold_*|w7_esm3_*)
          local job_ok=0
          (
            flock -x 8
            dispatch_shard "$shard"
          ) 8>"$QUEUE_DIR/heavy_gpu_${gpu_id}.lock" && job_ok=1 || job_ok=0
          if [ "$job_ok" -ne 1 ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR on heavy shard $shard" >&2
            rc=1
          fi
          ;;
        *)
          if ! dispatch_shard "$shard"; then
            echo "[Worker $wid GPU=$gpu_id] ERROR on shard $shard" >&2
            rc=1
          fi
          ;;
      esac
      echo "[Worker $wid GPU=$gpu_id] Finished $shard at $(date -u +%FT%TZ)"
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

  echo "=== [Wave 7] Generation workers finished (failed_workers=$FAIL_WORKERS) at $(date -u +%FT%TZ) ==="
  if [ "$FAIL_WORKERS" -gt 0 ]; then
    echo "[ERROR] $FAIL_WORKERS Wave 7 worker(s) failed; aborting before shard merge." >&2
    exit 1
  fi
fi

# Merge sharded FASTAs into 9 canonical `w7_<cell>.fasta` files (archiving raw shards non-destructively)
"$MAIN_PY" - "$OUT_DIR" "$ROUND2_DIR" <<'PY' || exit 1
from pathlib import Path
import re
import shutil
import sys

out_dir = Path(sys.argv[1])
round2_dir = Path(sys.argv[2])
sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

shard_archive = out_dir / ".shards"
shard_archive.mkdir(parents=True, exist_ok=True)
SHARD_GROUPS = [
    ("w7_proteinmpnn", "ProteinMPNN", ["w7_proteinmpnn_a.fasta", "w7_proteinmpnn_b.fasta"]),
    ("w7_saprot", "Saprot", ["w7_saprot_a.fasta", "w7_saprot_b.fasta"]),
    ("w7_esm_if1", "ESM-IF1", ["w7_esm_if1_a.fasta", "w7_esm_if1_b.fasta"]),
    ("w7_esm3", "ESM-3_Open", [f"w7_esm3_{s}.fasta" for s in ("a", "b", "c", "d")]),
    ("w7_dplm2_invfold", "DPLM2", [f"w7_dplm2_invfold_{s}.fasta" for s in ("a", "b", "c", "d")]),
    ("w7_poet2_struct", "PoET2", [f"w7_poet2_struct_{s}.fasta" for s in ("a", "b", "c", "d")]),
    ("w7_protmamba_qlfix", "ProtMamba", ["w7_protmamba_qlfix_a.fasta", "w7_protmamba_qlfix_b.fasta"]),
    ("w7_dayhoff_3b_homolog", "Dayhoff", [f"w7_dayhoff_3b_homolog_{s}.fasta" for s in ("a", "b", "c", "d")]),
    ("w7_poet2_homolog", "PoET2", [f"w7_poet2_homolog_{s}.fasta" for s in ("a", "b", "c", "d")]),
]

total_merged = 0
for cell_name, prefix, shard_names in SHARD_GROUPS:
    shard_paths = [out_dir / sn for sn in shard_names]
    merged_out = out_dir / f"{cell_name}.fasta"
    present_shards = [fp for fp in shard_paths if fp.exists()]
    if merged_out.exists() and merged_out.stat().st_size > 0 and not present_shards:
        cnt = sum(1 for _ in parse_fasta(merged_out))
        total_merged += cnt
        print(f"[Merge] Existing merged {merged_out.name} ({cnt:,} seqs) present; keeping.")
        continue
    seen = set()
    merged = []
    for fp in present_shards:
        for hdr, seq in parse_fasta(fp):
            if is_valid_synthetic_seq(seq) and seq not in seen:
                seen.add(seq)
                parts = hdr.split(maxsplit=1)
                meta = parts[1] if len(parts) > 1 else hdr
                meta = re.sub(r"\s+len=\d+\s*$", "", meta.strip())
                merged.append((meta, seq))
    if not merged:
        print(f"[Merge] NOTE: 0 sequences for {cell_name} (empty/skipped shards).")
        for fp in present_shards:
            shutil.move(str(fp), str(shard_archive / fp.name))
        continue
    with open(merged_out, "w", encoding="utf-8", newline="\n") as fh:
        for i, (meta, seq) in enumerate(merged, 1):
            fh.write(f">{prefix}_{i:05d} {meta} len={len(seq)}\n{seq}\n")
    total_merged += len(merged)
    print(f"[Merge] Wrote {len(merged):,} deduplicated valid sequences -> {merged_out}")
    for fp in present_shards:
        shutil.move(str(fp), str(shard_archive / fp.name))
if total_merged == 0:
    raise RuntimeError("0 total Wave-7 sequences merged across all 9 cells!")
PY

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
  echo "[ERROR] mmseqs binary not found; cannot run Wave 7 identity filtering" >&2
  exit 1
fi

BASE_NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_all_with_viral_ref.fasta}"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_all_with_viral_ref.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
NAT_12K_REF="${NAT_12K_REF:-$ROUND2_DIR/natural_strata_12k.fasta}"
NAT_AUX_V26_REF="${NAT_AUX_V26_REF:-$ROUND2_DIR/natural_aux_hardmine_v26.fasta}"
VIRAL_HOLDOUT_REF="${VIRAL_HOLDOUT_REF:-$ROUND2_DIR/.natural_build/sprot_viral_holdout_ref.fasta}"
W55_HOLDOUT_REF="${W55_HOLDOUT_REF:-$ROUND2_DIR/w55_holdout_clean_lt25.fasta}"

COMBINED_NAT_REF="$OUT_DIR/.combined_nat_ref.fa"
"$MAIN_PY" - "$BASE_NAT_REF" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W7_INPUTS" "$ROUND2_DIR" "$COMBINED_NAT_REF" <<'PY' || exit 1
import gzip
import json
from pathlib import Path
import sys

round2_dir = Path(sys.argv[6]).resolve()
sys.path.insert(0, str(round2_dir))
from common import parse_fasta

w7_inputs_dir = Path(sys.argv[5])
out_path = Path(sys.argv[7])

def iter_fasta_any(path: Path):
    if path.suffix == ".gz":
        hdr, chunks = None, []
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
w7_added = 0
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
    if w7_inputs_dir.is_dir():
        for jp in sorted(w7_inputs_dir.glob("*.json")):
            if jp.name.startswith("."):
                continue
            entries = json.loads(jp.read_text(encoding="utf-8"))
            if not isinstance(entries, list):
                continue
            for idx, e in enumerate(entries, 1):
                for h_i, hs in enumerate(e.get("homologs", []), 1):
                    s = str(hs).strip().upper()
                    if s and s not in seen:
                        seen.add(s)
                        written += 1
                        w7_added += 1
                        out.write(f">w7p_{jp.stem}_{idx}_{h_i}\n{s}\n")
                for k in ("nat_seq", "native_seq"):
                    ns = str(e.get(k) or "").strip().upper()
                    if ns and ns not in seen:
                        seen.add(ns)
                        written += 1
                        w7_added += 1
                        out.write(f">w7p_{jp.stem}_{idx}_{k}\n{ns}\n")
        for fp_sib in sorted(list(w7_inputs_dir.glob("*.fasta")) + list(w7_inputs_dir.glob("*.fasta.gz"))):
            if fp_sib.name.startswith("."):
                continue
            for hdr, seq in iter_fasta_any(fp_sib):
                if seq and seq not in seen:
                    seen.add(seq)
                    written += 1
                    w7_added += 1
                    out.write(f">{hdr}\n{seq}\n")
print(f"[W7-NatRef] Built combined reference ({written:,} unique seqs, +{w7_added:,} W7 prompts/siblings) -> {out_path}")
PY

MMSEQS_THREADS="${MMSEQS_THREADS:-12}"

echo "=== [Wave 7 Eval 1/3] Running MMseqs2 identity_filter.py (<0.90 near-natural) ==="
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

STAGE_NAT90_DIR="$OUT_DIR/.stage_near_nat90"
rm -rf "$STAGE_NAT90_DIR"
mkdir -p "$STAGE_NAT90_DIR"

echo "=== [Wave 7 Eval 2/3] Filtering near-natural sequences (<0.90) -> $STAGE_NAT90_DIR ==="
"$MAIN_PY" -u "$ROUND2_DIR/filter_identity.py" \
  --syn-dir "$OUT_DIR" \
  --flagged "$OUT_DIR/identity_filter_report.txt.flagged.tsv" \
  --out-dir "$STAGE_NAT90_DIR" \
  --max-near-nat-id 0.90 > "$FILT_DIR/_filter_near_nat90.log" 2>&1 || {
    rm -rf "$STAGE_NAT90_DIR"
    rm -f "$COMBINED_NAT_REF"
    echo "[ERROR] filter_identity.py failed; see $FILT_DIR/_filter_near_nat90.log" >&2
    exit 1
  }

echo "=== [Wave 7 Eval 3/3] Enforcing <0.90 chimeric/subdomain guard, <0.25 eval-leakage guard, dedup, and authoritative pair confirmation -> $FILT_DIR ==="
"$MAIN_PY" - "$STAGE_NAT90_DIR" "$FILT_DIR" "$OUT_DIR" "$ROUND2_DIR" "$BASE_DIR" "$MMSEQS_BIN" "$MMSEQS_THREADS" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W55_HOLDOUT_REF" "$COMBINED_NAT_REF" <<'PY' || { rm -rf "$STAGE_NAT90_DIR"; rm -f "$COMBINED_NAT_REF"; exit 1; }
from __future__ import annotations

import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

stage_dir = Path(sys.argv[1]).resolve()
filt_dir = Path(sys.argv[2]).resolve()
raw_out_dir = Path(sys.argv[3]).resolve()
round2_dir = Path(sys.argv[4]).resolve()
base_dir = Path(sys.argv[5]).resolve()
mmseqs_bin = sys.argv[6]
threads = int(sys.argv[7])
nat_12k_path = Path(sys.argv[8]).resolve()
nat_aux_v26_path = Path(sys.argv[9]).resolve()
viral_holdout_path = Path(sys.argv[10]).resolve()
w55_holdout_path = Path(sys.argv[11]).resolve()
combined_nat_ref_path = Path(sys.argv[12]).resolve()

sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

def seq_sha256(s: str) -> str:
    return hashlib.sha256(s.strip().upper().encode("utf-8")).hexdigest()

CELL_CANON_MAP = {
    "w7_proteinmpnn": ("ProteinMPNN", "structure", "pdb"),
    "w7_saprot": ("Saprot", "structure", "pdb"),
    "w7_esm_if1": ("ESM-IF1", "structure", "pdb"),
    "w7_esm3": ("ESM-3_Open", "structure", "pdb"),
    "w7_dplm2_invfold": ("dplm2_650m_invfold", "structure", "pdb"),
    "w7_poet2_struct": ("poet2_struct", "structure", "pdb"),
    "w7_protmamba_qlfix": ("protmamba_qlfix", "homolog", "ctx"),
    "w7_dayhoff_3b_homolog": ("dayhoff_3b_homolog", "homolog", "ctx"),
    "w7_poet2_homolog": ("poet2_homolog", "homolog", "ctx"),
}

aux_map: Dict[str, Tuple[str, str, str, str]] = {}
for hdr, seq in parse_fasta(nat_aux_v26_path):
    su = seq.strip().upper()
    aid = hdr.split()[0]
    m_st = re.search(r"(?:^|\s)stratum=(\S+)", hdr)
    m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
    aux_map[aid] = (su, seq_sha256(su), m_st.group(1) if m_st else "Unknown", m_acc.group(1) if m_acc else aid)

exact_forb: Set[str] = set()
partb_holdout_seqs: List[Tuple[str, str]] = []
seen_pb: Set[str] = set()

for lbl, fp in (("nat12k", nat_12k_path), ("viral", viral_holdout_path), ("w55h", w55_holdout_path)):
    if not fp.is_file():
        raise FileNotFoundError(f"Required holdout reference missing: {fp}")
    for _, s in parse_fasta(fp):
        su = s.strip().upper()
        if su:
            exact_forb.add(su)

for _, s in parse_fasta(nat_aux_v26_path):
    exact_forb.add(s.strip().upper())

# Active Part-B benchmark synthetics only (exclude legacy Round-1 `sequences/` from Part-B eval surface,
# while still keeping Round-1 in exact_forb; include active pilot `pg2_fulldist.fasta`).
partb_dirs = ("sequences_round2", "sequences_wave3", "sequences_wave4_filtered", "sequences_wave5_filtered")
legacy_exact_dirs = ("sequences",)
train_dirs = ("sequences_wave55_filtered", "sequences_wave6_filtered")
for root_c in (base_dir, round2_dir.parent):
    for dname in partb_dirs:
        sd = root_c / dname
        if sd.is_dir():
            for fp in sorted(sd.glob("*.fasta")):
                for i, (_, s) in enumerate(parse_fasta(fp), 1):
                    su = s.strip().upper()
                    if su:
                        exact_forb.add(su)
                        if su not in seen_pb:
                            seen_pb.add(su)
                            partb_holdout_seqs.append((f"pb_{fp.stem}_{i}", su))
    pg2_pilot = root_c / "round2" / "sequences_pilot" / "pg2_fulldist.fasta"
    if pg2_pilot.is_file():
        for i, (_, s) in enumerate(parse_fasta(pg2_pilot), 1):
            su = s.strip().upper()
            if su:
                exact_forb.add(su)
                if su not in seen_pb:
                    seen_pb.add(su)
                    partb_holdout_seqs.append((f"pb_pg2_fulldist_{i}", su))
    for dname in legacy_exact_dirs + train_dirs:
        sd = root_c / dname
        if sd.is_dir():
            for fp in sorted(sd.glob("*.fasta")):
                for _, s in parse_fasta(fp):
                    exact_forb.add(s.strip().upper())

records: List[Tuple[str, str, str, str, str]] = []
raw_counts: Counter[str] = Counter()
seen_w7: Set[str] = set()
q_counter = 0

for fp in sorted(stage_dir.glob("w7_*.fasta")):
    w7_cell = fp.stem
    if w7_cell not in CELL_CANON_MAP:
        continue
    recs = parse_fasta(fp)
    raw_counts[w7_cell] = len(recs)
    for hdr, raw_seq in recs:
        seq = raw_seq.strip().upper()
        if not is_valid_synthetic_seq(seq) or seq in exact_forb or seq in seen_w7:
            continue
        m_aid = re.search(r"(?:^|\s)aux_id=(\S+)", hdr)
        if not m_aid or m_aid.group(1) not in aux_map:
            continue
        seen_w7.add(seq)
        q_counter += 1
        records.append((f"w7q_{q_counter}", w7_cell, m_aid.group(1), hdr, seq))

print(f"[W7Filter] Loaded {len(records):,} unique valid <0.90-nat candidates across {len(raw_counts)} cells.")
if not records:
    raise RuntimeError("0 Wave-7 candidates survived initial quality/exact-dedup gate.")

tmp_root = Path(tempfile.mkdtemp(prefix="w7_postfilt_"))
try:
    q_fa = tmp_root / "w7_q.fa"
    z_q = 0
    with open(q_fa, "w", encoding="utf-8") as qfh:
        for qid, _, _, _, seq in records:
            z_q += len(seq)
            qfh.write(f">{qid}\n{seq}\n")

    # Chimeric subdomain + high-sensitivity >=90%-ID guard against combined natural/prompt DB:
    # Catches longer AR synthetics embedding >=80% of a shorter natural/excised domain at >=90% ID
    # (tcov >= 0.80, where identity_filter.py's qcov >= 0.80 scores 0.0) as well as >300-member families.
    nat90_sub_tsv = tmp_root / "nat90_sub.tsv"
    subprocess.run(
        [
            mmseqs_bin, "easy-search", str(q_fa), str(combined_nat_ref_path),
            str(nat90_sub_tsv), str(tmp_root / "scr_nat90_sub"),
            "-s", "7.5", "-e", "1e-3", "--min-seq-id", "0.90", "--max-seqs", "1000",
            "--format-output", "query,target,fident,qcov,tcov",
            "--threads", str(threads), "-v", "0",
        ],
        check=True,
    )
    flagged_nat90_sub: Set[str] = set()
    if nat90_sub_tsv.is_file():
        with open(nat90_sub_tsv, "r", encoding="utf-8") as nsfh:
            for line in nsfh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 5:
                    fid = float(parts[2])
                    if fid > 1.0:
                        fid /= 100.0
                    qcov, tcov = float(parts[3]), float(parts[4])
                    if fid >= 0.90 and (qcov >= 0.80 or tcov >= 0.80):
                        flagged_nat90_sub.add(parts[0])
    print(
        f"  [Subdomain/HighSens >=90%-ID Guard] Dropped {len(flagged_nat90_sub):,} Wave-7 seqs "
        f"with >=90%-ID over >=80% qcov/tcov (-s 7.5, --max-seqs 1000)."
    )
    if flagged_nat90_sub:
        records = [r for r in records if r[0] not in flagged_nat90_sub]
        if not records:
            raise RuntimeError("0 Wave-7 sequences survived >=90%-ID subdomain/high-sens guard.")
        z_q = 0
        with open(q_fa, "w", encoding="utf-8") as qfh:
            for qid, _, _, _, seq in records:
                z_q += len(seq)
                qfh.write(f">{qid}\n{seq}\n")

    def _fasta_res_total(fp_c: Path) -> int:
        tot = 0
        with open(fp_c, "r", encoding="utf-8", errors="ignore") as fhc:
            for ln in fhc:
                if ln and ln[0] != ">":
                    tot += len(ln.strip())
        return max(1, tot)

    eval_surfaces: List[Tuple[str, Path]] = [
        ("nat12k", nat_12k_path),
        ("viral", viral_holdout_path),
        ("w55h", w55_holdout_path),
    ]
    if partb_holdout_seqs:
        pb_fa = tmp_root / "partb_holdout.fa"
        with open(pb_fa, "w", encoding="utf-8") as pbfh:
            for h, s in partb_holdout_seqs:
                pbfh.write(f">{h}\n{s}\n")
        eval_surfaces.append(("partb", pb_fa))

    # Screen each holdout surface individually (preventing concatenated-DB Z dilution) with
    # batch-invariant reverse E-value scaling (1e-2 * z_q / z_surface).
    # Keep strict 0-cov on primary holdouts (nat12k, viral, w55h) for 100% v2.7/v3 zero-leakage parity,
    # and apply reciprocal cov80 (`min(qcov, tcov) >= 0.80`, matching `w55_holdout_clean_lt25`) on
    # synthetic-vs-synthetic `partb` so unrelated inverse-folding models sharing short local motifs
    # on longer proteins aren't falsely culled.
    nat_eval_min_cov = float(os.environ.get("W7_EVAL_NAT_MIN_COV", "0.0"))
    partb_eval_min_cov = float(os.environ.get("W7_EVAL_PARTB_MIN_COV", "0.80"))
    flagged_eval25: Set[str] = set()
    flagged_by_surf: Dict[str, Set[str]] = defaultdict(set)
    for surf_lbl, surf_fa in eval_surfaces:
        surf_min_cov = partb_eval_min_cov if surf_lbl == "partb" else nat_eval_min_cov
        z_surf = _fasta_res_total(surf_fa)
        rev_eval_thr = 1e-2 * (float(max(1, z_q)) / float(max(1, z_surf)))
        for direction, qa, ta, q_col, ev_thr in (
            ("fwd", q_fa, surf_fa, 0, "1e-2"),
            ("rev", surf_fa, q_fa, 1, f"{rev_eval_thr:.6g}"),
        ):
            out_tsv = tmp_root / f"eval25_{surf_lbl}_{direction}.tsv"
            scr = tmp_root / f"scr_eval25_{surf_lbl}_{direction}"
            cmd_eval = [
                mmseqs_bin, "easy-search", str(qa), str(ta), str(out_tsv), str(scr),
                "-s", "7.5", "-e", ev_thr, "--min-seq-id", "0.25", "--max-seqs", "5000",
                "--format-output", "query,target,fident,qcov,tcov", "--threads", str(threads), "-v", "0",
            ]
            if surf_min_cov > 0.0:
                cmd_eval.extend(["-c", f"{surf_min_cov:.3f}", "--cov-mode", "0"])
            subprocess.run(cmd_eval, check=True)
            if out_tsv.is_file():
                with open(out_tsv, "r", encoding="utf-8") as rfh:
                    for line in rfh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) >= 5:
                            fid = float(parts[2])
                            if fid > 1.0:
                                fid /= 100.0
                            qc, tc = float(parts[3]), float(parts[4])
                            if fid >= 0.25 and (surf_min_cov <= 0.0 or min(qc, tc) >= surf_min_cov):
                                flagged_eval25.add(parts[q_col])
                                flagged_by_surf[surf_lbl].add(parts[q_col])
    surf_breakdown = ", ".join(f"{k}={len(flagged_by_surf[k])}" for k, _ in eval_surfaces)
    print(
        f"  [Eval <25%-ID Guard] Dropped {len(flagged_eval25):,} Wave-7 seqs "
        f"(nat_min_cov={nat_eval_min_cov:.2f}, partb_min_cov={partb_eval_min_cov:.2f}; {surf_breakdown})."
    )

    surv_eval = [r for r in records if r[0] not in flagged_eval25]
    if not surv_eval:
        raise RuntimeError("0 Wave-7 sequences survived <25%-ID eval guard.")

    surv_fa = tmp_root / "w7_surv_eval.fa"
    with open(surv_fa, "w", encoding="utf-8") as sfh:
        for qid, _, _, _, seq in surv_eval:
            sfh.write(f">{qid}\n{seq}\n")
    clu_pref = tmp_root / "w7_clu90"
    subprocess.run(
        [
            mmseqs_bin, "easy-cluster", str(surv_fa), str(clu_pref), str(tmp_root / "scr_clu90"),
            "--min-seq-id", "0.90", "-c", "0.80", "--cov-mode", "0",
            "--threads", str(threads), "-v", "0",
        ],
        check=True,
    )
    rep_qids: Set[str] = set()
    with open(f"{clu_pref}_cluster.tsv", "r", encoding="utf-8") as cfh:
        for line in cfh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                rep_qids.add(parts[0])
    surv_dedup = [r for r in surv_eval if r[0] in rep_qids]
    print(f"  [Internal <90% Dedup] {len(surv_eval):,} -> {len(surv_dedup):,} cluster reps.")

    dedup_fa = tmp_root / "w7_dedup.fa"
    with open(dedup_fa, "w", encoding="utf-8") as dfh:
        for qid, _, _, _, seq in surv_dedup:
            dfh.write(f">{qid}\n{seq}\n")
    used_aids = sorted({r[2] for r in surv_dedup})
    target_nat_fa = tmp_root / "target_aux.fa"
    with open(target_nat_fa, "w", encoding="utf-8") as nfh:
        for aid in used_aids:
            nfh.write(f">{aid}\n{aux_map[aid][0]}\n")

    pair_tsv = tmp_root / "pair_confirm.tsv"
    subprocess.run(
        [
            mmseqs_bin, "easy-search", str(dedup_fa), str(target_nat_fa), str(pair_tsv), str(tmp_root / "scr_pair"),
            "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.20", "--max-seqs", "5000",
            "--format-output", "query,target,fident,qcov,tcov", "--threads", str(threads), "-v", "0",
        ],
        check=True,
    )
    mm_pair_hit: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    if pair_tsv.is_file():
        with open(pair_tsv, "r", encoding="utf-8") as pfh:
            for line in pfh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                qid, aid = parts[0], parts[1]
                fid, qcov, tcov = float(parts[2]), float(parts[3]), float(parts[4])
                if fid > 1.0:
                    fid /= 100.0
                prev = mm_pair_hit.get((qid, aid))
                if prev is None or fid > prev[0]:
                    mm_pair_hit[(qid, aid)] = (fid, qcov, tcov)

    confirmed_by_cell: Dict[str, List[Tuple[str, str, str, float]]] = defaultdict(list)
    drift_by_cell: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    confirmed_by_stratum: Counter[str] = Counter()

    for qid, w7_cell, aid, hdr, seq in surv_dedup:
        canon_cell, cond_kind, _ = CELL_CANON_MAP[w7_cell]
        nat_seq, _, nat_st, _ = aux_map[aid]
        mm_hit = mm_pair_hit.get((qid, aid))
        if cond_kind == "structure":
            # Match build_matched_family_negatives_v27.py: exact backbone length L & rec < 0.90
            # (no artificial >=0.20 floor, preserving natural low-recovery SaProt / PoET-2 struct tails)
            if len(seq) == len(nat_seq):
                bb_rec = sum(a == b for a, b in zip(seq, nat_seq)) / len(nat_seq)
                eff_fid = max(bb_rec, mm_hit[0] if mm_hit else 0.0)
                if 0.0 <= bb_rec < 0.90:
                    confirmed_by_cell[w7_cell].append((aid, hdr, seq, eff_fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w7_cell].append((hdr, seq))
        else:
            if mm_hit is not None:
                fid, qcov, tcov = mm_hit
                if 0.25 <= fid < 0.90 and min(qcov, tcov) >= 0.50:
                    confirmed_by_cell[w7_cell].append((aid, hdr, seq, fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w7_cell].append((hdr, seq))

    filt_dir.mkdir(parents=True, exist_ok=True)
    drift_dir = raw_out_dir / "unmatched_drift"
    drift_dir.mkdir(parents=True, exist_ok=True)

    nat_sha_counts: Counter[str] = Counter()
    for w7_cell, rows_c in confirmed_by_cell.items():
        for aid, _, _, _ in rows_c:
            nat_sha_counts[aux_map[aid][1]] += 1

    pair_cols = [
        "wave", "cell", "conditioning", "syn_fasta", "syn_idx", "syn_header",
        "syn_seq_sha256", "syn_len", "template_kind", "template_id",
        "is_w55_holdout", "is_train_excluded", "hits_syn_nat12k_ge25", "max_id_syn_nat12k",
        "nat_id", "nat_source", "nat_stratum", "nat_seq_sha256", "nat_len", "syn_nat_fident",
        "hits_nat12k_ge25", "max_id_nat12k", "hit_nat12k_id", "hits_viral_ge25",
        "hits_w55_holdout_ge25", "in_aux26_ge25", "max_id_aux26", "clean_all_folds_pair",
        "n_train_syns_sharing_nat", "recommended_syn_weight",
    ]
    pairs_out_tsv = filt_dir / "w7_matched_pairs.tsv"
    summary_lines = [
        f"{'Cell':<26} | {'Staged90':>8} | {'Confirmed':>9} | {'Drift':>6}",
        "-" * 58,
    ]
    total_confirmed = 0
    total_drift = 0
    with open(pairs_out_tsv, "w", encoding="utf-8", newline="\n") as tfh:
        tw = csv.DictWriter(tfh, fieldnames=pair_cols, delimiter="\t", lineterminator="\n")
        tw.writeheader()
        for w7_cell in sorted(CELL_CANON_MAP.keys()):
            canon_cell, cond_kind, tmpl_kind = CELL_CANON_MAP[w7_cell]
            c_rows = confirmed_by_cell.get(w7_cell, [])
            d_rows = drift_by_cell.get(w7_cell, [])
            out_fa = filt_dir / f"{w7_cell}.fasta"
            with open(out_fa, "w", encoding="utf-8", newline="\n") as ofh:
                for syn_idx, (aid, hdr, seq, fid) in enumerate(c_rows):
                    ofh.write(f">{hdr}\n{seq}\n")
                    nat_seq, nat_sha, nat_st, nat_acc = aux_map[aid]
                    k_sh = nat_sha_counts[nat_sha]
                    tw.writerow({
                        "wave": "wave7",
                        "cell": canon_cell,
                        "conditioning": cond_kind,
                        "syn_fasta": f"{filt_dir.name}/{w7_cell}.fasta",
                        "syn_idx": syn_idx,
                        "syn_header": hdr,
                        "syn_seq_sha256": seq_sha256(seq),
                        "syn_len": len(seq),
                        "template_kind": tmpl_kind,
                        "template_id": nat_acc if cond_kind == "structure" else aid,
                        "is_w55_holdout": 0,
                        "is_train_excluded": 0,
                        "hits_syn_nat12k_ge25": 0,
                        "max_id_syn_nat12k": "0.0000",
                        "nat_id": aid,
                        "nat_source": "aux_v26",
                        "nat_stratum": nat_st,
                        "nat_seq_sha256": nat_sha,
                        "nat_len": len(nat_seq),
                        "syn_nat_fident": f"{fid:.4f}",
                        "hits_nat12k_ge25": 0,
                        "max_id_nat12k": "0.0000",
                        "hit_nat12k_id": "",
                        "hits_viral_ge25": 0,
                        "hits_w55_holdout_ge25": 0,
                        "in_aux26_ge25": 1,
                        "max_id_aux26": "1.0000",
                        "clean_all_folds_pair": 1,
                        "n_train_syns_sharing_nat": k_sh,
                        "recommended_syn_weight": f"{1.0 / max(1, k_sh):.6f}",
                    })
            if d_rows:
                with open(drift_dir / f"{w7_cell}_drift.fasta", "w", encoding="utf-8", newline="\n") as dfh:
                    for hdr, seq in d_rows:
                        dfh.write(f">{hdr}\n{seq}\n")
            total_confirmed += len(c_rows)
            total_drift += len(d_rows)
            summary_lines.append(
                f"{w7_cell:<26} | {raw_counts.get(w7_cell, 0):>8} | {len(c_rows):>9} | {len(d_rows):>6}"
            )

    summary_lines.append("-" * 58)
    summary_lines.append(f"{'TOTAL':<26} | {sum(raw_counts.values()):>8} | {total_confirmed:>9} | {total_drift:>6}")
    summary_lines.append("")
    summary_lines.append("Confirmed 1:1 Matched-Family Pairs by Stratum:")
    for st in ("DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains", "Pre2021_InDist"):
        summary_lines.append(f"  {st:<26}: {confirmed_by_stratum.get(st, 0):>6,d}")
    summary_txt = "\n".join(summary_lines) + "\n"
    print("\n" + summary_txt)
    (filt_dir / "wave7_filter_summary.txt").write_text(summary_txt, encoding="utf-8")
    if total_confirmed == 0:
        raise RuntimeError("0 confirmed Wave-7 matched-family pairs produced!")
finally:
    shutil.rmtree(tmp_root, ignore_errors=True)
PY
rm -rf "$STAGE_NAT90_DIR"
rm -f "$COMBINED_NAT_REF"

echo "=== WAVE 7 MATCHED-NATURAL GENERATION & VERIFICATION COMPLETE AT $(date -u +%FT%TZ) ==="
touch "$FILT_DIR/_ALL_DONE"
