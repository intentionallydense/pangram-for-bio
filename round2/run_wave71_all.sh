#!/usr/bin/env bash
# Wave 7.1 Backfill Driver: ESMFold+AFDB Structure De-Bias (6 cells), Long n_ctx>=2 ProtMamba (1 cell),
# and 10 Non-W7 Starved/Hard Cells (17 canonical cells / 31 shards total) + Strict <0.90 Near-Natural,
# <0.25 Eval-Leakage, Dedup, and Authoritative Pair Confirmation.
#
# Self-contained (leaves all Waves 1-7 scripts and FASTAs completely untouched):
#   Phase 0: Unpacks `w71_afdb_pdbs.tar.gz` into `$W71_INPUTS/`, runs `esmfold_and_allocate_w71.py`
#            across all visible GPUs to fold `esmfold_candidates_w71.json` and allocate merged
#            AFDB + ESMFold structures across the 6 structure cells (0.28/0.24/0.18/0.12/0.10/0.08),
#            and builds per-shard fresh Q(L) manifests for DPLM-2 unconditional jobs.
#   Phase 1: Runs a dynamic multi-GPU work queue (longest-first, VRAM-locked for heavy models)
#            across all 17 cells (31 shards in production, 17 shards in `W71_CANARY=1`):
#            - 6 structure cells (10 shards): w71_poet2_struct, w71_esm_if1, w71_dplm2_invfold,
#              w71_esm3, w71_saprot, w71_proteinmpnn
#            - 1 long homolog cell (2 shards): w71_protmamba_qlfix (`--protmamba-max-new-tokens 600`)
#            - 10 non-W7 starved/hard cells (19 shards): w71_dplm2_650m_uncond,
#              w71_dplm2_650m_uncond_soft, w71_progen2_xlarge_base, w71_rita_xl_base,
#              w71_rita_m_base, w71_progen3_762m_uncond, w71_poet2_uncond,
#              w71_dayhoff_170m_uncond, w71_zymctrl_base, w71_zymctrl_fulldist
#   Phase 2: Merges shards into 17 canonical `sequences_wave71/w71_<cell>.fasta` files, runs
#            `identity_filter.py` + `filter_identity.py` (`<0.90` near-nat vs Swiss-Prot + nat12k +
#            aux_v26 + viral + all W7.1 prompts/siblings), `<0.90` subdomain/high-sens guard (-s 7.5),
#            strict `<25%-ID` eval guard on the 7 matched-family cells (0-cov vs nat12k/viral/w55h,
#            cov80 vs Part-B — Wave 7 parity), `<0.90` (-c 0.80) holdout dedup vs Part-B + w55h on
#            the 10 starved/hard non-W7 cells (Wave 6 parity; `<25%-ID` masking stays non-destructive
#            at training time), exact cross-wave dedup (Waves 1-7 + naturals), `<0.90` (-c 0.80)
#            internal dedup, and authoritative pair confirmation for the 7 matched cells ->
#            `sequences_wave71_filtered/w71_<cell>.fasta` (17 cells) + `w71_matched_pairs.tsv` +
#            `wave71_filter_summary.txt` + `_ALL_DONE`.
#
# Modes:
#   bash round2/run_wave71_all.sh               # full Phase 0 + Phase 1 + Phase 2
#   bash round2/run_wave71_all.sh --filter-only # Phase 2 merge + filtering + pair verification only
#   W71_CANARY=1 bash round2/run_wave71_all.sh  # fast end-to-end 17-cell canary in isolated canary dirs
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
export PY_GPT="${PY_GPT:-$MAIN_PY}"
export PY_POET2="${PY_POET2:-$ENV_ROOT/poet2_env/bin/python}"
export PY_DAYHOFF="${PY_DAYHOFF:-$ENV_ROOT/dayhoff_env/bin/python}"
export PY_PROGEN3="${PY_PROGEN3:-$ENV_ROOT/progen3_env/bin/python}"
export PY_ESM3="${PY_ESM3:-$ENV_ROOT/esm3_env/bin/python}"

W71_CANARY="${W71_CANARY:-0}"
if [ "$W71_CANARY" -eq 1 ]; then
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave71_canary}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave71_canary_filtered}"
else
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave71}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave71_filtered}"
fi

export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
[ -f "$MANIFEST" ] || MANIFEST="$ROUND2_DIR/inputs_cache/manifest.json"
export W71_INPUTS="${W71_INPUTS:-$BASE_DIR/inputs_round2/wave71}"
[ -d "$W71_INPUTS" ] || W71_INPUTS="$ROUND2_DIR/inputs_cache/wave71"

if [ "$W71_CANARY" -eq 1 ]; then
  STRUCT_INPUTS_DIR="$OUT_DIR/.struct_inputs"
else
  STRUCT_INPUTS_DIR="$W71_INPUTS"
fi

DPLM_SRC="${DPLM_SRC:-$REPO_ROOT/dplm/src}"
[ -d "$DPLM_SRC" ] || DPLM_SRC="$ROUND2_DIR/repos_cache/dplm/src"
MPNN_REPO="${MPNN_REPO:-$REPO_ROOT/ProteinMPNN}"
POET2_REPO="${POET2_REPO:-$REPO_ROOT/PoET-2}"
POET2_CKPT="${POET2_CKPT:-$INPUT_ROOT/poet2/poet-2.ckpt}"
PROTMAMBA_WEIGHTS="${PROTMAMBA_WEIGHTS:-$BASE_DIR/inputs_round2/protmamba_pytorch_model.bin}"
[ -f "$PROTMAMBA_WEIGHTS" ] || PROTMAMBA_WEIGHTS="$ROUND2_DIR/inputs_cache/protmamba_pytorch_model.bin"
FOLDSEEK_BIN="${FOLDSEEK_BIN:-$(command -v foldseek || echo /usr/local/bin/foldseek)}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ESMFOLD_SCRIPT="$ROUND2_DIR/esmfold_and_allocate_w71.py"
MATCHED_SCRIPT="$ROUND2_DIR/gen_matched_nat_w7.py"
AR_SCRIPT="$ROUND2_DIR/gen_ar_models.py"
DIFF_SCRIPT="$ROUND2_DIR/gen_diffusion_models.py"
WAVE4_SCRIPT="$ROUND2_DIR/gen_wave4_models.py"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$OUT_DIR/.shards" "$OUT_DIR/.manifests" "$STRUCT_INPUTS_DIR" "$FILT_DIR"

ATTEMPTS="${ATTEMPTS:-3}"
BACKOFF="${BACKOFF:-60}"
W71_LIMIT="${W71_LIMIT:-0}"
W71_UNCOND_CANARY_N="${W71_UNCOND_CANARY_N:-16}"
W71_ESMFOLD_CANARY_LIMIT="${W71_ESMFOLD_CANARY_LIMIT:-24}"
W71_AFDB_CANARY_LIMIT="${W71_AFDB_CANARY_LIMIT:-48}"
if [ "$W71_CANARY" -eq 1 ] && [ "$W71_LIMIT" -le 0 ]; then
  W71_LIMIT=12
fi
W71_STRATIFIED_LIMIT="${W71_STRATIFIED_LIMIT:-$W71_CANARY}"

# ---------------------------------------------------------------------------
# Phase 0: Unpack AFDB PDBs + ESMFold GPU folding + 6-cell weighted allocation
#          + per-shard DPLM-2 Q(L) manifest prep
# ---------------------------------------------------------------------------
if [ "$MODE" != "--filter-only" ]; then
  if [ -f "$W71_INPUTS/w71_afdb_pdbs.tar.gz" ]; then
    if [ ! -f "$W71_INPUTS/.afdb_pdbs_unpacked_stamp" ] || [ "$W71_INPUTS/w71_afdb_pdbs.tar.gz" -nt "$W71_INPUTS/.afdb_pdbs_unpacked_stamp" ]; then
      echo "=== [Wave 7.1 Phase 0] Unpacking $W71_INPUTS/w71_afdb_pdbs.tar.gz -> $W71_INPUTS/ ==="
      tar -xzf "$W71_INPUTS/w71_afdb_pdbs.tar.gz" -C "$W71_INPUTS"
      touch "$W71_INPUTS/.afdb_pdbs_unpacked_stamp"
    fi
  fi

  ALLOC_DONE_MARKER="$STRUCT_INPUTS_DIR/_ESMFOLD_ALLOC_DONE"
  NEED_PHASE0=0
  if [ ! -f "$ALLOC_DONE_MARKER" ]; then
    NEED_PHASE0=1
  else
    for _sj in \
      struct_poet2_struct_w71_a.json struct_poet2_struct_w71_b.json \
      struct_esm_if1_w71_a.json struct_esm_if1_w71_b.json \
      struct_dplm2_invfold_w71_a.json struct_dplm2_invfold_w71_b.json \
      struct_esm3_w71_a.json struct_esm3_w71_b.json \
      struct_saprot_w71_a.json struct_proteinmpnn_w71_a.json; do
      if [ ! -s "$STRUCT_INPUTS_DIR/$_sj" ]; then
        NEED_PHASE0=1
        break
      fi
    done
  fi

  if [ "$NEED_PHASE0" -eq 1 ]; then
    echo "=== [Wave 7.1 Phase 0] Running esmfold_and_allocate_w71.py across all visible GPUs at $(date -u +%FT%TZ) ==="
    ESMFOLD_EXTRA=()
    if [ "${W71_SKIP_ESMFOLD:-0}" -eq 1 ]; then
      ESMFOLD_EXTRA+=(--skip-esmfold)
    fi
    if [ "$W71_CANARY" -eq 1 ]; then
      ESMFOLD_EXTRA+=(--limit "$W71_ESMFOLD_CANARY_LIMIT" --afdb-limit "$W71_AFDB_CANARY_LIMIT" --stratified-limit)
    fi
    "$PY_DPLM2" -u "$ESMFOLD_SCRIPT" \
      --inputs-dir "$W71_INPUTS" \
      --out-dir "$STRUCT_INPUTS_DIR" \
      "${ESMFOLD_EXTRA[@]}" 2>&1 | tee "$OUT_DIR/logs/_phase0_esmfold_alloc.log"
    rc_p0=${PIPESTATUS[0]}
    if [ "$rc_p0" -ne 0 ]; then
      echo "[ERROR] Phase 0 esmfold_and_allocate_w71.py failed (rc=$rc_p0)" >&2
      exit "$rc_p0"
    fi
    touch "$ALLOC_DONE_MARKER"
  else
    echo "=== [Wave 7.1 Phase 0] Reusing existing ESMFold + 6-cell allocation ($ALLOC_DONE_MARKER) ==="
  fi

  # Build per-shard fresh Q(L) manifests for DPLM-2 unconditional shards + disjoint fresh-EC manifests for ZymCTRL shards
  "$MAIN_PY" - "$MANIFEST" "$OUT_DIR/.manifests" "$ROUND2_DIR" "$W71_INPUTS" "$W71_CANARY" "$W71_UNCOND_CANARY_N" <<'PY' || exit 1
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
round2_dir = Path(sys.argv[3]).resolve()
w71_inputs = Path(sys.argv[4]).resolve()
is_canary = int(sys.argv[5]) == 1
canary_n = int(sys.argv[6])
sys.path.insert(0, str(round2_dir))
from common import pilot_seed_offset, resolve_input_path, sample_target_lengths

base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
pmf = {int(k): float(v) for k, v in base_manifest["q_length_pmf"].items()}
dplm2_seed_base = int(base_manifest.get("seeds", {}).get("DPLM-2", 202612))
ref_fa = resolve_input_path(
    base_manifest.get("ref_memorization_fasta"),
    str(manifest_path),
    ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
)
out_dir.mkdir(parents=True, exist_ok=True)

dplm2_jobs = [
    ("w71_dplm2_650m_uncond_a", canary_n if is_canary else 480),
    ("w71_dplm2_650m_uncond_b", canary_n if is_canary else 480),
    ("w71_dplm2_650m_uncond_soft_a", canary_n if is_canary else 460),
    ("w71_dplm2_650m_uncond_soft_b", canary_n if is_canary else 460),
]
for jtag, jn in dplm2_jobs:
    m_copy = dict(base_manifest)
    m_copy["seeds"] = dict(base_manifest.get("seeds", {}))
    m_copy["seeds"]["DPLM-2"] = dplm2_seed_base
    m_copy["target_lengths"] = dict(base_manifest.get("target_lengths", {}))
    jseed = dplm2_seed_base + pilot_seed_offset(jtag)
    m_copy["target_lengths"]["DPLM-2"] = sample_target_lengths(pmf, jn, seed=jseed + 31)
    if ref_fa is not None and Path(ref_fa).exists():
        m_copy["ref_memorization_fasta"] = str(Path(ref_fa).resolve())
    dest = out_dir / f"{jtag}.json"
    dest.write_text(json.dumps(m_copy), encoding="utf-8")
    print(f"[Manifest] Prepared {dest.name}: N={jn} fresh Q(L) lengths (seed={jseed + 31})")

# Partition 3,459 fresh ExPASy 4-digit ECs (disjoint from Waves 1-6) across the 4 ZymCTRL shards
# with Q(L)-aware length balancing: keep 100% of scarce <350 aa ECs (~369/shard) and deterministically
# downsample abundant >=350 aa ECs (~260/shard, stratified across 350-500 aa) so every shard (~629 ECs,
# ~570 accepted ECs at ~91% EOS yield > 475 target) samples 100% of its short/mid ECs instead of
# hitting ec_goal=665 early and randomly discarding ~23% of <300 aa ECs.
fresh_ecs_path = w71_inputs / "zymctrl_fresh_ecs_w71.json"
if fresh_ecs_path.is_file():
    fresh_ecs = json.loads(fresh_ecs_path.read_text(encoding="utf-8"))
else:
    fresh_ecs = list(base_manifest.get("zymctrl_ecs", []))
fresh_ecs.sort(key=lambda e: (int(e.get("median_len", 250)), str(e.get("ec", ""))))
zym_tags = [
    "w71_zymctrl_base_a",
    "w71_zymctrl_base_b",
    "w71_zymctrl_fulldist_a",
    "w71_zymctrl_fulldist_b",
]
long_ec_cap_per_shard = 260
for s_i, ztag in enumerate(zym_tags):
    raw_shard_ecs = [e for i, e in enumerate(fresh_ecs) if (i % len(zym_tags)) == s_i]
    short_mid_ecs = [e for e in raw_shard_ecs if int(e.get("median_len", 250)) < 350]
    long_ecs = [e for e in raw_shard_ecs if int(e.get("median_len", 250)) >= 350]
    if len(long_ecs) > long_ec_cap_per_shard:
        # Length-stratified uniform subsampling across 350-500 aa (long_ecs is already sorted by median_len)
        n_l = len(long_ecs)
        k_l = long_ec_cap_per_shard
        long_ecs = [long_ecs[min(n_l - 1, int(round(j * (n_l - 1) / (k_l - 1))))] for j in range(k_l)]
    shard_ecs = short_mid_ecs + long_ecs
    m_copy = dict(base_manifest)
    m_copy["zymctrl_ecs"] = shard_ecs
    if ref_fa is not None and Path(ref_fa).exists():
        m_copy["ref_memorization_fasta"] = str(Path(ref_fa).resolve())
    dest = out_dir / f"{ztag}.json"
    dest.write_text(json.dumps(m_copy), encoding="utf-8")
    med_l = sorted(int(e.get("median_len", 250)) for e in shard_ecs)[len(shard_ecs) // 2] if shard_ecs else 0
    print(
        f"[Manifest] Prepared {dest.name}: {len(shard_ecs):,} strictly disjoint fresh 4-digit ECs "
        f"(<350aa={len(short_mid_ecs)}, >=350aa={len(long_ecs)}, med={med_l}aa)"
    )
PY
fi

shard_target_count() {
  local jpath="$1"
  "$MAIN_PY" -c 'import json, sys; print(len(json.loads(open(sys.argv[1]).read())))' "$jpath" 2>/dev/null || echo 0
}

run_matched_shard() {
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
  if [ "$W71_LIMIT" -gt 0 ] && [ "$n_targets" -gt "$W71_LIMIT" ]; then
    n_targets="$W71_LIMIT"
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

  local limit_flags=(--limit "$W71_LIMIT")
  if [ "${W71_STRATIFIED_LIMIT:-0}" -eq 1 ] && [ "$W71_LIMIT" -gt 0 ]; then
    limit_flags+=(--stratified-limit)
  fi

  local attempt rc got
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "[RUN ] $shard_tag (matched model=$model_arg, targets=$n_targets, attempt $attempt/$ATTEMPTS) -> $out"
    "$py_bin" -u "$MATCHED_SCRIPT" \
      --model "$model_arg" \
      --input-json "$input_json" \
      --out-fasta "$out" \
      --cell-tag "$cell_tag" \
      --manifest "$MANIFEST" \
      --pdb-root "$W71_INPUTS" \
      --seed 2026710 \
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

run_uncond_shard() {
  local tag="$1"
  local cell_tag="$2"
  local n="$3"
  local py_bin="$4"
  local script_path="$5"
  local model_arg="$6"
  local job_manifest="$7"
  shift 7
  local extra_args=("$@")

  local out="$OUT_DIR/${tag}.fasta"
  local log="$OUT_DIR/logs/${tag}.log"
  local done_marker="$OUT_DIR/.shards/${tag}.done"
  local archived_out="$OUT_DIR/.shards/${tag}.fasta"
  local merged_cell_out="$OUT_DIR/${cell_tag}.fasta"

  if [ -f "$done_marker" ] && { [ -s "$out" ] || [ -s "$archived_out" ] || [ -s "$merged_cell_out" ]; }; then
    local src_check="$out"
    [ -s "$src_check" ] || src_check="$archived_out"
    [ -s "$src_check" ] || src_check="$merged_cell_out"
    local have
    have=$(grep -c '^>' "$src_check" 2>/dev/null || true)
    echo "[SKIP] $tag already marked done ($have seqs in $(basename "$src_check"))"
    return 0
  fi

  local have=0
  if [ -f "$out" ]; then
    have=$(grep -c '^>' "$out" 2>/dev/null || true)
    have="${have:-0}"
  fi
  if [ "$have" -ge "$n" ]; then
    touch "$done_marker"
    echo "[SKIP] $tag already has $have>=$n seqs"
    return 0
  fi

  local attempt rc got
  for attempt in $(seq 1 "$ATTEMPTS"); do
    echo "[RUN ] $tag (model=$model_arg, N=$n, attempt $attempt/$ATTEMPTS) -> $out"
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
      touch "$done_marker"
      echo "[DONE] $tag -> $got seqs"
      return 0
    fi
    # ZymCTRL with 269 remaining ECs after exclusions can legitimately produce slightly <N if fulldist EOS rate is lower
    if [ "$rc" -eq 0 ] && [ "$model_arg" = "zymctrl" ] && [ "$got" -gt 0 ] && grep -q "Could not fill" "$log"; then
      local min_zym=$(( n / 2 ))
      [ "$min_zym" -lt 4 ] && min_zym=4
      if [ "$got" -ge "$min_zym" ]; then
        touch "$done_marker"
        echo "[DONE] $tag (EC-pool-limited) -> $got/$n seqs"
        return 0
      fi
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

dispatch_job() {
  local spec="$1"
  local tag="${spec%%:*}"
  local n="${spec##*:}"
  local sfx="${tag##*_}"

  case "$tag" in
    # ---- 6 Structure cells (10 shards) ----
    w71_poet2_struct_*)
      run_matched_shard "$tag" "poet2_struct" "w71_poet2_struct" \
        "$STRUCT_INPUTS_DIR/struct_poet2_struct_w71_${sfx}.json" "$PY_POET2" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --temp 1.0 --top-p 0.95
      ;;
    w71_esm_if1_*)
      run_matched_shard "$tag" "esm_if1" "w71_esm_if1" \
        "$STRUCT_INPUTS_DIR/struct_esm_if1_w71_${sfx}.json" "$PY_DPLM2" \
        --temps 0.3 0.5 0.7
      ;;
    w71_dplm2_invfold_*)
      run_matched_shard "$tag" "dplm2_invfold" "w71_dplm2_invfold" \
        "$STRUCT_INPUTS_DIR/struct_dplm2_invfold_w71_${sfx}.json" "$PY_DPLM2" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:0.1" --temp 1.0
      ;;
    w71_esm3_*)
      run_matched_shard "$tag" "esm3" "w71_esm3" \
        "$STRUCT_INPUTS_DIR/struct_esm3_w71_${sfx}.json" "$PY_ESM3" \
        --temps 0.5 0.7 0.8
      ;;
    w71_saprot_*)
      run_matched_shard "$tag" "saprot" "w71_saprot" \
        "$STRUCT_INPUTS_DIR/struct_saprot_w71_${sfx}.json" "$PY_DPLM2" \
        --foldseek-bin "$FOLDSEEK_BIN" --temps 0.3 0.5 0.8
      ;;
    w71_proteinmpnn_*)
      run_matched_shard "$tag" "proteinmpnn" "w71_proteinmpnn" \
        "$STRUCT_INPUTS_DIR/struct_proteinmpnn_w71_${sfx}.json" "$PY_DPLM2" \
        --mpnn-repo "$MPNN_REPO" --mpnn-variant "v_48_020" --mpnn-sampling-temp 0.2 0.3 0.4
      ;;
    # ---- 1 Long n_ctx>=2 Homolog cell (2 shards) ----
    w71_protmamba_qlfix_*)
      run_matched_shard "$tag" "protmamba" "w71_protmamba_qlfix" \
        "$W71_INPUTS/clusters_protmamba_w71_${sfx}.json" "$PY_DPLM2" \
        --protmamba-weights "$PROTMAMBA_WEIGHTS" --temp 0.92 --top-p 0.95 --protmamba-max-new-tokens 600
      ;;
    # ---- 10 Non-W7 Starved/Hard cells (19 shards) ----
    w71_dplm2_650m_uncond_a|w71_dplm2_650m_uncond_b)
      run_uncond_shard "$tag" "w71_dplm2_650m_uncond" "$n" "$PY_DPLM2" "$DIFF_SCRIPT" "dplm2" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" --protocol base \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:0.1" --temp 1.0 --fresh-lengths
      ;;
    w71_dplm2_650m_uncond_soft_a|w71_dplm2_650m_uncond_soft_b)
      run_uncond_shard "$tag" "w71_dplm2_650m_uncond_soft" "$n" "$PY_DPLM2" "$DIFF_SCRIPT" "dplm2" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" --protocol base \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:1.0" --temp 1.0 --fresh-lengths
      ;;
    w71_progen2_xlarge_base_*)
      run_uncond_shard "$tag" "w71_progen2_xlarge_base" "$n" "$PY_GPT" "$AR_SCRIPT" "progen2" \
        "$MANIFEST" \
        --progen2-id "hugohrban/progen2-xlarge" --temps 0.85 0.95 --top-p 0.95 --rep-penalty 1.15 --fresh-lengths
      ;;
    w71_rita_xl_base_*)
      run_uncond_shard "$tag" "w71_rita_xl_base" "$n" "$PY_GPT" "$AR_SCRIPT" "rita" \
        "$MANIFEST" \
        --rita-id "lightonai/RITA_xl" --temps 0.9 1.0 --top-p 0.95 --rep-penalty 1.15 --fresh-lengths
      ;;
    w71_rita_m_base)
      run_uncond_shard "$tag" "w71_rita_m_base" "$n" "$PY_GPT" "$AR_SCRIPT" "rita" \
        "$MANIFEST" \
        --rita-id "lightonai/RITA_m" --temps 0.9 1.0 --top-p 0.95 --rep-penalty 1.15 --fresh-lengths
      ;;
    w71_progen3_762m_uncond_*)
      run_uncond_shard "$tag" "w71_progen3_762m_uncond" "$n" "$PY_PROGEN3" "$WAVE4_SCRIPT" "progen3" \
        "$MANIFEST" \
        --progen3-id "Profluent-Bio/progen3-762m" --protocol base --temps 0.85 0.95 --top-p 0.95 --fresh-lengths
      ;;
    w71_poet2_uncond_*)
      run_uncond_shard "$tag" "w71_poet2_uncond" "$n" "$PY_POET2" "$WAVE4_SCRIPT" "poet2" \
        "$MANIFEST" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --protocol base --temp 1.0 --top-p 0.95 --fresh-lengths
      ;;
    w71_dayhoff_170m_uncond)
      run_uncond_shard "$tag" "w71_dayhoff_170m_uncond" "$n" "$PY_DAYHOFF" "$WAVE4_SCRIPT" "dayhoff" \
        "$MANIFEST" \
        --dayhoff-id "microsoft/Dayhoff-170m-UR90" --protocol base --temp 1.0 --top-p 0.95 --fresh-lengths
      ;;
    w71_zymctrl_base_*)
      run_uncond_shard "$tag" "w71_zymctrl_base" "$n" "$PY_GPT" "$AR_SCRIPT" "zymctrl" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --temp 0.95 --top-k 9 --rep-penalty 1.2 --exclude-ecs "$W71_INPUTS/exclude_zymctrl_ecs_w71.txt" --fresh-lengths
      ;;
    w71_zymctrl_fulldist_*)
      run_uncond_shard "$tag" "w71_zymctrl_fulldist" "$n" "$PY_GPT" "$AR_SCRIPT" "zymctrl" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --temp 1.0 --top-k 0 --rep-penalty 1.0 --exclude-ecs "$W71_INPUTS/exclude_zymctrl_ecs_w71.txt" --fresh-lengths
      ;;
    *)
      echo "[ERROR] Unknown Wave 7.1 job spec: $spec" >&2
      return 2
      ;;
  esac
}

rm -f "$FILT_DIR/_ALL_DONE"

# ---------------------------------------------------------------------------
# Phase 1: Dynamic multi-GPU work queue (longest-first, 17 cells / 31 shards)
# ---------------------------------------------------------------------------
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
  N_WORKERS="${W71_WORKERS:-$(( NUM_GPUS * WORKERS_PER_GPU ))}"
  [ "$N_WORKERS" -lt 1 ] && N_WORKERS=1
  [ "$N_WORKERS" -gt 8 ] && N_WORKERS=8

  if [ "$W71_CANARY" -eq 1 ]; then
    CN="$W71_UNCOND_CANARY_N"
    JOBS_SPEC=(
      "w71_progen2_xlarge_base_a:${CN}"
      "w71_dplm2_650m_uncond_a:${CN}"
      "w71_dplm2_650m_uncond_soft_a:${CN}"
      "w71_poet2_struct_a:0"
      "w71_dplm2_invfold_a:0"
      "w71_esm3_a:0"
      "w71_protmamba_qlfix_a:0"
      "w71_esm_if1_a:0"
      "w71_saprot_a:0"
      "w71_proteinmpnn_a:0"
      "w71_progen3_762m_uncond_a:${CN}"
      "w71_rita_xl_base_a:${CN}"
      "w71_poet2_uncond_a:${CN}"
      "w71_zymctrl_base_a:${CN}"
      "w71_zymctrl_fulldist_a:${CN}"
      "w71_rita_m_base:${CN}"
      "w71_dayhoff_170m_uncond:${CN}"
    )
  else
    # Longest wall-clock first, staggering 6.4B ProGen2-xlarge & 650M DPLM-2 shards across GPUs
    JOBS_SPEC=(
      "w71_progen2_xlarge_base_a:400"
      "w71_dplm2_650m_uncond_a:480"
      "w71_poet2_struct_a:0"
      "w71_dplm2_650m_uncond_soft_a:460"
      "w71_progen2_xlarge_base_b:400"
      "w71_dplm2_invfold_a:0"
      "w71_poet2_struct_b:0"
      "w71_dplm2_650m_uncond_b:480"
      "w71_progen2_xlarge_base_c:400"
      "w71_dplm2_650m_uncond_soft_b:460"
      "w71_dplm2_invfold_b:0"
      "w71_esm3_a:0"
      "w71_esm3_b:0"
      "w71_poet2_uncond_a:460"
      "w71_progen3_762m_uncond_a:460"
      "w71_poet2_uncond_b:460"
      "w71_progen3_762m_uncond_b:460"
      "w71_protmamba_qlfix_a:0"
      "w71_protmamba_qlfix_b:0"
      "w71_rita_xl_base_a:460"
      "w71_rita_xl_base_b:460"
      "w71_zymctrl_base_a:475"
      "w71_zymctrl_fulldist_a:475"
      "w71_zymctrl_base_b:475"
      "w71_zymctrl_fulldist_b:475"
      "w71_esm_if1_a:0"
      "w71_esm_if1_b:0"
      "w71_rita_m_base:920"
      "w71_dayhoff_170m_uncond:920"
      "w71_saprot_a:0"
      "w71_proteinmpnn_a:0"
    )
  fi

  QUEUE_DIR="$OUT_DIR/.queue"
  rm -rf "$QUEUE_DIR"
  mkdir -p "$QUEUE_DIR"
  printf '%s\n' "${JOBS_SPEC[@]}" > "$QUEUE_DIR/jobs.txt"
  echo "0" > "$QUEUE_DIR/cursor.txt"

  echo "=== [Wave 7.1 Phase 1] Starting dynamic queue (${#JOBS_SPEC[@]} shards / 17 cells, GPUs=$NUM_GPUS, min_vram=${MIN_GPU_MIB}MiB, workers=$N_WORKERS) at $(date -u +%FT%TZ) ==="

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
    local spec tag rc=0
    while spec="$(next_job)"; do
      tag="${spec%%:*}"
      echo "[Worker $wid GPU=$gpu_id] Starting $spec at $(date -u +%FT%TZ)"
      case "$tag" in
        w71_progen2_xlarge_base_*|w71_dplm2_*|w71_esm3_*|w71_progen3_*)
          local job_ok=0
          (
            flock -x 8
            dispatch_job "$spec"
          ) 8>"$QUEUE_DIR/heavy_gpu_${gpu_id}.lock" && job_ok=1 || job_ok=0
          if [ "$job_ok" -ne 1 ]; then
            echo "[Worker $wid GPU=$gpu_id] ERROR on heavy shard $spec" >&2
            rc=1
          fi
          ;;
        *)
          if ! dispatch_job "$spec"; then
            echo "[Worker $wid GPU=$gpu_id] ERROR on shard $spec" >&2
            rc=1
          fi
          ;;
      esac
      echo "[Worker $wid GPU=$gpu_id] Finished $spec at $(date -u +%FT%TZ)"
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

  echo "=== [Wave 7.1 Phase 1] Generation workers finished (failed_workers=$FAIL_WORKERS) at $(date -u +%FT%TZ) ==="
  if [ "$FAIL_WORKERS" -gt 0 ]; then
    echo "[ERROR] $FAIL_WORKERS Wave 7.1 worker(s) failed; aborting before shard merge." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Merge shards into 17 canonical w71_<cell>.fasta files
# ---------------------------------------------------------------------------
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
    # 6 structure cells
    ("w71_poet2_struct", "PoET2", ["w71_poet2_struct_a.fasta", "w71_poet2_struct_b.fasta"]),
    ("w71_esm_if1", "ESM-IF1", ["w71_esm_if1_a.fasta", "w71_esm_if1_b.fasta"]),
    ("w71_dplm2_invfold", "DPLM2", ["w71_dplm2_invfold_a.fasta", "w71_dplm2_invfold_b.fasta"]),
    ("w71_esm3", "ESM-3_Open", ["w71_esm3_a.fasta", "w71_esm3_b.fasta"]),
    ("w71_saprot", "Saprot", ["w71_saprot_a.fasta"]),
    ("w71_proteinmpnn", "ProteinMPNN", ["w71_proteinmpnn_a.fasta"]),
    # 1 long homolog cell
    ("w71_protmamba_qlfix", "ProtMamba", ["w71_protmamba_qlfix_a.fasta", "w71_protmamba_qlfix_b.fasta"]),
    # 10 non-W7 starved/hard cells
    ("w71_dplm2_650m_uncond", "DPLM2", ["w71_dplm2_650m_uncond_a.fasta", "w71_dplm2_650m_uncond_b.fasta"]),
    ("w71_dplm2_650m_uncond_soft", "DPLM2", ["w71_dplm2_650m_uncond_soft_a.fasta", "w71_dplm2_650m_uncond_soft_b.fasta"]),
    ("w71_progen2_xlarge_base", "ProGen2", ["w71_progen2_xlarge_base_a.fasta", "w71_progen2_xlarge_base_b.fasta", "w71_progen2_xlarge_base_c.fasta"]),
    ("w71_rita_xl_base", "RITA", ["w71_rita_xl_base_a.fasta", "w71_rita_xl_base_b.fasta"]),
    ("w71_rita_m_base", "RITA", ["w71_rita_m_base.fasta"]),
    ("w71_progen3_762m_uncond", "ProGen3", ["w71_progen3_762m_uncond_a.fasta", "w71_progen3_762m_uncond_b.fasta"]),
    ("w71_poet2_uncond", "PoET2", ["w71_poet2_uncond_a.fasta", "w71_poet2_uncond_b.fasta"]),
    ("w71_dayhoff_170m_uncond", "Dayhoff", ["w71_dayhoff_170m_uncond.fasta"]),
    ("w71_zymctrl_base", "ZymCTRL", ["w71_zymctrl_base_a.fasta", "w71_zymctrl_base_b.fasta"]),
    ("w71_zymctrl_fulldist", "ZymCTRL", ["w71_zymctrl_fulldist_a.fasta", "w71_zymctrl_fulldist_b.fasta"]),
]

total_merged = 0
for cell_name, prefix, shard_names in SHARD_GROUPS:
    merged_out = out_dir / f"{cell_name}.fasta"
    # Single unsharded file already equals merged_out
    if len(shard_names) == 1 and shard_names[0] == merged_out.name:
        if merged_out.exists() and merged_out.stat().st_size > 0:
            cnt = sum(1 for _ in parse_fasta(merged_out))
            total_merged += cnt
            print(f"[Merge] Single-shard {merged_out.name} ({cnt:,} seqs) present.")
        else:
            print(f"[Merge] NOTE: 0 sequences for {cell_name} (missing/empty).")
        continue

    shard_paths = [out_dir / sn for sn in shard_names]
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
                for sfx in ("_a", "_b", "_c", "_d"):
                    meta = meta.replace(f"cell={cell_name}{sfx}", f"cell={cell_name}")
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
    raise RuntimeError("0 total Wave 7.1 sequences merged across all 17 cells!")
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
  echo "[ERROR] mmseqs binary not found; cannot run Wave 7.1 identity filtering" >&2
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
W71_PROTMAMBA_NAT_REF="${W71_PROTMAMBA_NAT_REF:-$W71_INPUTS/w71_protmamba_nat_targets.fasta}"

COMBINED_NAT_REF="$OUT_DIR/.combined_nat_ref.fa"
"$MAIN_PY" - "$BASE_NAT_REF" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W71_INPUTS" "$STRUCT_INPUTS_DIR" "$ROUND2_DIR" "$COMBINED_NAT_REF" <<'PY' || exit 1
import gzip
import json
from pathlib import Path
import sys

round2_dir = Path(sys.argv[7]).resolve()
sys.path.insert(0, str(round2_dir))
from common import parse_fasta

w71_dirs = [Path(sys.argv[5])]
if Path(sys.argv[6]).resolve() != Path(sys.argv[5]).resolve():
    w71_dirs.append(Path(sys.argv[6]))
out_path = Path(sys.argv[8])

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
w71_added = 0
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
    for wdir in w71_dirs:
        if not wdir.is_dir():
            continue
        for jp in sorted(wdir.glob("*.json")):
            if jp.name.startswith("."):
                continue
            try:
                entries = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(entries, list):
                continue
            for idx, e in enumerate(entries, 1):
                if not isinstance(e, dict):
                    continue
                for h_i, hs in enumerate(e.get("homologs", []), 1):
                    s = str(hs).strip().upper()
                    if s and s not in seen:
                        seen.add(s)
                        written += 1
                        w71_added += 1
                        out.write(f">w71p_{jp.stem}_{idx}_{h_i}\n{s}\n")
                for k in ("nat_seq", "native_seq"):
                    ns = str(e.get(k) or "").strip().upper()
                    if ns and ns not in seen:
                        seen.add(ns)
                        written += 1
                        w71_added += 1
                        out.write(f">w71p_{jp.stem}_{idx}_{k}\n{ns}\n")
        for fp_sib in sorted(list(wdir.glob("*.fasta")) + list(wdir.glob("*.fasta.gz"))):
            if fp_sib.name.startswith("."):
                continue
            for hdr, seq in iter_fasta_any(fp_sib):
                if seq and seq not in seen:
                    seen.add(seq)
                    written += 1
                    w71_added += 1
                    out.write(f">{hdr}\n{seq}\n")
print(f"[W71-NatRef] Built combined reference ({written:,} unique seqs, +{w71_added:,} W7.1 prompts/siblings) -> {out_path}")
PY

MMSEQS_THREADS="${MMSEQS_THREADS:-12}"

echo "=== [Wave 7.1 Eval 1/3] Running MMseqs2 identity_filter.py (<0.90 near-natural) ==="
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

echo "=== [Wave 7.1 Eval 2/3] Filtering near-natural sequences (<0.90) -> $STAGE_NAT90_DIR ==="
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

echo "=== [Wave 7.1 Eval 3/3] Enforcing <0.90 subdomain guard, <0.25 eval-leakage guard, cross-wave & internal dedup, and matched pair confirmation -> $FILT_DIR ==="
"$MAIN_PY" - "$STAGE_NAT90_DIR" "$FILT_DIR" "$OUT_DIR" "$ROUND2_DIR" "$BASE_DIR" "$MMSEQS_BIN" "$MMSEQS_THREADS" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_HOLDOUT_REF" "$W55_HOLDOUT_REF" "$COMBINED_NAT_REF" "$W71_PROTMAMBA_NAT_REF" <<'PY' || { rm -rf "$STAGE_NAT90_DIR"; rm -f "$COMBINED_NAT_REF"; exit 1; }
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
from typing import Dict, List, Optional, Set, Tuple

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
w71_pm_nat_path = Path(sys.argv[13]).resolve()

sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

def seq_sha256(s: str) -> str:
    return hashlib.sha256(s.strip().upper().encode("utf-8")).hexdigest()

# 7 matched cells (require authoritative pair confirmation + emit rows in w71_matched_pairs.tsv)
MATCHED_CELL_MAP: Dict[str, Tuple[str, str, str]] = {
    "w71_poet2_struct": ("poet2_struct", "structure", "pdb"),
    "w71_esm_if1": ("ESM-IF1", "structure", "pdb"),
    "w71_dplm2_invfold": ("dplm2_650m_invfold", "structure", "pdb"),
    "w71_esm3": ("ESM-3_Open", "structure", "pdb"),
    "w71_saprot": ("Saprot", "structure", "pdb"),
    "w71_proteinmpnn": ("ProteinMPNN", "structure", "pdb"),
    "w71_protmamba_qlfix": ("protmamba_qlfix", "homolog", "ctx"),
}

# 10 non-W7 starved/hard cells
UNCOND_CELL_MAP: Dict[str, str] = {
    "w71_dplm2_650m_uncond": "dplm2_650m_uncond",
    "w71_dplm2_650m_uncond_soft": "dplm2_650m_uncond_soft",
    "w71_progen2_xlarge_base": "progen2_xlarge_base",
    "w71_rita_xl_base": "rita_xl_base",
    "w71_rita_m_base": "rita_m_base",
    "w71_progen3_762m_uncond": "progen3_762m_uncond",
    "w71_poet2_uncond": "poet2_uncond",
    "w71_dayhoff_170m_uncond": "dayhoff_170m_uncond",
    "w71_zymctrl_base": "zymctrl_base",
    "w71_zymctrl_fulldist": "zymctrl_fulldist",
}
ALL_CELLS_ORDER = list(MATCHED_CELL_MAP.keys()) + list(UNCOND_CELL_MAP.keys())

# Build target natural map from AuxV26 + w71_protmamba_nat_targets.fasta:
# aid -> (nat_seq, nat_sha, stratum, acc, nat_source, in_aux26)
target_nat_map: Dict[str, Tuple[str, str, str, str, str, int]] = {}
for hdr, seq in parse_fasta(nat_aux_v26_path):
    su = seq.strip().upper()
    aid = hdr.split()[0]
    m_st = re.search(r"(?:^|\s)stratum=(\S+)", hdr)
    m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
    target_nat_map[aid] = (
        su,
        seq_sha256(su),
        m_st.group(1) if m_st else "Unknown",
        m_acc.group(1) if m_acc else aid,
        "aux_v26",
        1,
    )

if w71_pm_nat_path.is_file():
    added_pm_nat = 0
    for hdr, seq in parse_fasta(w71_pm_nat_path):
        su = seq.strip().upper()
        aid = hdr.split()[0]
        if aid in target_nat_map:
            continue
        m_st = re.search(r"(?:^|\s)stratum=(\S+)", hdr)
        m_acc = re.search(r"(?:^|\s)acc=(\S+)", hdr)
        m_src = re.search(r"(?:^|\s)(?:nat_source|source)=(\S+)", hdr)
        target_nat_map[aid] = (
            su,
            seq_sha256(su),
            m_st.group(1) if m_st else "Pre2021_InDist",
            m_acc.group(1) if m_acc else aid,
            m_src.group(1) if m_src else "w71_uniref50",
            0,
        )
        added_pm_nat += 1
    print(f"[W71Filter] Loaded +{added_pm_nat:,} net-new W7.1 ProtMamba target naturals from {w71_pm_nat_path.name}")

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

for _, v in target_nat_map.items():
    exact_forb.add(v[0])

# Active Part-B eval surface + exact dedup against Waves 1-7
partb_dirs = ("sequences_round2", "sequences_wave3", "sequences_wave4_filtered", "sequences_wave5_filtered")
legacy_exact_dirs = ("sequences",)
train_dirs = (
    "sequences_wave4",
    "sequences_wave5",
    "sequences_wave55",
    "sequences_wave55_filtered",
    "sequences_wave6",
    "sequences_wave6_filtered",
    "sequences_wave7",
    "sequences_wave7_filtered",
)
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

# records: (qid, w71_cell, aux_id_or_None, hdr, seq)
records: List[Tuple[str, str, Optional[str], str, str]] = []
raw_counts: Counter[str] = Counter()
seen_w71: Set[str] = set()
q_counter = 0

for fp in sorted(stage_dir.glob("w71_*.fasta")):
    w71_cell = fp.stem
    is_matched = w71_cell in MATCHED_CELL_MAP
    if not is_matched and w71_cell not in UNCOND_CELL_MAP:
        continue
    recs = parse_fasta(fp)
    raw_counts[w71_cell] = len(recs)
    for hdr, raw_seq in recs:
        seq = raw_seq.strip().upper()
        if not is_valid_synthetic_seq(seq) or seq in exact_forb or seq in seen_w71:
            continue
        aid: Optional[str] = None
        if is_matched:
            m_aid = re.search(r"(?:^|\s)aux_id=(\S+)", hdr)
            if not m_aid or m_aid.group(1) not in target_nat_map:
                continue
            aid = m_aid.group(1)
        seen_w71.add(seq)
        q_counter += 1
        records.append((f"w71q_{q_counter}", w71_cell, aid, hdr, seq))

print(f"[W71Filter] Loaded {len(records):,} unique valid <0.90-nat candidates across {len(raw_counts)} cells.")
if not records:
    raise RuntimeError("0 Wave 7.1 candidates survived initial quality/exact-dedup gate.")

tmp_root = Path(tempfile.mkdtemp(prefix="w71_postfilt_"))
try:
    q_fa = tmp_root / "w71_q.fa"
    z_q = 0
    with open(q_fa, "w", encoding="utf-8") as qfh:
        for qid, _, _, _, seq in records:
            z_q += len(seq)
            qfh.write(f">{qid}\n{seq}\n")

    # 1. Chimeric subdomain + high-sensitivity >=90%-ID guard against combined natural/prompt DB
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
        f"  [Subdomain/HighSens >=90%-ID Guard] Dropped {len(flagged_nat90_sub):,} Wave 7.1 seqs "
        f"with >=90%-ID over >=80% qcov/tcov (-s 7.5, --max-seqs 1000)."
    )
    if flagged_nat90_sub:
        records = [r for r in records if r[0] not in flagged_nat90_sub]
        if not records:
            raise RuntimeError("0 Wave 7.1 sequences survived >=90%-ID subdomain/high-sens guard.")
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

    # 2a. 7 Matched-Family cells: strict bidirectional <25%-ID eval-leakage guard (Wave 7 parity):
    #     - 0-cov on primary eval holdouts (nat12k, viral, w55h)
    #     - reciprocal cov80 (-c 0.80 --cov-mode 0) on active Part-B synthetics
    # 2b. 10 Starved/Hard Non-W7 cells: <0.90 (-c 0.80 --cov-mode 0) holdout dedup vs Part-B + w55h
    #     (Wave 6 parity: preserves on-policy unconditional/EC superfamily distributions; fold/holdout
    #     <25%-ID masking is applied non-destructively at training time).
    matched_recs = [r for r in records if r[1] in MATCHED_CELL_MAP]
    uncond_recs = [r for r in records if r[1] in UNCOND_CELL_MAP]

    pb_fa: Optional[Path] = None
    if partb_holdout_seqs:
        pb_fa = tmp_root / "partb_holdout.fa"
        with open(pb_fa, "w", encoding="utf-8") as pbfh:
            for h, s in partb_holdout_seqs:
                pbfh.write(f">{h}\n{s}\n")

    flagged_eval25: Set[str] = set()
    if matched_recs:
        mq_fa = tmp_root / "w71_matched_q.fa"
        z_mq = 0
        with open(mq_fa, "w", encoding="utf-8") as mqfh:
            for qid, _, _, _, seq in matched_recs:
                z_mq += len(seq)
                mqfh.write(f">{qid}\n{seq}\n")

        eval_surfaces: List[Tuple[str, Path]] = [
            ("nat12k", nat_12k_path),
            ("viral", viral_holdout_path),
            ("w55h", w55_holdout_path),
        ]
        if pb_fa is not None:
            eval_surfaces.append(("partb", pb_fa))

        nat_eval_min_cov = float(os.environ.get("W71_EVAL_NAT_MIN_COV", "0.0"))
        partb_eval_min_cov = float(os.environ.get("W71_EVAL_PARTB_MIN_COV", "0.80"))
        flagged_by_surf: Dict[str, Set[str]] = defaultdict(set)
        for surf_lbl, surf_fa in eval_surfaces:
            surf_min_cov = partb_eval_min_cov if surf_lbl == "partb" else nat_eval_min_cov
            z_surf = _fasta_res_total(surf_fa)
            rev_eval_thr = 1e-2 * (float(max(1, z_mq)) / float(max(1, z_surf)))
            for direction, qa, ta, q_col, ev_thr in (
                ("fwd", mq_fa, surf_fa, 0, "1e-2"),
                ("rev", surf_fa, mq_fa, 1, f"{rev_eval_thr:.6g}"),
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
            f"  [Matched <25%-ID Eval Guard] Dropped {len(flagged_eval25):,}/{len(matched_recs):,} matched Wave 7.1 seqs "
            f"(nat_min_cov={nat_eval_min_cov:.2f}, partb_min_cov={partb_eval_min_cov:.2f}; {surf_breakdown})."
        )

    flagged_holdout90: Set[str] = set()
    if uncond_recs:
        uq_fa = tmp_root / "w71_uncond_q.fa"
        with open(uq_fa, "w", encoding="utf-8") as uqfh:
            for qid, _, _, _, seq in uncond_recs:
                uqfh.write(f">{qid}\n{seq}\n")

        holdout_syn_fa = tmp_root / "w71_partb_w55h_holdout.fa"
        seen_hs: Set[str] = set()
        n_hs = 0
        with open(holdout_syn_fa, "w", encoding="utf-8") as hsfh:
            for _, s in partb_holdout_seqs:
                if s and s not in seen_hs:
                    seen_hs.add(s)
                    n_hs += 1
                    hsfh.write(f">hs_{n_hs}\n{s}\n")
            if w55_holdout_path.is_file():
                for _, s in parse_fasta(w55_holdout_path):
                    su = s.strip().upper()
                    if su and su not in seen_hs:
                        seen_hs.add(su)
                        n_hs += 1
                        hsfh.write(f">hs_{n_hs}\n{su}\n")

        if n_hs > 0:
            h90_tsv = tmp_root / "uncond_holdout90.tsv"
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(uq_fa), str(holdout_syn_fa), str(h90_tsv),
                    str(tmp_root / "scr_uncond_holdout90"),
                    "-s", "7.5", "--min-seq-id", "0.90", "-c", "0.80", "--cov-mode", "0",
                    "--format-output", "query,target,fident", "--threads", str(threads), "-v", "0",
                ],
                check=True,
            )
            if h90_tsv.is_file():
                with open(h90_tsv, "r", encoding="utf-8") as hrfh:
                    for line in hrfh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) >= 3:
                            fid = float(parts[2])
                            if fid > 1.0:
                                fid /= 100.0
                            if fid >= 0.90:
                                flagged_holdout90.add(parts[0])
        print(
            f"  [Non-W7 <90%-ID Holdout Dedup (Wave 6 Parity)] Dropped {len(flagged_holdout90):,}/{len(uncond_recs):,} "
            f"uncond/EC Wave 7.1 seqs with >=90%-ID (-c 0.80) vs Part-B + W5.5 holdout ({n_hs:,} refs)."
        )

    surv_eval = [r for r in matched_recs if r[0] not in flagged_eval25] + [
        r for r in uncond_recs if r[0] not in flagged_holdout90
    ]
    if not surv_eval:
        raise RuntimeError("0 Wave 7.1 sequences survived eval/holdout filtering.")

    # 3. Internal <0.90 (-c 0.80 --cov-mode 0) dedup across all 17 cells
    surv_fa = tmp_root / "w71_surv_eval.fa"
    with open(surv_fa, "w", encoding="utf-8") as sfh:
        for qid, _, _, _, seq in surv_eval:
            sfh.write(f">{qid}\n{seq}\n")
    clu_pref = tmp_root / "w71_clu90"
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

    # 4. Authoritative pair confirmation for the 7 matched cells
    matched_surv = [r for r in surv_dedup if r[1] in MATCHED_CELL_MAP and r[2] is not None]
    uncond_surv = [r for r in surv_dedup if r[1] in UNCOND_CELL_MAP]

    mm_pair_hit: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    if matched_surv:
        dedup_fa = tmp_root / "w71_matched_dedup.fa"
        with open(dedup_fa, "w", encoding="utf-8") as dfh:
            for qid, _, _, _, seq in matched_surv:
                dfh.write(f">{qid}\n{seq}\n")
        used_aids = sorted({r[2] for r in matched_surv if r[2] is not None})
        target_nat_fa = tmp_root / "target_nats.fa"
        with open(target_nat_fa, "w", encoding="utf-8") as nfh:
            for aid in used_aids:
                nfh.write(f">{aid}\n{target_nat_map[aid][0]}\n")

        pair_tsv = tmp_root / "pair_confirm.tsv"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(dedup_fa), str(target_nat_fa), str(pair_tsv), str(tmp_root / "scr_pair"),
                "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.20", "--max-seqs", "5000",
                "--format-output", "query,target,fident,qcov,tcov", "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )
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

    for qid, w71_cell, aid, hdr, seq in matched_surv:
        assert aid is not None
        canon_cell, cond_kind, _ = MATCHED_CELL_MAP[w71_cell]
        nat_seq, _, nat_st, _, _, _ = target_nat_map[aid]
        mm_hit = mm_pair_hit.get((qid, aid))
        if cond_kind == "structure":
            if len(seq) == len(nat_seq):
                bb_rec = sum(a == b for a, b in zip(seq, nat_seq)) / len(nat_seq)
                eff_fid = max(bb_rec, mm_hit[0] if mm_hit else 0.0)
                if 0.0 <= bb_rec < 0.90:
                    confirmed_by_cell[w71_cell].append((aid, hdr, seq, eff_fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w71_cell].append((hdr, seq))
        else:
            if mm_hit is not None:
                fid, qcov, tcov = mm_hit
                if 0.25 <= fid < 0.90 and min(qcov, tcov) >= 0.50:
                    confirmed_by_cell[w71_cell].append((aid, hdr, seq, fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w71_cell].append((hdr, seq))

    uncond_by_cell: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for _, w71_cell, _, hdr, seq in uncond_surv:
        uncond_by_cell[w71_cell].append((hdr, seq))

    filt_dir.mkdir(parents=True, exist_ok=True)
    drift_dir = raw_out_dir / "unmatched_drift"
    drift_dir.mkdir(parents=True, exist_ok=True)

    nat_sha_counts: Counter[str] = Counter()
    for w71_cell, rows_c in confirmed_by_cell.items():
        for aid, _, _, _ in rows_c:
            nat_sha_counts[target_nat_map[aid][1]] += 1

    pair_cols = [
        "wave", "cell", "conditioning", "syn_fasta", "syn_idx", "syn_header",
        "syn_seq_sha256", "syn_len", "template_kind", "template_id",
        "is_w55_holdout", "is_train_excluded", "hits_syn_nat12k_ge25", "max_id_syn_nat12k",
        "nat_id", "nat_source", "nat_stratum", "nat_seq_sha256", "nat_len", "syn_nat_fident",
        "hits_nat12k_ge25", "max_id_nat12k", "hit_nat12k_id", "hits_viral_ge25",
        "hits_w55_holdout_ge25", "in_aux26_ge25", "max_id_aux26", "clean_all_folds_pair",
        "n_train_syns_sharing_nat", "recommended_syn_weight",
    ]
    pairs_out_tsv = filt_dir / "w71_matched_pairs.tsv"
    summary_lines = [
        "=== Wave 7.1 Matched-Family Cells (7 cells) ===",
        f"{'Cell':<28} | {'Staged90':>8} | {'Confirmed':>9} | {'Drift':>6}",
        "-" * 60,
    ]
    total_confirmed = 0
    total_drift = 0
    with open(pairs_out_tsv, "w", encoding="utf-8", newline="\n") as tfh:
        tw = csv.DictWriter(tfh, fieldnames=pair_cols, delimiter="\t", lineterminator="\n")
        tw.writeheader()
        for w71_cell in MATCHED_CELL_MAP.keys():
            canon_cell, cond_kind, tmpl_kind = MATCHED_CELL_MAP[w71_cell]
            c_rows = confirmed_by_cell.get(w71_cell, [])
            d_rows = drift_by_cell.get(w71_cell, [])
            out_fa = filt_dir / f"{w71_cell}.fasta"
            with open(out_fa, "w", encoding="utf-8", newline="\n") as ofh:
                for syn_idx, (aid, hdr, seq, fid) in enumerate(c_rows):
                    ofh.write(f">{hdr}\n{seq}\n")
                    nat_seq, nat_sha, nat_st, nat_acc, nat_src, in_aux26 = target_nat_map[aid]
                    k_sh = nat_sha_counts[nat_sha]
                    tw.writerow({
                        "wave": "wave71",
                        "cell": canon_cell,
                        "conditioning": cond_kind,
                        "syn_fasta": f"{filt_dir.name}/{w71_cell}.fasta",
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
                        "nat_source": nat_src,
                        "nat_stratum": nat_st,
                        "nat_seq_sha256": nat_sha,
                        "nat_len": len(nat_seq),
                        "syn_nat_fident": f"{fid:.4f}",
                        "hits_nat12k_ge25": 0,
                        "max_id_nat12k": "0.0000",
                        "hit_nat12k_id": "",
                        "hits_viral_ge25": 0,
                        "hits_w55_holdout_ge25": 0,
                        "in_aux26_ge25": in_aux26,
                        "max_id_aux26": "1.0000" if in_aux26 else "0.0000",
                        "clean_all_folds_pair": 1,
                        "n_train_syns_sharing_nat": k_sh,
                        "recommended_syn_weight": f"{1.0 / max(1, k_sh):.6f}",
                    })
            if d_rows:
                with open(drift_dir / f"{w71_cell}_drift.fasta", "w", encoding="utf-8", newline="\n") as dfh:
                    for hdr, seq in d_rows:
                        dfh.write(f">{hdr}\n{seq}\n")
            total_confirmed += len(c_rows)
            total_drift += len(d_rows)
            summary_lines.append(
                f"{w71_cell:<28} | {raw_counts.get(w71_cell, 0):>8} | {len(c_rows):>9} | {len(d_rows):>6}"
            )

    summary_lines.append("-" * 60)
    matched_staged = sum(raw_counts.get(c, 0) for c in MATCHED_CELL_MAP)
    summary_lines.append(f"{'MATCHED TOTAL':<28} | {matched_staged:>8} | {total_confirmed:>9} | {total_drift:>6}")
    summary_lines.append("")
    summary_lines.append("Confirmed Wave 7.1 1:1 Matched-Family Pairs by Stratum:")
    for st in ("DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains", "Pre2021_InDist"):
        summary_lines.append(f"  {st:<26}: {confirmed_by_stratum.get(st, 0):>6,d}")
    for st in sorted(confirmed_by_stratum):
        if st not in ("DarkMatter_Metagenomic", "Post2021_Temporal", "Excised_Domains", "Pre2021_InDist"):
            summary_lines.append(f"  {st:<26}: {confirmed_by_stratum[st]:>6,d}")

    summary_lines.extend([
        "",
        "=== Wave 7.1 Starved/Hard Non-W7 Cells (10 cells) ===",
        f"{'Cell':<28} | {'Staged90':>8} | {'Clean':>9}",
        "-" * 51,
    ])
    total_uncond = 0
    for w71_cell in UNCOND_CELL_MAP.keys():
        u_rows = uncond_by_cell.get(w71_cell, [])
        out_fa = filt_dir / f"{w71_cell}.fasta"
        with open(out_fa, "w", encoding="utf-8", newline="\n") as ofh:
            for hdr, seq in u_rows:
                ofh.write(f">{hdr}\n{seq}\n")
        total_uncond += len(u_rows)
        summary_lines.append(
            f"{w71_cell:<28} | {raw_counts.get(w71_cell, 0):>8} | {len(u_rows):>9}"
        )
    uncond_staged = sum(raw_counts.get(c, 0) for c in UNCOND_CELL_MAP)
    summary_lines.append("-" * 51)
    summary_lines.append(f"{'STARVED/HARD TOTAL':<28} | {uncond_staged:>8} | {total_uncond:>9}")
    summary_lines.append("")
    summary_lines.append(
        f"GRAND TOTAL (17 cells): {total_confirmed + total_uncond:,} clean filtered Wave 7.1 sequences "
        f"({total_confirmed:,} matched + {total_uncond:,} starved/hard)"
    )

    summary_txt = "\n".join(summary_lines) + "\n"
    print("\n" + summary_txt)
    (filt_dir / "wave71_filter_summary.txt").write_text(summary_txt, encoding="utf-8")
    if (total_confirmed + total_uncond) == 0:
        raise RuntimeError("0 clean Wave 7.1 sequences produced!")
finally:
    shutil.rmtree(tmp_root, ignore_errors=True)
PY
rm -rf "$STAGE_NAT90_DIR"
rm -f "$COMBINED_NAT_REF"

echo "=== WAVE 7.1 BACKFILL GENERATION & VERIFICATION COMPLETE AT $(date -u +%FT%TZ) ==="
touch "$FILT_DIR/_ALL_DONE"
