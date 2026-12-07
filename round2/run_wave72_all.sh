#!/usr/bin/env bash
# Wave 7.2 Targeted Generation Driver (`round2/run_wave72_all.sh`):
#   1. Post2021_Temporal & Excised_Domains Matched-Family Mirrors (9 cells / 16 shards):
#      - 6 structure cells (10 shards, AFDB/Foldcomp + ESMFold GPU): w72_poet2_struct, w72_esm_if1,
#        w72_dplm2_invfold, w72_esm3, w72_saprot, w72_proteinmpnn
#      - 3 component-safe homolog cells (6 shards): w72_poet2_homolog, w72_dayhoff_3b_homolog,
#        w72_protmamba_qlfix
#   2. ZymCTRL Short-Tail + Fresh-EC Top-Up (2 cells / 4 shards, reps_per_ec=6):
#      - w72_zymctrl_base (550), w72_zymctrl_fulldist (400)
#   3. DPLM-2 Unconditional Diversity Top-Up (2 cells / 4 shards, exact on-policy protocols):
#      - w72_dplm2_650m_uncond (1,200), w72_dplm2_650m_uncond_soft (1,200)
#
# Phase 2 (`v4.2`-native filtering):
#   - <0.90 near-natural guard (Swiss-Prot + Nat12k + AuxV26 + viral + W7.2 prompts/siblings + -s 7.5 subdomain)
#   - Symmetric c30_e5e2 viral scrub vs viral_ref_sprot_clean.fasta
#   - Component-safe zero-bridging guard for matched cells (drops any hit >=25%-ID to a DIFFERENT v4.2 component)
#   - Exact dedup vs Waves 1-7.1 + <0.90 internal dedup + authoritative pair confirmation
#
# Modes:
#   bash round2/run_wave72_all.sh               # full Phase 0 + Phase 1 + Phase 2
#   bash round2/run_wave72_all.sh --filter-only # Phase 2 only
#   W72_CANARY=1 bash round2/run_wave72_all.sh  # fast 1-GPU 13-cell canary in isolated canary dirs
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
export PY_ESM3="${PY_ESM3:-$ENV_ROOT/esm3_env/bin/python}"

W72_CANARY="${W72_CANARY:-0}"
if [ "$W72_CANARY" -eq 1 ]; then
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave72_canary}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave72_canary_filtered}"
else
  export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave72}"
  export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave72_filtered}"
fi

export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
[ -f "$MANIFEST" ] || MANIFEST="$ROUND2_DIR/inputs_cache/manifest.json"
export W72_INPUTS="${W72_INPUTS:-$BASE_DIR/inputs_round2/wave72}"
[ -d "$W72_INPUTS" ] || W72_INPUTS="$ROUND2_DIR/inputs_cache/wave72"

if [ "$W72_CANARY" -eq 1 ]; then
  STRUCT_INPUTS_DIR="$OUT_DIR/.struct_inputs"
else
  STRUCT_INPUTS_DIR="$W72_INPUTS"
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

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$OUT_DIR/.shards" "$OUT_DIR/.manifests" "$STRUCT_INPUTS_DIR" "$FILT_DIR"

ATTEMPTS="${ATTEMPTS:-3}"
BACKOFF="${BACKOFF:-60}"
W72_LIMIT="${W72_LIMIT:-0}"
W72_UNCOND_CANARY_N="${W72_UNCOND_CANARY_N:-16}"
W72_ESMFOLD_CANARY_LIMIT="${W72_ESMFOLD_CANARY_LIMIT:-24}"
W72_AFDB_CANARY_LIMIT="${W72_AFDB_CANARY_LIMIT:-48}"
if [ "$W72_CANARY" -eq 1 ] && [ "$W72_LIMIT" -le 0 ]; then
  W72_LIMIT=12
fi
W72_STRATIFIED_LIMIT="${W72_STRATIFIED_LIMIT:-$W72_CANARY}"

# ---------------------------------------------------------------------------
# Phase 0: Unpack AFDB PDBs + ESMFold GPU folding + 6-cell weighted allocation
#          + per-shard manifests for DPLM-2 & ZymCTRL
# ---------------------------------------------------------------------------
if [ "$MODE" != "--filter-only" ]; then
  if [ -f "$W72_INPUTS/w72_afdb_pdbs.tar.gz" ]; then
    if [ ! -f "$W72_INPUTS/.afdb_pdbs_unpacked_stamp" ] || [ "$W72_INPUTS/w72_afdb_pdbs.tar.gz" -nt "$W72_INPUTS/.afdb_pdbs_unpacked_stamp" ]; then
      echo "=== [Wave 7.2 Phase 0] Unpacking $W72_INPUTS/w72_afdb_pdbs.tar.gz -> $W72_INPUTS/ ==="
      tar -xzf "$W72_INPUTS/w72_afdb_pdbs.tar.gz" -C "$W72_INPUTS"
      touch "$W72_INPUTS/.afdb_pdbs_unpacked_stamp"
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
    echo "=== [Wave 7.2 Phase 0] Running esmfold_and_allocate_w71.py across all visible GPUs at $(date -u +%FT%TZ) ==="
    ESMFOLD_EXTRA=(--cache-file "$W72_INPUTS/.esmfold_qc_cache_w72.json")
    if [ "${W72_SKIP_ESMFOLD:-0}" -eq 1 ]; then
      ESMFOLD_EXTRA+=(--skip-esmfold)
    fi
    if [ "$W72_CANARY" -eq 1 ]; then
      ESMFOLD_EXTRA+=(--limit "$W72_ESMFOLD_CANARY_LIMIT" --afdb-limit "$W72_AFDB_CANARY_LIMIT" --stratified-limit)
    fi
    "$PY_DPLM2" -u "$ESMFOLD_SCRIPT" \
      --inputs-dir "$W72_INPUTS" \
      --out-dir "$STRUCT_INPUTS_DIR" \
      "${ESMFOLD_EXTRA[@]}" 2>&1 | tee "$OUT_DIR/logs/_phase0_esmfold_alloc.log"
    rc_p0=${PIPESTATUS[0]}
    if [ "$rc_p0" -ne 0 ]; then
      echo "[ERROR] Phase 0 esmfold_and_allocate_w71.py failed (rc=$rc_p0)" >&2
      exit "$rc_p0"
    fi
    touch "$ALLOC_DONE_MARKER"
  else
    echo "=== [Wave 7.2 Phase 0] Reusing existing ESMFold + 6-cell allocation ($ALLOC_DONE_MARKER) ==="
  fi

  # Build per-shard manifests for DPLM-2 (v4.2 balanced Q(L)) and ZymCTRL (short-tail PMF + per-shard disjoint ECs)
  "$MAIN_PY" - "$MANIFEST" "$OUT_DIR/.manifests" "$ROUND2_DIR" "$W72_INPUTS" "$W72_CANARY" "$W72_UNCOND_CANARY_N" <<'PY' || exit 1
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1]).resolve()
out_dir = Path(sys.argv[2]).resolve()
round2_dir = Path(sys.argv[3]).resolve()
w72_inputs = Path(sys.argv[4]).resolve()
is_canary = int(sys.argv[5]) == 1
canary_n = int(sys.argv[6])
sys.path.insert(0, str(round2_dir))
from common import pilot_seed_offset, resolve_input_path, sample_target_lengths

base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
pmf_full_p = w72_inputs / "v42_nat_ql_pmf.json"
pmf_full = {int(k): float(v) for k, v in json.loads(pmf_full_p.read_text(encoding="utf-8")).items()} if pmf_full_p.is_file() else {int(k): float(v) for k, v in base_manifest["q_length_pmf"].items()}
pmf_short_p = w72_inputs / "zymctrl_short_pmf_w72.json"
pmf_short = {int(k): float(v) for k, v in json.loads(pmf_short_p.read_text(encoding="utf-8")).items()} if pmf_short_p.is_file() else pmf_full

dplm2_seed_base = int(base_manifest.get("seeds", {}).get("DPLM-2", 202612)) + 7200
zym_seed_base = int(base_manifest.get("seeds", {}).get("ZymCTRL", 202604)) + 7200
ref_fa = resolve_input_path(
    base_manifest.get("ref_memorization_fasta"),
    str(manifest_path),
    ("sprot_all_with_viral_ref.fasta", "sprot_nonviral_50_500.fasta"),
)
out_dir.mkdir(parents=True, exist_ok=True)

dplm2_jobs = [
    ("w72_dplm2_650m_uncond_a", canary_n if is_canary else 600),
    ("w72_dplm2_650m_uncond_b", canary_n if is_canary else 600),
    ("w72_dplm2_650m_uncond_soft_a", canary_n if is_canary else 600),
    ("w72_dplm2_650m_uncond_soft_b", canary_n if is_canary else 600),
]
for jtag, jn in dplm2_jobs:
    m_copy = dict(base_manifest)
    m_copy["q_length_pmf"] = {str(k): v for k, v in pmf_full.items()}
    m_copy["seeds"] = dict(base_manifest.get("seeds", {}))
    m_copy["seeds"]["DPLM-2"] = dplm2_seed_base
    m_copy["target_lengths"] = dict(base_manifest.get("target_lengths", {}))
    jseed = dplm2_seed_base + pilot_seed_offset(jtag)
    m_copy["target_lengths"]["DPLM-2"] = sample_target_lengths(pmf_full, jn, seed=jseed + 72)
    if ref_fa is not None and Path(ref_fa).exists():
        m_copy["ref_memorization_fasta"] = str(Path(ref_fa).resolve())
    dest = out_dir / f"{jtag}.json"
    dest.write_text(json.dumps(m_copy), encoding="utf-8")
    print(f"[Manifest] Prepared {dest.name}: N={jn} fresh v4.2 Q(L) lengths (seed={jseed + 72})")

# ZymCTRL: short-tail PMF (50-240aa) + interleaved disjoint shards of short-first EC pools
for pool_file, tags_n in (
    ("zymctrl_base_ecs_w72.json", [("w72_zymctrl_base_a", 200), ("w72_zymctrl_base_b", 200)]),
    ("zymctrl_fulldist_ecs_w72.json", [("w72_zymctrl_fulldist_a", 85), ("w72_zymctrl_fulldist_b", 85)]),
):
    ecs = json.loads((w72_inputs / pool_file).read_text(encoding="utf-8"))
    for s_i, (ztag, zn) in enumerate(tags_n):
        shard_ecs = [e for i, e in enumerate(ecs) if (i % len(tags_n)) == s_i]
        m_copy = dict(base_manifest)
        m_copy["q_length_pmf"] = {str(k): v for k, v in pmf_short.items()}
        m_copy["seeds"] = dict(base_manifest.get("seeds", {}))
        m_copy["seeds"]["ZymCTRL"] = zym_seed_base
        m_copy["zymctrl_ecs"] = shard_ecs
        if ref_fa is not None and Path(ref_fa).exists():
            m_copy["ref_memorization_fasta"] = str(Path(ref_fa).resolve())
        dest = out_dir / f"{ztag}.json"
        dest.write_text(json.dumps(m_copy), encoding="utf-8")
        lt200 = sum(1 for e in shard_ecs if int(e.get("median_len", 250)) < 200)
        print(f"[Manifest] Prepared {dest.name}: {len(shard_ecs):,} ECs (<200aa={lt200}, target_N={canary_n if is_canary else zn})")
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
  if [ "$W72_LIMIT" -gt 0 ] && [ "$n_targets" -gt "$W72_LIMIT" ]; then
    n_targets="$W72_LIMIT"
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

  local limit_flags=(--limit "$W72_LIMIT")
  if [ "${W72_STRATIFIED_LIMIT:-0}" -eq 1 ] && [ "$W72_LIMIT" -gt 0 ]; then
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
      --pdb-root "$W72_INPUTS" \
      --seed 2026720 \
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
    if [ "$rc" -eq 0 ] && [ "$model_arg" = "zymctrl" ] && [ "$got" -gt 0 ]; then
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
    # ---- 6 Structure cells (10 shards, allocated by esmfold_and_allocate_w71.py) ----
    w72_poet2_struct_*)
      run_matched_shard "$tag" "poet2_struct" "w72_poet2_struct" \
        "$STRUCT_INPUTS_DIR/struct_poet2_struct_w71_${sfx}.json" "$PY_POET2" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --temp 1.0 --top-p 0.95
      ;;
    w72_esm_if1_*)
      run_matched_shard "$tag" "esm_if1" "w72_esm_if1" \
        "$STRUCT_INPUTS_DIR/struct_esm_if1_w71_${sfx}.json" "$PY_DPLM2" \
        --temps 0.3 0.5 0.7
      ;;
    w72_dplm2_invfold_*)
      run_matched_shard "$tag" "dplm2_invfold" "w72_dplm2_invfold" \
        "$STRUCT_INPUTS_DIR/struct_dplm2_invfold_w71_${sfx}.json" "$PY_DPLM2" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:0.1" --temp 1.0
      ;;
    w72_esm3_*)
      run_matched_shard "$tag" "esm3" "w72_esm3" \
        "$STRUCT_INPUTS_DIR/struct_esm3_w71_${sfx}.json" "$PY_ESM3" \
        --temps 0.5 0.7 0.8
      ;;
    w72_saprot_*)
      run_matched_shard "$tag" "saprot" "w72_saprot" \
        "$STRUCT_INPUTS_DIR/struct_saprot_w71_${sfx}.json" "$PY_DPLM2" \
        --foldseek-bin "$FOLDSEEK_BIN" --temps 0.3 0.5 0.8
      ;;
    w72_proteinmpnn_*)
      run_matched_shard "$tag" "proteinmpnn" "w72_proteinmpnn" \
        "$STRUCT_INPUTS_DIR/struct_proteinmpnn_w71_${sfx}.json" "$PY_DPLM2" \
        --mpnn-repo "$MPNN_REPO" --mpnn-variant "v_48_020" --mpnn-sampling-temp 0.2 0.3 0.4
      ;;
    # ---- 3 Homolog cells (6 shards, component-safe) ----
    w72_poet2_homolog_*)
      run_matched_shard "$tag" "poet2_homolog" "w72_poet2_homolog" \
        "$W72_INPUTS/clusters_poet2_w72_${sfx}.json" "$PY_POET2" \
        --poet2-repo "$POET2_REPO" --poet2-ckpt "$POET2_CKPT" --temp 1.0 --top-p 0.95
      ;;
    w72_dayhoff_3b_homolog_*)
      run_matched_shard "$tag" "dayhoff_homolog" "w72_dayhoff_3b_homolog" \
        "$W72_INPUTS/clusters_dayhoff_w72_${sfx}.json" "$PY_DAYHOFF" \
        --dayhoff-id "microsoft/Dayhoff-3b-GR-HM-c" --temp 1.0 --top-p 0.95
      ;;
    w72_protmamba_qlfix_*)
      run_matched_shard "$tag" "protmamba" "w72_protmamba_qlfix" \
        "$W72_INPUTS/clusters_protmamba_w72_${sfx}.json" "$PY_DPLM2" \
        --protmamba-weights "$PROTMAMBA_WEIGHTS" --temp 0.92 --top-p 0.95 --protmamba-max-new-tokens 600
      ;;
    # ---- 2 DPLM-2 Unconditional Diversity cells (4 shards, exact on-policy protocols) ----
    w72_dplm2_650m_uncond_a|w72_dplm2_650m_uncond_b)
      run_uncond_shard "$tag" "w72_dplm2_650m_uncond" "$n" "$PY_DPLM2" "$DIFF_SCRIPT" "dplm2" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" --protocol base \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:0.1" --temp 1.0 --fresh-lengths
      ;;
    w72_dplm2_650m_uncond_soft_a|w72_dplm2_650m_uncond_soft_b)
      run_uncond_shard "$tag" "w72_dplm2_650m_uncond_soft" "$n" "$PY_DPLM2" "$DIFF_SCRIPT" "dplm2" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --dplm-src "$DPLM_SRC" --dplm2-id "airkingbd/dplm2_650m" --protocol base \
        --dplm2-steps 300 --dplm2-sampling-strategy "annealing@2.0:1.0" --temp 1.0 --fresh-lengths
      ;;
    # ---- 2 ZymCTRL Short-Tail + Fresh-EC cells (4 shards, reps_per_ec=6) ----
    w72_zymctrl_base_*)
      run_uncond_shard "$tag" "w72_zymctrl_base" "$n" "$PY_GPT" "$AR_SCRIPT" "zymctrl" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --temp 0.95 --top-k 9 --rep-penalty 1.2 --zymctrl-reps-per-ec 6 --fresh-lengths
      ;;
    w72_zymctrl_fulldist_*)
      run_uncond_shard "$tag" "w72_zymctrl_fulldist" "$n" "$PY_GPT" "$AR_SCRIPT" "zymctrl" \
        "$OUT_DIR/.manifests/${tag}.json" \
        --temp 1.0 --top-k 0 --rep-penalty 1.0 --zymctrl-reps-per-ec 6 --fresh-lengths
      ;;
    *)
      echo "[ERROR] Unknown Wave 7.2 job spec: $spec" >&2
      return 2
      ;;
  esac
}

rm -f "$FILT_DIR/_ALL_DONE"

# ---------------------------------------------------------------------------
# Phase 1: Dynamic multi-GPU work queue (13 cells / 24 shards)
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
  N_WORKERS="${W72_WORKERS:-$(( NUM_GPUS * WORKERS_PER_GPU ))}"
  [ "$N_WORKERS" -lt 1 ] && N_WORKERS=1
  [ "$N_WORKERS" -gt 8 ] && N_WORKERS=8

  if [ "$W72_CANARY" -eq 1 ]; then
    CN="$W72_UNCOND_CANARY_N"
    JOBS_SPEC=(
      "w72_dplm2_650m_uncond_a:${CN}"
      "w72_dplm2_650m_uncond_soft_a:${CN}"
      "w72_dayhoff_3b_homolog_a:0"
      "w72_poet2_struct_a:0"
      "w72_poet2_homolog_a:0"
      "w72_dplm2_invfold_a:0"
      "w72_esm3_a:0"
      "w72_protmamba_qlfix_a:0"
      "w72_esm_if1_a:0"
      "w72_saprot_a:0"
      "w72_proteinmpnn_a:0"
      "w72_zymctrl_base_a:${CN}"
      "w72_zymctrl_fulldist_a:${CN}"
    )
  else
    # Longest wall-clock first, staggering heavy DPLM-2 / Dayhoff-3B / PoET-2 / ESM-3 shards across GPUs
    JOBS_SPEC=(
      "w72_dplm2_650m_uncond_a:600"
      "w72_dplm2_650m_uncond_soft_a:600"
      "w72_poet2_struct_a:0"
      "w72_dayhoff_3b_homolog_a:0"
      "w72_dplm2_650m_uncond_b:600"
      "w72_dplm2_650m_uncond_soft_b:600"
      "w72_poet2_struct_b:0"
      "w72_dayhoff_3b_homolog_b:0"
      "w72_dplm2_invfold_a:0"
      "w72_dplm2_invfold_b:0"
      "w72_esm3_a:0"
      "w72_esm3_b:0"
      "w72_poet2_homolog_a:0"
      "w72_poet2_homolog_b:0"
      "w72_protmamba_qlfix_a:0"
      "w72_protmamba_qlfix_b:0"
      "w72_zymctrl_base_a:200"
      "w72_zymctrl_base_b:200"
      "w72_zymctrl_fulldist_a:85"
      "w72_zymctrl_fulldist_b:85"
      "w72_esm_if1_a:0"
      "w72_esm_if1_b:0"
      "w72_saprot_a:0"
      "w72_proteinmpnn_a:0"
    )
  fi

  QUEUE_DIR="$OUT_DIR/.queue"
  rm -rf "$QUEUE_DIR"
  mkdir -p "$QUEUE_DIR"
  printf '%s\n' "${JOBS_SPEC[@]}" > "$QUEUE_DIR/jobs.txt"
  echo "0" > "$QUEUE_DIR/cursor.txt"

  echo "=== [Wave 7.2 Phase 1] Starting dynamic queue (${#JOBS_SPEC[@]} shards / 13 cells, GPUs=$NUM_GPUS, min_vram=${MIN_GPU_MIB}MiB, workers=$N_WORKERS) at $(date -u +%FT%TZ) ==="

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
        w72_dplm2_*|w72_dayhoff_*|w72_esm3_*)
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

  echo "=== [Wave 7.2 Phase 1] Generation workers finished (failed_workers=$FAIL_WORKERS) at $(date -u +%FT%TZ) ==="
  if [ "$FAIL_WORKERS" -gt 0 ]; then
    echo "[ERROR] $FAIL_WORKERS Wave 7.2 worker(s) failed; aborting before shard merge." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# Phase 2: Merge shards into 13 canonical w72_<cell>.fasta files + v4.2-native filtering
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
    ("w72_poet2_struct", "PoET2", ["w72_poet2_struct_a.fasta", "w72_poet2_struct_b.fasta"]),
    ("w72_esm_if1", "ESM-IF1", ["w72_esm_if1_a.fasta", "w72_esm_if1_b.fasta"]),
    ("w72_dplm2_invfold", "DPLM2", ["w72_dplm2_invfold_a.fasta", "w72_dplm2_invfold_b.fasta"]),
    ("w72_esm3", "ESM-3_Open", ["w72_esm3_a.fasta", "w72_esm3_b.fasta"]),
    ("w72_saprot", "Saprot", ["w72_saprot_a.fasta"]),
    ("w72_proteinmpnn", "ProteinMPNN", ["w72_proteinmpnn_a.fasta"]),
    ("w72_poet2_homolog", "PoET2", ["w72_poet2_homolog_a.fasta", "w72_poet2_homolog_b.fasta"]),
    ("w72_dayhoff_3b_homolog", "Dayhoff", ["w72_dayhoff_3b_homolog_a.fasta", "w72_dayhoff_3b_homolog_b.fasta"]),
    ("w72_protmamba_qlfix", "ProtMamba", ["w72_protmamba_qlfix_a.fasta", "w72_protmamba_qlfix_b.fasta"]),
    ("w72_dplm2_650m_uncond", "DPLM2", ["w72_dplm2_650m_uncond_a.fasta", "w72_dplm2_650m_uncond_b.fasta"]),
    ("w72_dplm2_650m_uncond_soft", "DPLM2", ["w72_dplm2_650m_uncond_soft_a.fasta", "w72_dplm2_650m_uncond_soft_b.fasta"]),
    ("w72_zymctrl_base", "ZymCTRL", ["w72_zymctrl_base_a.fasta", "w72_zymctrl_base_b.fasta"]),
    ("w72_zymctrl_fulldist", "ZymCTRL", ["w72_zymctrl_fulldist_a.fasta", "w72_zymctrl_fulldist_b.fasta"]),
]

total_merged = 0
for cell_name, prefix, shard_names in SHARD_GROUPS:
    merged_out = out_dir / f"{cell_name}.fasta"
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
    raise RuntimeError("0 total Wave 7.2 sequences merged across all 13 cells!")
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
[ -x "$MMSEQS_BIN" ] || { echo "[ERROR] mmseqs binary not found" >&2; exit 1; }

BASE_NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_all_with_viral_ref.fasta}"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_all_with_viral_ref.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
NAT_12K_REF="${NAT_12K_REF:-$ROUND2_DIR/natural_strata_12k.fasta}"
NAT_AUX_V26_REF="${NAT_AUX_V26_REF:-$ROUND2_DIR/natural_aux_hardmine_v26.fasta}"
VIRAL_SPROT_REF="${VIRAL_SPROT_REF:-$ROUND2_DIR/.natural_build/viral_ref_sprot_clean.fasta}"
[ -f "$VIRAL_SPROT_REF" ] || VIRAL_SPROT_REF="$ROUND2_DIR/.natural_build/sprot_viral_holdout_ref.fasta"
W72_TARGET_NATS="${W72_TARGET_NATS:-$W72_INPUTS/w72_target_nats.fasta}"
W72_V4_COMPS="${W72_V4_COMPS:-$W72_INPUTS/w72_v4_active_comps.fasta.gz}"

COMBINED_NAT_REF="$OUT_DIR/.combined_nat_ref.fa"
"$MAIN_PY" - "$BASE_NAT_REF" "$NAT_12K_REF" "$NAT_AUX_V26_REF" "$VIRAL_SPROT_REF" "$W72_INPUTS" "$ROUND2_DIR" "$COMBINED_NAT_REF" <<'PY' || exit 1
import gzip, json, sys
from pathlib import Path
round2_dir = Path(sys.argv[6]).resolve()
sys.path.insert(0, str(round2_dir))
from common import parse_fasta

w72_dir = Path(sys.argv[5]).resolve()
out_path = Path(sys.argv[7]).resolve()

def iter_fasta_any(path: Path):
    if path.suffix == ".gz":
        hdr, chunks = None, []
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as gfh:
            for line in gfh:
                s = line.strip()
                if not s: continue
                if s.startswith(">"):
                    if hdr is not None: yield hdr, "".join(chunks)
                    hdr = s[1:].strip(); chunks = []
                else: chunks.append(s)
            if hdr is not None: yield hdr, "".join(chunks)
    else:
        yield from parse_fasta(path)

seen = set()
written = 0
with open(out_path, "w", encoding="utf-8") as out:
    for src in sys.argv[1:5]:
        p = Path(src)
        if not p.is_file(): continue
        for hdr, seq in parse_fasta(p):
            if seq and seq not in seen:
                seen.add(seq); written += 1; out.write(f">{hdr}\n{seq}\n")
    for fn in ("w72_target_nats.fasta", "w72_sibling_homologs_ref.fasta.gz"):
        p = w72_dir / fn
        if p.is_file():
            for hdr, seq in iter_fasta_any(p):
                if seq and seq not in seen:
                    seen.add(seq); written += 1; out.write(f">{hdr}\n{seq}\n")
print(f"[W72-NatRef] Built combined reference ({written:,} unique seqs) -> {out_path}")
PY

MMSEQS_THREADS="${MMSEQS_THREADS:-12}"

echo "=== [Wave 7.2 Eval 1/3] Running MMseqs2 identity_filter.py (<0.90 near-natural) ==="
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

echo "=== [Wave 7.2 Eval 2/3] Filtering near-natural sequences (<0.90) -> $STAGE_NAT90_DIR ==="
"$MAIN_PY" -u "$ROUND2_DIR/filter_identity.py" \
  --syn-dir "$OUT_DIR" \
  --flagged "$OUT_DIR/identity_filter_report.txt.flagged.tsv" \
  --out-dir "$STAGE_NAT90_DIR" \
  --max-near-nat-id 0.90 > "$FILT_DIR/_filter_near_nat90.log" 2>&1 || {
    rm -rf "$STAGE_NAT90_DIR" "$COMBINED_NAT_REF"
    echo "[ERROR] filter_identity.py failed; see $FILT_DIR/_filter_near_nat90.log" >&2
    exit 1
  }

echo "=== [Wave 7.2 Eval 3/3] v4.2-native filtering (<0.90 subdomain, c30 viral scrub, zero-bridging component guard, dedup & pair confirmation) -> $FILT_DIR ==="
"$MAIN_PY" - "$STAGE_NAT90_DIR" "$FILT_DIR" "$OUT_DIR" "$ROUND2_DIR" "$BASE_DIR" "$MMSEQS_BIN" "$MMSEQS_THREADS" "$VIRAL_SPROT_REF" "$COMBINED_NAT_REF" "$W72_TARGET_NATS" "$W72_V4_COMPS" <<'PY' || { rm -rf "$STAGE_NAT90_DIR" "$COMBINED_NAT_REF"; exit 1; }
from __future__ import annotations

import csv, gzip, hashlib, os, re, shutil, subprocess, sys, tempfile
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
viral_ref_path = Path(sys.argv[8]).resolve()
combined_nat_ref_path = Path(sys.argv[9]).resolve()
w72_target_nats_path = Path(sys.argv[10]).resolve()
w72_v4_comps_path = Path(sys.argv[11]).resolve()

sys.path.insert(0, str(round2_dir))
from common import is_valid_synthetic_seq, parse_fasta

def seq_sha256(s: str) -> str:
    return hashlib.sha256(s.strip().upper().encode("utf-8")).hexdigest()

MATCHED_CELL_MAP: Dict[str, Tuple[str, str, str]] = {
    "w72_poet2_struct": ("poet2_struct", "structure", "pdb"),
    "w72_esm_if1": ("ESM-IF1", "structure", "pdb"),
    "w72_dplm2_invfold": ("dplm2_650m_invfold", "structure", "pdb"),
    "w72_esm3": ("ESM-3_Open", "structure", "pdb"),
    "w72_saprot": ("Saprot", "structure", "pdb"),
    "w72_proteinmpnn": ("ProteinMPNN", "structure", "pdb"),
    "w72_poet2_homolog": ("poet2_homolog", "homolog", "ctx"),
    "w72_dayhoff_3b_homolog": ("dayhoff_3b_homolog", "homolog", "ctx"),
    "w72_protmamba_qlfix": ("protmamba_qlfix", "homolog", "ctx"),
}
UNCOND_CELL_MAP: Dict[str, str] = {
    "w72_dplm2_650m_uncond": "dplm2_650m_uncond",
    "w72_dplm2_650m_uncond_soft": "dplm2_650m_uncond_soft",
    "w72_zymctrl_base": "zymctrl_base",
    "w72_zymctrl_fulldist": "zymctrl_fulldist",
}

# Target natural map: aid -> (nat_seq, nat_sha, stratum, acc, comp_id, wave)
target_nat_map: Dict[str, Tuple[str, str, str, str, int, str]] = {}
for hdr, seq in parse_fasta(w72_target_nats_path):
    su = seq.strip().upper()
    aid = hdr.split()[0]
    m_st = re.search(r"stratum=(\S+)", hdr)
    m_acc = re.search(r"acc=(\S+)", hdr)
    m_cid = re.search(r"comp_id=(\d+)", hdr)
    m_wv = re.search(r"wave=(\S+)", hdr)
    target_nat_map[aid] = (
        su, seq_sha256(su),
        m_st.group(1) if m_st else "Unknown",
        m_acc.group(1) if m_acc else aid,
        int(m_cid.group(1)) if m_cid else -1,
        m_wv.group(1) if m_wv else "v4_bg_nat",
    )

# Exact forbidden set: all naturals + all prior Waves 1-7.1 synthetics
exact_forb: Set[str] = {v[0] for v in target_nat_map.values()}
for root_c in (base_dir, round2_dir.parent):
    for dname in (
        "sequences", "sequences_round2", "sequences_wave3",
        "sequences_wave4_filtered", "sequences_wave5_filtered",
        "sequences_wave55_filtered", "sequences_wave6_filtered",
        "sequences_wave7_filtered", "sequences_wave71_filtered",
    ):
        sd = root_c / dname
        if sd.is_dir():
            for fp in sorted(sd.glob("*.fasta")):
                for _, s in parse_fasta(fp):
                    exact_forb.add(s.strip().upper())

records: List[Tuple[str, str, Optional[str], str, str]] = []
raw_counts: Counter[str] = Counter()
seen_w72: Set[str] = set()
q_counter = 0

for fp in sorted(stage_dir.glob("w72_*.fasta")):
    w72_cell = fp.stem
    is_matched = w72_cell in MATCHED_CELL_MAP
    if not is_matched and w72_cell not in UNCOND_CELL_MAP:
        continue
    recs = parse_fasta(fp)
    raw_counts[w72_cell] = len(recs)
    for hdr, raw_seq in recs:
        seq = raw_seq.strip().upper()
        if not is_valid_synthetic_seq(seq) or seq in exact_forb or seq in seen_w72:
            continue
        aid: Optional[str] = None
        if is_matched:
            m_aid = re.search(r"(?:^|\s)aux_id=(\S+)", hdr)
            if not m_aid or m_aid.group(1) not in target_nat_map:
                continue
            aid = m_aid.group(1)
        seen_w72.add(seq)
        q_counter += 1
        records.append((f"w72q_{q_counter}", w72_cell, aid, hdr, seq))

print(f"[W72Filter] Loaded {len(records):,} unique valid <0.90-nat candidates across {len(raw_counts)} cells.")
if not records:
    raise RuntimeError("0 Wave 7.2 candidates survived initial quality/exact-dedup gate.")

tmp_root = Path(tempfile.mkdtemp(prefix="w72_postfilt_"))
try:
    def _write_q(recs_in, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as qfh:
            for qid, _, _, _, seq in recs_in:
                qfh.write(f">{qid}\n{seq}\n")

    q_fa = tmp_root / "w72_q.fa"
    _write_q(records, q_fa)

    # 1. Subdomain / high-sensitivity >=90%-ID guard against combined natural/prompt DB
    nat90_tsv = tmp_root / "nat90_sub.tsv"
    subprocess.run(
        [
            mmseqs_bin, "easy-search", str(q_fa), str(combined_nat_ref_path),
            str(nat90_tsv), str(tmp_root / "scr_nat90"),
            "-s", "7.5", "-e", "1e-3", "--min-seq-id", "0.90", "--max-seqs", "1000",
            "--format-output", "query,target,fident,qcov,tcov",
            "--threads", str(threads), "-v", "0",
        ],
        check=True,
    )
    flagged_nat90: Set[str] = set()
    if nat90_tsv.is_file():
        with open(nat90_tsv, "r", encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 5:
                    fid = float(p[2]) / (100.0 if float(p[2]) > 1.0 else 1.0)
                    if fid >= 0.90 and max(float(p[3]), float(p[4])) >= 0.80:
                        flagged_nat90.add(p[0])
    print(f"  [Subdomain >=90%-ID Guard] Dropped {len(flagged_nat90):,} seqs.")
    records = [r for r in records if r[0] not in flagged_nat90]
    _write_q(records, q_fa)

    # 2. Symmetric c30_e5e2 viral scrub vs viral_ref_sprot_clean.fasta (both fwd & rev)
    flagged_viral: Set[str] = set()
    if viral_ref_path.is_file():
        for direction, qa, ta, q_col in (("fwd", q_fa, viral_ref_path, 0), ("rev", viral_ref_path, q_fa, 1)):
            v_tsv = tmp_root / f"viral_{direction}.tsv"
            subprocess.run(
                [
                    mmseqs_bin, "easy-search", str(qa), str(ta), str(v_tsv), str(tmp_root / f"scr_v_{direction}"),
                    "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.25", "-c", "0.30", "--cov-mode", "2",
                    "--max-seqs", "100", "--format-output", "query,target,fident,qcov,tcov",
                    "--threads", str(threads), "-v", "0",
                ],
                check=True,
            )
            if v_tsv.is_file():
                with open(v_tsv, "r", encoding="utf-8") as fh:
                    for line in fh:
                        p = line.rstrip("\n").split("\t")
                        if len(p) >= 5 and max(float(p[3]), float(p[4])) >= 0.30:
                            flagged_viral.add(p[q_col])
    print(f"  [Viral c30_e5e2 Guard] Dropped {len(flagged_viral):,} viral hits.")
    records = [r for r in records if r[0] not in flagged_viral]

    # 3. Component-safe zero-bridging guard for matched cells against all active v4.2 components
    matched_recs = [r for r in records if r[1] in MATCHED_CELL_MAP]
    uncond_recs = [r for r in records if r[1] in UNCOND_CELL_MAP]
    flagged_bridge: Set[str] = set()
    if matched_recs and w72_v4_comps_path.is_file():
        mq_fa = tmp_root / "w72_matched_q.fa"
        _write_q(matched_recs, mq_fa)
        v4_plain_fa = tmp_root / "v4_comps.fa"
        with gzip.open(w72_v4_comps_path, "rt", encoding="utf-8") as gfh, open(v4_plain_fa, "w", encoding="utf-8") as ofh:
            shutil.copyfileobj(gfh, ofh)
        own_comp_by_qid = {r[0]: target_nat_map[r[2]][4] for r in matched_recs if r[2] is not None}
        br_tsv = tmp_root / "bridge_check.tsv"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(mq_fa), str(v4_plain_fa), str(br_tsv), str(tmp_root / "scr_br"),
                "-s", "7.5", "-e", "1e-2", "--min-seq-id", "0.25", "-c", "0.50", "--cov-mode", "2",
                "--max-seqs", "200", "--format-output", "query,target,fident,evalue,qcov,tcov",
                "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )
        if br_tsv.is_file():
            with open(br_tsv, "r", encoding="utf-8") as fh:
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 6:
                        continue
                    qid = p[0]
                    m_c = re.search(r"_c(\d+)$", p[1])
                    if not m_c:
                        continue
                    t_comp = int(m_c.group(1))
                    if t_comp == own_comp_by_qid.get(qid, -999):
                        continue
                    fid, ev, qc, tc = float(p[2]), float(p[3]), float(p[4]), float(p[5])
                    if fid > 1.0:
                        fid /= 100.0
                    if fid >= 0.25 and (min(qc, tc) >= 0.50 or fid >= 0.50 or (fid >= 0.30 and ev <= 1e-15)):
                        flagged_bridge.add(qid)
        print(f"  [Component Zero-Bridging Guard] Dropped {len(flagged_bridge):,}/{len(matched_recs):,} matched seqs hitting another v4.2 component.")

    surv_eval = [r for r in matched_recs if r[0] not in flagged_bridge] + uncond_recs
    if not surv_eval:
        raise RuntimeError("0 Wave 7.2 sequences survived filtering.")

    # 4. Internal <0.90 (-c 0.80 --cov-mode 0) dedup
    surv_fa = tmp_root / "w72_surv.fa"
    _write_q(surv_eval, surv_fa)
    clu_pref = tmp_root / "w72_clu90"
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
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                rep_qids.add(p[0])
    surv_dedup = [r for r in surv_eval if r[0] in rep_qids]
    print(f"  [Internal <90% Dedup] {len(surv_eval):,} -> {len(surv_dedup):,} cluster reps.")

    # 5. Authoritative pair confirmation for the 9 matched cells
    matched_surv = [r for r in surv_dedup if r[1] in MATCHED_CELL_MAP and r[2] is not None]
    uncond_surv = [r for r in surv_dedup if r[1] in UNCOND_CELL_MAP]

    mm_pair_hit: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
    if matched_surv:
        dedup_fa = tmp_root / "w72_matched_dedup.fa"
        _write_q(matched_surv, dedup_fa)
        used_aids = sorted({r[2] for r in matched_surv if r[2] is not None})
        tnat_fa = tmp_root / "target_nats.fa"
        with open(tnat_fa, "w", encoding="utf-8") as nfh:
            for aid in used_aids:
                nfh.write(f">{aid}\n{target_nat_map[aid][0]}\n")
        pair_tsv = tmp_root / "pair_confirm.tsv"
        subprocess.run(
            [
                mmseqs_bin, "easy-search", str(dedup_fa), str(tnat_fa), str(pair_tsv), str(tmp_root / "scr_pair"),
                "-s", "7.5", "-e", "5e-2", "--min-seq-id", "0.20", "--max-seqs", "5000",
                "--format-output", "query,target,fident,qcov,tcov", "--threads", str(threads), "-v", "0",
            ],
            check=True,
        )
        if pair_tsv.is_file():
            with open(pair_tsv, "r", encoding="utf-8") as pfh:
                for line in pfh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) < 5:
                        continue
                    qid, aid = p[0], p[1]
                    fid, qcov, tcov = float(p[2]), float(p[3]), float(p[4])
                    if fid > 1.0:
                        fid /= 100.0
                    prev = mm_pair_hit.get((qid, aid))
                    if prev is None or fid > prev[0]:
                        mm_pair_hit[(qid, aid)] = (fid, qcov, tcov)

    confirmed_by_cell: Dict[str, List[Tuple[str, str, str, float]]] = defaultdict(list)
    drift_by_cell: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    confirmed_by_stratum: Counter[str] = Counter()

    for qid, w72_cell, aid, hdr, seq in matched_surv:
        assert aid is not None
        canon_cell, cond_kind, _ = MATCHED_CELL_MAP[w72_cell]
        nat_seq, _, nat_st, _, _, _ = target_nat_map[aid]
        mm_hit = mm_pair_hit.get((qid, aid))
        if cond_kind == "structure":
            if len(seq) == len(nat_seq):
                bb_rec = sum(a == b for a, b in zip(seq, nat_seq)) / len(nat_seq)
                eff_fid = max(bb_rec, mm_hit[0] if mm_hit else 0.0)
                if 0.0 <= bb_rec < 0.90:
                    confirmed_by_cell[w72_cell].append((aid, hdr, seq, eff_fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w72_cell].append((hdr, seq))
        else:
            if mm_hit is not None:
                fid, qcov, tcov = mm_hit
                if 0.25 <= fid < 0.90 and min(qcov, tcov) >= 0.50:
                    confirmed_by_cell[w72_cell].append((aid, hdr, seq, fid))
                    confirmed_by_stratum[nat_st] += 1
                    continue
            drift_by_cell[w72_cell].append((hdr, seq))

    uncond_by_cell: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for _, w72_cell, _, hdr, seq in uncond_surv:
        uncond_by_cell[w72_cell].append((hdr, seq))

    filt_dir.mkdir(parents=True, exist_ok=True)
    drift_dir = raw_out_dir / "unmatched_drift"
    drift_dir.mkdir(parents=True, exist_ok=True)

    nat_sha_counts: Counter[str] = Counter()
    for rows_c in confirmed_by_cell.values():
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
    pairs_out_tsv = filt_dir / "w72_matched_pairs.tsv"
    summary_lines = [
        "=== Wave 7.2 Matched-Family Cells (9 cells) ===",
        f"{'Cell':<28} | {'Staged90':>8} | {'Confirmed':>9} | {'Drift':>6}",
        "-" * 60,
    ]
    total_confirmed = 0
    total_drift = 0
    with open(pairs_out_tsv, "w", encoding="utf-8", newline="\n") as tfh:
        tw = csv.DictWriter(tfh, fieldnames=pair_cols, delimiter="\t", lineterminator="\n")
        tw.writeheader()
        for w72_cell in MATCHED_CELL_MAP.keys():
            canon_cell, cond_kind, tmpl_kind = MATCHED_CELL_MAP[w72_cell]
            c_rows = confirmed_by_cell.get(w72_cell, [])
            d_rows = drift_by_cell.get(w72_cell, [])
            out_fa = filt_dir / f"{w72_cell}.fasta"
            with open(out_fa, "w", encoding="utf-8", newline="\n") as ofh:
                for syn_idx, (aid, hdr, seq, fid) in enumerate(c_rows):
                    ofh.write(f">{hdr}\n{seq}\n")
                    nat_seq, nat_sha, nat_st, nat_acc, _cid, nat_wave = target_nat_map[aid]
                    k_sh = nat_sha_counts[nat_sha]
                    in_aux26 = 1 if nat_wave == "aux26" else 0
                    tw.writerow({
                        "wave": "wave72",
                        "cell": canon_cell,
                        "conditioning": cond_kind,
                        "syn_fasta": f"{filt_dir.name}/{w72_cell}.fasta",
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
                        "nat_source": nat_wave,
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
                with open(drift_dir / f"{w72_cell}_drift.fasta", "w", encoding="utf-8", newline="\n") as dfh:
                    for hdr, seq in d_rows:
                        dfh.write(f">{hdr}\n{seq}\n")
            total_confirmed += len(c_rows)
            total_drift += len(d_rows)
            summary_lines.append(
                f"{w72_cell:<28} | {raw_counts.get(w72_cell, 0):>8} | {len(c_rows):>9} | {len(d_rows):>6}"
            )

    summary_lines.append("-" * 60)
    matched_staged = sum(raw_counts.get(c, 0) for c in MATCHED_CELL_MAP)
    summary_lines.append(f"{'MATCHED TOTAL':<28} | {matched_staged:>8} | {total_confirmed:>9} | {total_drift:>6}")
    summary_lines.append("")
    summary_lines.append("Confirmed Wave 7.2 1:1 Matched-Family Pairs by Stratum:")
    for st in ("Post2021_Temporal", "Excised_Domains", "DarkMatter_Metagenomic", "Pre2021_InDist"):
        if confirmed_by_stratum.get(st, 0) > 0:
            summary_lines.append(f"  {st:<26}: {confirmed_by_stratum[st]:>6,d}")

    summary_lines.extend([
        "",
        "=== Wave 7.2 Uncond/ZymCTRL Targeted Cells (4 cells) ===",
        f"{'Cell':<28} | {'Staged90':>8} | {'Clean':>9}",
        "-" * 51,
    ])
    total_uncond = 0
    for w72_cell in UNCOND_CELL_MAP.keys():
        u_rows = uncond_by_cell.get(w72_cell, [])
        out_fa = filt_dir / f"{w72_cell}.fasta"
        with open(out_fa, "w", encoding="utf-8", newline="\n") as ofh:
            for hdr, seq in u_rows:
                ofh.write(f">{hdr}\n{seq}\n")
        total_uncond += len(u_rows)
        summary_lines.append(
            f"{w72_cell:<28} | {raw_counts.get(w72_cell, 0):>8} | {len(u_rows):>9}"
        )
    uncond_staged = sum(raw_counts.get(c, 0) for c in UNCOND_CELL_MAP)
    summary_lines.append("-" * 51)
    summary_lines.append(f"{'UNCOND/ZYM TOTAL':<28} | {uncond_staged:>8} | {total_uncond:>9}")
    summary_lines.append("")
    summary_lines.append(
        f"GRAND TOTAL (13 cells): {total_confirmed + total_uncond:,} clean filtered Wave 7.2 sequences "
        f"({total_confirmed:,} matched + {total_uncond:,} uncond/zymctrl)"
    )

    summary_txt = "\n".join(summary_lines) + "\n"
    print("\n" + summary_txt)
    (filt_dir / "wave72_filter_summary.txt").write_text(summary_txt, encoding="utf-8")
    if (total_confirmed + total_uncond) == 0:
        raise RuntimeError("0 clean Wave 7.2 sequences produced!")
finally:
    shutil.rmtree(tmp_root, ignore_errors=True)
PY
rm -rf "$STAGE_NAT90_DIR" "$COMBINED_NAT_REF"

echo "=== WAVE 7.2 TARGETED GENERATION & VERIFICATION COMPLETE AT $(date -u +%FT%TZ) ==="
touch "$FILT_DIR/_ALL_DONE"
