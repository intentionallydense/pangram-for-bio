#!/usr/bin/env bash
# Wave 5.5 big hard-generator oversampling + MMseqs2 <0.90 identity filtering driver.
# Uses a dynamic multi-GPU work queue ordered longest-first across 19 jobs (13 target hard cells).
set -uo pipefail

ROUND2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$HOME/plm_gen}"
ENV_ROOT="${ENV_ROOT:-$BASE_DIR/envs}"
MAIN_PY="${MAIN_PY:-$ENV_ROOT/dplm2_env/bin/python}"
[ -x "$MAIN_PY" ] || MAIN_PY="${PY_GPT:-python3}"

export PY_GPT="${PY_GPT:-$MAIN_PY}"
export PY_EVO="${PY_EVO:-$ENV_ROOT/dplm2_env/bin/python}"
export PY_DPLM2="${PY_DPLM2:-$ENV_ROOT/dplm2_env/bin/python}"
export PY_POET2="${PY_POET2:-$ENV_ROOT/poet2_env/bin/python}"
export PY_PROGEN3="${PY_PROGEN3:-$ENV_ROOT/progen3_env/bin/python}"
export PY_DAYHOFF="${PY_DAYHOFF:-$ENV_ROOT/dayhoff_env/bin/python}"

export OUT_DIR="${OUT_DIR:-$BASE_DIR/sequences_wave55}"
export FILT_DIR="${FILT_DIR:-$BASE_DIR/sequences_wave55_filtered}"
export MANIFEST="${MANIFEST:-$BASE_DIR/inputs_round2/manifest.json}"
export W55_INPUTS="${W55_INPUTS:-$BASE_DIR/inputs_round2/wave55}"
[ -d "$W55_INPUTS" ] || W55_INPUTS="$ROUND2_DIR/inputs_cache/wave55"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$OUT_DIR" "$OUT_DIR/logs" "$FILT_DIR"

NUM_GPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
[ "${NUM_GPUS:-0}" -lt 1 ] && NUM_GPUS=1

# Min GPU VRAM in MiB to decide 1 vs 2 concurrent workers per GPU (>=44GB cards safely host 2 heavy PLMs)
MIN_GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -n 1 || echo 24000)
if [ "${MIN_GPU_MIB:-24000}" -ge 44000 ]; then
  WORKERS_PER_GPU=2
else
  WORKERS_PER_GPU=1
fi
N_WORKERS="${W55_WORKERS:-$(( NUM_GPUS * WORKERS_PER_GPU ))}"
if [ "$NUM_GPUS" -ge 2 ] || [ "${MIN_GPU_MIB:-24000}" -ge 44000 ]; then
  [ "$N_WORKERS" -lt 2 ] && N_WORKERS=2
else
  [ "$N_WORKERS" -lt 1 ] && N_WORKERS=1
fi
[ "$N_WORKERS" -gt 8 ] && N_WORKERS=8

# Ordered longest wall-clock first (every heavy job sharded <= ~75m) with heavy sibling shards interleaved.
# EvoDiff shards sit after the initial wave of PoET-2/Dayhoff/ProGen jobs so background Zenodo Range-resume
# finishes with zero GPU idle time.
JOBS_SPEC=(
  "w55_poet2_homolog_a:360"
  "w55_poet2_struct_a:300"
  "w55_poet2_homolog_b:360"
  "w55_dayhoff_3b_homolog:830"
  "w55_poet2_struct_b:300"
  "w55_poet2_homolog_c:360"
  "w55_progen2_large_fulldist_a:550"
  "w55_dayhoff_170m_fulldist:2000"
  "w55_poet2_fulldist_a:1250"
  "w55_progen2_large_fulldist_b:550"
  "w55_progen3_762m_fulldist:1400"
  "w55_poet2_fulldist_b:1250"
  "w55_evodiff_640m_a:1250"
  "w55_esm_if1:1400"
  "w55_evodiff_640m_b:1250"
  "w55_pg2_fulldist:2000"
  "w55_protmamba_qlfix:800"
  "w55_rita_xl_fulldist:1400"
  "w55_zymctrl_fulldist:500"
)

QUEUE_DIR="$OUT_DIR/.queue"
rm -rf "$QUEUE_DIR"
mkdir -p "$QUEUE_DIR"
printf '%s\n' "${JOBS_SPEC[@]}" > "$QUEUE_DIR/jobs.txt"
echo "0" > "$QUEUE_DIR/cursor.txt"

echo "=== [Wave 5.5] Starting dynamic queue (${#JOBS_SPEC[@]} jobs, GPUs=$NUM_GPUS, min_vram=${MIN_GPU_MIB}MiB, workers=$N_WORKERS) at $(date -u +%FT%TZ) ==="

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
    if [[ "$cell" == *_[abc] ]]; then
      local base_cell="${cell%_[abc]}"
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
    if [[ "$cell" == w55_evodiff_* ]]; then
      local oaar_tar="${OAAR_CKPT_DIR:-${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints}/oaar-640M.tar"
      while [ "$(stat -c%s "$oaar_tar" 2>/dev/null || echo 0)" != "7716114912" ]; do
        if [ -f "$BASE_DIR/.oaar_640m.failed" ]; then
          echo "[Worker $wid GPU=$gpu_id] ERROR: background oaar-640M.tar download failed" >&2
          return 1
        fi
        echo "[Worker $wid GPU=$gpu_id] Waiting 20s for verified oaar-640M.tar..."
        sleep 20
      done
    fi
    echo "[Worker $wid GPU=$gpu_id] Starting $cell (N=$n) at $(date -u +%FT%TZ)"
    if ! bash "$ROUND2_DIR/run_pilot.sh" "$cell" "$n"; then
      echo "[Worker $wid GPU=$gpu_id] ERROR on $cell (N=$n)" >&2
      rc=1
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

echo "=== [Wave 5.5] Generation workers finished (failed_workers=$FAIL_WORKERS) at $(date -u +%FT%TZ) ==="
if [ "$FAIL_WORKERS" -gt 0 ]; then
  echo "[ERROR] $FAIL_WORKERS Wave 5.5 generation worker(s) reported errors; aborting before shard merge." >&2
  exit 1
fi

# Merge all sharded Wave-5.5 FASTAs into their 13 canonical cell files (archiving raw shards non-destructively)
"$MAIN_PY" - <<PY || exit 1
from pathlib import Path
import shutil
import sys
sys.path.insert(0, "$ROUND2_DIR")
from common import parse_fasta, is_valid_synthetic_seq

out_dir = Path("$OUT_DIR")
shard_archive = out_dir / ".shards"
shard_archive.mkdir(parents=True, exist_ok=True)
SHARD_GROUPS = [
    ("w55_poet2_homolog", "PoET2", ["w55_poet2_homolog_a.fasta", "w55_poet2_homolog_b.fasta", "w55_poet2_homolog_c.fasta"]),
    ("w55_poet2_struct", "PoET2", ["w55_poet2_struct_a.fasta", "w55_poet2_struct_b.fasta"]),
    ("w55_poet2_fulldist", "PoET2", ["w55_poet2_fulldist_a.fasta", "w55_poet2_fulldist_b.fasta"]),
    ("w55_evodiff_640m", "EvoDiff", ["w55_evodiff_640m_a.fasta", "w55_evodiff_640m_b.fasta"]),
    ("w55_progen2_large_fulldist", "ProGen2", ["w55_progen2_large_fulldist_a.fasta", "w55_progen2_large_fulldist_b.fasta"]),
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
                # Normalize shard cell=<tag>_a -> cell=<tag>
                meta = meta.replace(f"cell={cell_name}_a", f"cell={cell_name}")
                meta = meta.replace(f"cell={cell_name}_b", f"cell={cell_name}")
                meta = meta.replace(f"cell={cell_name}_c", f"cell={cell_name}")
                merged.append((meta, seq))
    if not merged:
        raise RuntimeError(f"0 valid sequences after merging shards for {cell_name}")
    with open(merged_out, "w", encoding="utf-8") as fh:
        for i, (meta, seq) in enumerate(merged, 1):
            fh.write(f">{prefix}_{i:04d} {meta}\n{seq}\n")
    print(f"[Merge] Wrote {len(merged)} deduplicated sequences -> {merged_out}")
    for fp in shard_paths:
        shutil.move(str(fp), str(shard_archive / fp.name))
PY

EXPECTED_CELLS=(
  w55_poet2_fulldist
  w55_evodiff_640m
  w55_poet2_homolog
  w55_dayhoff_170m_fulldist
  w55_dayhoff_3b_homolog
  w55_pg2_fulldist
  w55_zymctrl_fulldist
  w55_rita_xl_fulldist
  w55_progen3_762m_fulldist
  w55_progen2_large_fulldist
  w55_protmamba_qlfix
  w55_poet2_struct
  w55_esm_if1
)

missing=0
for cell in "${EXPECTED_CELLS[@]}"; do
  fasta="$OUT_DIR/$cell.fasta"
  if [ -f "$fasta" ]; then
    cnt=$(grep -c '^>' "$fasta" 2>/dev/null || true)
    cnt="${cnt:-0}"
    if [ "$cnt" -lt 100 ]; then
      echo "  [SHORT] $cell.fasta ($cnt seqs < 100 minimum)" >&2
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
  echo "[ERROR] $missing/13 expected Wave 5.5 raw FASTAs missing or under-populated; aborting before MMseqs2" >&2
  exit 1
fi

BASE_NAT_REF="${NAT_REF:-$BASE_DIR/inputs_round2/sprot_all_with_viral_ref.fasta}"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_all_with_viral_ref.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$BASE_DIR/inputs_round2/sprot_nonviral_50_500.fasta"
[ -f "$BASE_NAT_REF" ] || BASE_NAT_REF="$ROUND2_DIR/inputs_cache/sprot_nonviral_50_500.fasta"
NAT_12K_REF="$ROUND2_DIR/natural_strata_12k.fasta"
# IMPORTANT: keep extension `.fa` (not `.fasta`) so `identity_filter.py`'s `syn_dir.glob("*.fasta")` skips it!
COMBINED_NAT_REF="$OUT_DIR/.combined_nat_ref.fa"

"$MAIN_PY" - "$BASE_NAT_REF" "$NAT_12K_REF" "$COMBINED_NAT_REF" <<'PY' || exit 1
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[2]).resolve().parent))
from common import parse_fasta

seen = set()
written = 0
with open(sys.argv[3], "w", encoding="utf-8") as out:
    for src in (sys.argv[1], sys.argv[2]):
        p = Path(src)
        if not p.is_file():
            continue
        for hdr, seq in parse_fasta(p):
            if seq not in seen:
                seen.add(seq)
                written += 1
                out.write(f">{hdr}\n{seq}\n")
if written < 10000:
    raise RuntimeError(f"Combined natural reference unexpectedly small: {written} seqs")
print(f"[NatRef] Built combined natural reference ({written:,} unique seqs) -> {sys.argv[3]}")
PY

MMSEQS_BIN="${MMSEQS_BIN:-$(command -v mmseqs || echo /usr/local/bin/mmseqs)}"

if [ ! -x "$MMSEQS_BIN" ]; then
  rm -f "$COMBINED_NAT_REF"
  echo "[ERROR] mmseqs binary not found at $MMSEQS_BIN; cannot run identity filtering" >&2
  exit 1
fi

echo "=== [Wave 5.5 Eval 1/2] Running MMseqs2 identity_filter.py ==="
"$MAIN_PY" -u "$ROUND2_DIR/identity_filter.py" \
  --synthetic-dir "$OUT_DIR" \
  --natural-ref "$COMBINED_NAT_REF" \
  --mmseqs "$MMSEQS_BIN" \
  --threads 12 \
  --out "$OUT_DIR/identity_filter_report.txt" > "$OUT_DIR/_idfilter.log" 2>&1 || {
    rm -f "$COMBINED_NAT_REF"
    echo "[ERROR] identity_filter.py failed; see $OUT_DIR/_idfilter.log" >&2
    exit 1
  }
rm -f "$COMBINED_NAT_REF"

echo "=== [Wave 5.5 Eval 2/2] Filtering near-natural sequences (<0.90) -> $FILT_DIR ==="
"$MAIN_PY" -u "$ROUND2_DIR/filter_identity.py" \
  --syn-dir "$OUT_DIR" \
  --flagged "$OUT_DIR/identity_filter_report.txt.flagged.tsv" \
  --out-dir "$FILT_DIR" \
  --max-near-nat-id 0.90 > "$FILT_DIR/_filter_identity.log" 2>&1 || {
    echo "[ERROR] filter_identity.py failed; see $FILT_DIR/_filter_identity.log" >&2
    exit 1
  }

filt_missing=0
for cell in "${EXPECTED_CELLS[@]}"; do
  ffasta="$FILT_DIR/$cell.fasta"
  fcnt=0
  if [ -f "$ffasta" ]; then
    fcnt=$(grep -c '^>' "$ffasta" 2>/dev/null || true)
    fcnt="${fcnt:-0}"
  fi
  if [ ! -f "$ffasta" ] || [ "$fcnt" -lt 50 ]; then
    echo "  [FILT-MISS] $cell.fasta ($fcnt seqs)" >&2
    filt_missing=$((filt_missing + 1))
  fi
done
if [ "$filt_missing" -gt 0 ]; then
  echo "[ERROR] $filt_missing/13 filtered Wave 5.5 FASTAs missing or <50 seqs; aborting before _ALL_DONE" >&2
  exit 1
fi

echo "=== WAVE 5.5 GENERATION + IDENTITY FILTERING COMPLETE AT $(date -u +%FT%TZ) ==="
touch "$FILT_DIR/_ALL_DONE"
