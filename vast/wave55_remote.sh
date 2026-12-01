#!/usr/bin/env bash
# vast/wave55_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Phase 1: Provisions generator venvs (incl. EvoDiff & ESM-IF1), pre-stages weights sequentially to
#          avoid parallel download races, runs all 19 Wave-5.5 sharded jobs -> 13 canonical hard cells,
#          and filters near_nat_id < 0.90 via MMseqs2 into /root/plm_gen/sequences_wave55_filtered/.
# Phase 2: Trains & benchmarks Single-Stage PerTokenDetector v2.2 (Scratch vs Warm-Start) on the
#          12,000-protein natural pool + locked 31-cell benchmark + out-of-sample mined Wave-5.5 evaders
#          + strictly held-out 15% Wave-5.5 stress-test slice.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/wave55_all.done /root/plm_gen/wave55_all.failed /root/plm_gen/phase1_wave55.done

on_err() {
  local rc=$?
  echo "[remote-w55] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/wave55_all.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/wave55_all.done ] && [ ! -f /root/plm_gen/wave55_all.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/wave55_all.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export OUT_DIR="/root/plm_gen/sequences_wave55"
export FILT_DIR="/root/plm_gen/sequences_wave55_filtered"
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
export W55_INPUTS="/root/plm_gen/inputs_round2/wave55"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
export SKIP_PHASE1="${SKIP_PHASE1:-0}"

echo "[remote-w55] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 12 ] && JOBS=12
export MAX_JOBS="$JOBS"
echo "[remote-w55] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w55] installing mmseqs2 static binary..."
  curl -sL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
UV_BIN="$(command -v uv)"

echo "[remote-w55] provisioning generator environments at $(date -u +%FT%TZ) (SKIP_PHASE1=$SKIP_PHASE1)..."
if [ "$SKIP_PHASE1" = "1" ]; then
  if [ ! -x "$ENV_ROOT/dplm2_env/bin/python" ]; then
    bash round2/setup_wave4_envs.sh dplm2
  else
    echo "[remote-w55] reusing existing dplm2_env"
  fi
else
  for _env_tag in dplm2 poet2 progen3 dayhoff; do
    if [ ! -x "$ENV_ROOT/${_env_tag}_env/bin/python" ]; then
      bash round2/setup_wave4_envs.sh "$_env_tag"
    else
      echo "[remote-w55] reusing existing ${_env_tag}_env"
    fi
  done
fi

# AR + EvoDiff dependencies in dplm2_env (--no-deps for evodiff/sequence-models keeps torch 2.5.1 + numpy clean)
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
  accelerate sentencepiece protobuf tokenizers lmdb blosum
if [ "$SKIP_PHASE1" != "1" ]; then
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" --no-deps sequence-models
  if [ ! -d "$REPO_ROOT/evodiff" ]; then
    git clone --depth 1 https://github.com/microsoft/evodiff.git "$REPO_ROOT/evodiff"
  fi
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" --no-deps -e "$REPO_ROOT/evodiff"
fi

echo "[remote-w55] pre-staging fair-esm + ESM-IF1 + ProGen2 checkpoints..."
"$ENV_ROOT/dplm2_env/bin/python" - <<'PY'
import os, ssl, sys, urllib.request, torch
import pkg_resources

ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
    f"{base}/models/esm2_t6_8M_UR50D.pt": "esm2_t6_8M_UR50D.pt",
    f"{base}/regression/esm2_t6_8M_UR50D-contact-regression.pt": "esm2_t6_8M_UR50D-contact-regression.pt",
    f"{base}/models/esm_if1_gvp4_t16_142M_UR50.pt": "esm_if1_gvp4_t16_142M_UR50.pt",
}
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print("[remote-w55]   cached:", name)
        continue
    print("[remote-w55]   downloading:", name)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(url, context=ctx, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
    print(f"[remote-w55]   saved {os.path.getsize(dst)} bytes -> {dst}")

sys.path.insert(0, "/root/plm_gen/round2")
import construct_normalizer, filter_identity
print("[remote-w55]   verified construct_normalizer + filter_identity imports.")
if os.environ.get("SKIP_PHASE1", "0") != "1":
    evo_repo = "/root/plm_gen/repos/evodiff"
    sys.path.insert(0, evo_repo)
    pkg_resources.working_set.add_entry(evo_repo)
    import esm.inverse_folding
    import esm.inverse_folding.util
    import evodiff.pretrained
    print("[remote-w55]   verified EvoDiff + esm.inverse_folding imports.")

    # Pre-cache HuggingFace weights shared across sharded workers (ProGen2-large)
    from huggingface_hub import snapshot_download
    snapshot_download("hugohrban/progen2-large")
    print("[remote-w55]   pre-cached hugohrban/progen2-large.")
PY

# Zenodo enforces a ~30m single-connection timeout on 7.19GB oaar-640M.tar, while HTTP GET Range (curl -C -)
# is supported. Stage oaar-640M.tar asynchronously in the background with Range-resume + exact size & MD5
# verification so all GPUs start Phase-1 non-EvoDiff jobs immediately without sitting idle.
OAAR_BG_PID=""
if [ "$SKIP_PHASE1" != "1" ]; then
  rm -f /root/plm_gen/.oaar_640m.ready /root/plm_gen/.oaar_640m.failed
  OAAR_CKPT_DIR="$("$ENV_ROOT/dplm2_env/bin/python" -c 'import os, torch; print(os.path.join(torch.hub.get_dir(), "checkpoints"))')"
  export OAAR_CKPT_DIR
  cat > /root/plm_gen/.fetch_oaar640m.sh <<'EOF_OAAR'
#!/usr/bin/env bash
set -uo pipefail
EXP_SIZE="7716114912"
EXP_MD5="e6e0f2a05be4b284dd7879e30cc6c421"
URL="https://zenodo.org/records/8045076/files/oaar-640M.tar?download=1"
DST="${OAAR_CKPT_DIR}/oaar-640M.tar"
PART="${OAAR_CKPT_DIR}/oaar-640M.tar.part"
mkdir -p "${OAAR_CKPT_DIR}"

if [ -f "$DST" ]; then
  cur_sz="$(stat -c%s "$DST" 2>/dev/null || echo 0)"
  if [ "$cur_sz" = "$EXP_SIZE" ]; then
    cur_md5="$(md5sum "$DST" | awk '{print $1}')"
    if [ "$cur_md5" = "$EXP_MD5" ]; then
      echo "[oaar-fetch] Existing $DST verified ($EXP_SIZE bytes, md5=$EXP_MD5)."
      touch /root/plm_gen/.oaar_640m.ready
      exit 0
    fi
    echo "[oaar-fetch] Existing $DST size matched but MD5 ($cur_md5 != $EXP_MD5) mismatched; removing."
    rm -f "$DST"
  elif [ "$cur_sz" -gt 0 ] && [ "$cur_sz" -lt "$EXP_SIZE" ] && [ ! -f "$PART" ]; then
    echo "[oaar-fetch] Moving partial $DST ($cur_sz bytes) -> $PART for Range resume..."
    mv -f "$DST" "$PART"
  else
    rm -f "$DST"
  fi
fi

for attempt in 1 2 3 4 5 6 7 8; do
  part_sz="$(stat -c%s "$PART" 2>/dev/null || echo 0)"
  if [ "$part_sz" -gt "$EXP_SIZE" ]; then
    rm -f "$PART"
    part_sz=0
  fi
  echo "[oaar-fetch] Attempt ${attempt}/8 (starting at ${part_sz}/${EXP_SIZE} bytes) at $(date -u +%FT%TZ)..."
  curl -fSL -C - -A "Python-urllib/3.11" --connect-timeout 30 --speed-time 60 --speed-limit 20000 -o "$PART" "$URL" || true
  got_sz="$(stat -c%s "$PART" 2>/dev/null || echo 0)"
  if [ "$got_sz" = "$EXP_SIZE" ]; then
    got_md5="$(md5sum "$PART" | awk '{print $1}')"
    if [ "$got_md5" = "$EXP_MD5" ]; then
      mv -f "$PART" "$DST"
      touch /root/plm_gen/.oaar_640m.ready
      echo "[oaar-fetch] SUCCESS: verified $DST ($EXP_SIZE bytes, md5=$EXP_MD5) at $(date -u +%FT%TZ)."
      exit 0
    fi
    echo "[oaar-fetch] ERROR: MD5 mismatch ($got_md5 != $EXP_MD5); resetting partial file."
    rm -f "$PART"
  fi
  sleep 5
done
echo "[oaar-fetch] FATAL: failed to download verified oaar-640M.tar after 8 attempts." >&2
touch /root/plm_gen/.oaar_640m.failed
exit 1
EOF_OAAR
  chmod +x /root/plm_gen/.fetch_oaar640m.sh
  bash /root/plm_gen/.fetch_oaar640m.sh > /root/plm_gen/oaar_download.log 2>&1 &
  OAAR_BG_PID=$!
  echo "[remote-w55] launched background Range-resuming oaar-640M.tar downloader (pid=$OAAR_BG_PID -> /root/plm_gen/oaar_download.log)"
fi

export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"
export PY_EVO="$ENV_ROOT/dplm2_env/bin/python"

if [ "$SKIP_PHASE1" = "1" ]; then
  echo "[remote-w55] === SKIP_PHASE1=1: Using pre-synced $FILT_DIR ==="
  touch /root/plm_gen/phase1_wave55.done
else
  echo "[remote-w55] === PHASE 1: Running round2/run_wave55_all.sh at $(date -u +%FT%TZ) ==="
  bash round2/run_wave55_all.sh
  touch /root/plm_gen/phase1_wave55.done
  echo "[remote-w55] === PHASE 1 COMPLETE at $(date -u +%FT%TZ) ==="
fi
ls -lh "$FILT_DIR"/*.fasta

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.extra_train_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.extra_train_args || true
elif [ -n "${EXTRA_TRAIN_ARGS:-}" ]; then
  read -r -a EXTRA_ARGS_ARR <<< "${EXTRA_TRAIN_ARGS}"
fi

echo "[remote-w55] === PHASE 2: Training & Benchmarking PerTokenDetector v2.2 (Pos-Only vs Pos+Neg, multi-GPU LOAO) at $(date -u +%FT%TZ) ==="
"$MAIN_PY" -u round2/train_pertoken_detector.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta \
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_pool.fasta \
  --wave5-dir /root/plm_gen/sequences_wave5_filtered \
  --wave55-dir "$FILT_DIR" \
  --sampling-mode tiered \
  --trim-mode pre_esm \
  --crop-jitter-prob 0.35 \
  --global-drop-prob 0.30 \
  --esm-batch-size 64 \
  --loao-gpus 0 \
  --raw-cache-dir /dev/shm/plm_raw_cache_v22 \
  --checkpoint-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_2.pt \
  --fold-checkpoints-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_2_folds.pt \
  --oof-out /root/plm_gen/round2/oof_predictions_v2_2.tsv \
  --wave55-mining-out /root/plm_gen/round2/wave55_mining_summary.tsv \
  --report-out /root/plm_gen/round2/train_pertoken_detector_v2_2_report.txt \
  "${EXTRA_ARGS_ARR[@]}"

echo "[remote-w55] === ALL PHASES COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  /root/plm_gen/round2/checkpoints/pertoken_detector_v2_2*.pt \
  /root/plm_gen/round2/oof_predictions_v2_2.tsv \
  /root/plm_gen/round2/wave55_mining_summary.tsv \
  /root/plm_gen/round2/train_pertoken_detector_v2_2_report.txt
echo "0" > /root/plm_gen/wave55_all.done
