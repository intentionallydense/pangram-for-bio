#!/usr/bin/env bash
# vast/wave5_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Phase 1: Provisions Wave 4/5 Python venvs, stages fair-esm weights, runs all 12 Wave 5 hard-tier
#          generator cells in parallel across available GPUs, and filters near_nat_id < 0.90 via MMseqs2.
# Phase 2: Trains & benchmarks Single-Stage Unstripped PerTokenDetector v2 on the 9,000-protein natural pool
#          + expanded tiered synthetic pool (15-arch LOAO + Part B + M-start & Construct-Crop audits).
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/wave5_all.done /root/plm_gen/wave5_all.failed

on_err() {
  local rc=$?
  echo "[remote-w5] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/wave5_all.failed
  exit "$rc"
}
trap on_err ERR

export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export OUT_DIR="/root/plm_gen/sequences_wave5"
export FILT_DIR="/root/plm_gen/sequences_wave5_filtered"
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
export W5_INPUTS="/root/plm_gen/inputs_round2/wave5"

echo "[remote-w5] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 12 ] && JOBS=12
export MAX_JOBS="$JOBS"
echo "[remote-w5] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w5] installing mmseqs2 static binary..."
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

echo "[remote-w5] provisioning generator environments at $(date -u +%FT%TZ)..."
bash round2/setup_wave4_envs.sh all

# Ensure AR models (ProtGPT2, ProGen2-large, RITA-XL, ZymCTRL, ProtMamba) have all tokenizer/loader helpers in dplm2_env
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" accelerate sentencepiece protobuf tokenizers

echo "[remote-w5] staging fair-esm checkpoints into torch hub cache..."
"$ENV_ROOT/dplm2_env/bin/python" - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
    f"{base}/models/esm2_t6_8M_UR50D.pt": "esm2_t6_8M_UR50D.pt",
    f"{base}/regression/esm2_t6_8M_UR50D-contact-regression.pt": "esm2_t6_8M_UR50D-contact-regression.pt",
}
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print("[remote-w5]   cached:", name)
        continue
    print("[remote-w5]   downloading:", name)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(url, context=ctx, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
    print(f"[remote-w5]   saved {os.path.getsize(dst)} bytes -> {dst}")
PY

export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"

echo "[remote-w5] === PHASE 1: Running round2/run_wave5_all.sh at $(date -u +%FT%TZ) ==="
bash round2/run_wave5_all.sh
touch /root/plm_gen/phase1_wave5.done
echo "[remote-w5] === PHASE 1 COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh "$FILT_DIR"/*.fasta

echo "[remote-w5] === PHASE 2: Training & Benchmarking PerTokenDetector v2 at $(date -u +%FT%TZ) ==="
CUDA_VISIBLE_DEVICES=0 "$MAIN_PY" -u round2/train_pertoken_detector.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_9k.fasta \
  --wave5-dir "$FILT_DIR" \
  --sampling-mode tiered \
  --trim-mode pre_esm \
  --crop-jitter-prob 0.35 \
  --global-drop-prob 0.30 \
  --esm-batch-size 64 \
  --checkpoint-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2.pt \
  --report-out /root/plm_gen/round2/train_pertoken_detector_v2_report.txt \
  ${EXTRA_TRAIN_ARGS:-}

echo "[remote-w5] === ALL PHASES COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh /root/plm_gen/round2/checkpoints/pertoken_detector_v2.pt /root/plm_gen/round2/train_pertoken_detector_v2_report.txt
echo "0" > /root/plm_gen/wave5_all.done
