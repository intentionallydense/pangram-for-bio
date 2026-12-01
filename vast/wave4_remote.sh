#!/usr/bin/env bash
# vast/wave4_remote.sh — runs ON the rented GPU instance under /root/plm_gen.
# Installs system tools (git/wget/curl/mmseqs2), provisions the 4 active Wave 4 venvs,
# stages fair-esm checkpoints (dl.fbaipublicfiles.com cert workaround), and executes
# round2/run_wave4_all.sh for all 10 clean Wave 4 cells + evaluations.
set -euo pipefail

cd /root/plm_gen
export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export OUT_DIR="/root/plm_gen/sequences_wave4"
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
N="${1:-200}"

echo "[remote-w4] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Keep compilation jobs bounded by available RAM (~4GB per nvcc worker) and cores
RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 8 ] && JOBS=8
export MAX_JOBS="$JOBS"
echo "[remote-w4] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

# Ensure git, wget, curl, build tools, and mmseqs2 are available
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3.10-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w4] installing mmseqs2 static binary..."
  curl -sL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

# Install uv if absent
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# Provision the 4 active Wave 4 virtual environments (dplm2, poet2, progen3, dayhoff)
echo "[remote-w4] provisioning Wave 4 environments at $(date -u +%FT%TZ)..."
bash round2/setup_wave4_envs.sh all

# Pre-stage fair-esm checkpoints needed by DPLM-2 struct_tokenizer and esm2_probe.py
# (dl.fbaipublicfiles.com cert expired 2026-11-11; bypass TLS verification ONLY for these fetches).
echo "[remote-w4] staging fair-esm checkpoints into torch hub cache..."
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
    f"{base}/models/esm_if1_gvp4_t16_142M_UR50.pt": "esm_if1_gvp4_t16_142M_UR50.pt",
}
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print("[remote-w4]   cached:", name)
        continue
    print("[remote-w4]   downloading:", name)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(url, context=ctx, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
    print(f"[remote-w4]   saved {os.path.getsize(dst)} bytes -> {dst}")
PY

# Use dplm2_env python for ProtMamba + eval scripts (has torch, transformers, fair-esm, sklearn, scipy)
export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"

echo "[remote-w4] launching round2/run_wave4_all.sh (N=$N) at $(date -u +%FT%TZ)..."
bash round2/run_wave4_all.sh "$N"

echo "[remote-w4] COMPLETE at $(date -u +%FT%TZ)"
ls -lh "$OUT_DIR"/*.fasta "$OUT_DIR"/*.txt 2>/dev/null || true
