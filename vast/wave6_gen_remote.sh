#!/usr/bin/env bash
# vast/wave6_gen_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Provisions generator venvs (dplm2_env, poet2_env, dayhoff_env), pre-stages shared HF & fair-esm
# weights sequentially so sharded GPU workers never race on cache locks, launches background
# Range-resuming + MD5-verified Zenodo downloads for oaar-38M.tar & oaar-640M.tar, executes
# round2/run_wave6_all.sh across all 24 sharded jobs (13 target cells, 17,480 raw seqs), and
# runs post-generation quality + MMseqs2 (<0.90 Swiss-Prot + Wave-6 prompt + holdout refs,
# exact cross-wave dedup, and <0.90 internal dedup) filtering into /root/plm_gen/sequences_wave6_filtered/.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/wave6_gen.done /root/plm_gen/wave6_gen.failed

on_err() {
  local rc=$?
  echo "[remote-w6] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/wave6_gen.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/wave6_gen.done ] && [ ! -f /root/plm_gen/wave6_gen.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/wave6_gen.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export OUT_DIR="/root/plm_gen/sequences_wave6"
export FILT_DIR="/root/plm_gen/sequences_wave6_filtered"
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
export W6_INPUTS="/root/plm_gen/inputs_round2/wave6"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"

echo "[remote-w6] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 12 ] && JOBS=12
export MAX_JOBS="$JOBS"
echo "[remote-w6] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w6] installing mmseqs2 static binary..."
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

echo "[remote-w6] provisioning generator environments (dplm2, poet2, dayhoff) at $(date -u +%FT%TZ)..."
for _env_tag in dplm2 poet2 dayhoff; do
  if [ ! -x "$ENV_ROOT/${_env_tag}_env/bin/python" ]; then
    bash round2/setup_wave4_envs.sh "$_env_tag"
  else
    echo "[remote-w6] reusing existing ${_env_tag}_env"
  fi
done

# AR + DPLM + EvoDiff dependencies in dplm2_env (--no-deps for evodiff/sequence-models keeps torch 2.5.1 + numpy clean)
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
  accelerate sentencepiece protobuf tokenizers lmdb blosum
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" --no-deps sequence-models
if [ ! -d "$REPO_ROOT/evodiff" ]; then
  git clone --depth 1 https://github.com/microsoft/evodiff.git "$REPO_ROOT/evodiff"
fi
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" --no-deps -e "$REPO_ROOT/evodiff"

echo "[remote-w6] verifying imports + pre-staging shared HuggingFace checkpoints (DPLM-650M/150M, ProGen2-xlarge, ProtGPT2)..."
"$ENV_ROOT/dplm2_env/bin/python" - <<'PY'
import sys
import pkg_resources
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, "/root/plm_gen/round2")
import construct_normalizer, filter_identity, train_pertoken_detector
dplm_src = "/root/plm_gen/repos/dplm/src"
sys.path.insert(0, dplm_src)
import transformers.models.esm.modeling_esm as esm_mod
import byprot.models.dplm.modules.dplm_modeling_esm as dplm_esm
for k in dir(esm_mod):
    if not k.startswith("_"):
        setattr(dplm_esm, k, getattr(esm_mod, k))
from byprot.models.dplm.dplm import DiffusionProteinLanguageModel
evo_repo = "/root/plm_gen/repos/evodiff"
sys.path.insert(0, evo_repo)
pkg_resources.working_set.add_entry(evo_repo)
import evodiff.pretrained
print("[remote-w6]   verified construct_normalizer + filter_identity + train_pertoken_detector + DPLM + evodiff imports.")

for repo_id in (
    "airkingbd/dplm_650m",
    "airkingbd/dplm_150m",
    "hugohrban/progen2-xlarge",
    "nferruz/ProtGPT2",
):
    snapshot_download(repo_id)
    print(f"[remote-w6]   pre-cached {repo_id}.")
AutoConfig.from_pretrained("hugohrban/progen2-xlarge", trust_remote_code=True)
AutoTokenizer.from_pretrained("hugohrban/progen2-xlarge", trust_remote_code=True)
print("[remote-w6]   pre-staged progen2-xlarge dynamic transformers_modules.")
PY

echo "[remote-w6] verifying PoET-2 & Dayhoff envs + pre-staging Dayhoff-3B, Dayhoff-170M & PoET-2 checkpoints..."
"$ENV_ROOT/poet2_env/bin/python" - <<'PY'
import sys
sys.path.insert(0, "/root/plm_gen/repos/PoET-2/src")
from poet_2.models import poet_2_helpers
print("[remote-w6]   verified poet2_env + poet_2_helpers import.")
PY
"$ENV_ROOT/dayhoff_env/bin/python" - <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
for repo_id in ("microsoft/Dayhoff-3b-GR-HM-c", "microsoft/Dayhoff-170m-UR90"):
    snapshot_download(repo_id)
    AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
    AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    print(f"[remote-w6]   pre-cached {repo_id} (+ dynamic transformers_modules).")
sys.path.insert(0, "/root/plm_gen/round2")
from gen_wave4_models import _ensure_poet2_ckpt
p2 = _ensure_poet2_ckpt(Path("/root/plm_gen/inputs/poet2/poet-2.ckpt"))
print(f"[remote-w6]   pre-cached {p2} ({p2.stat().st_size:,} bytes).")
PY

# Stage Zenodo oaar-38M.tar (455MB) and oaar-640M.tar (7.72GB) asynchronously in the background
# with Range-resume + exact byte-size & MD5 verification so non-EvoDiff workers start immediately.
rm -f /root/plm_gen/.oaar_38m.ready /root/plm_gen/.oaar_38m.failed \
      /root/plm_gen/.oaar_640m.ready /root/plm_gen/.oaar_640m.failed \
      /root/plm_gen/.oaar_fetching.pid
OAAR_CKPT_DIR="$("$ENV_ROOT/dplm2_env/bin/python" -c 'import os, torch; print(os.path.join(torch.hub.get_dir(), "checkpoints"))')"
export OAAR_CKPT_DIR

cat > /root/plm_gen/.fetch_oaar_all.sh <<'EOF_OAAR'
#!/usr/bin/env bash
set -uo pipefail

mark_unready_failed() {
  [ -f /root/plm_gen/.oaar_38m.ready ] || touch /root/plm_gen/.oaar_38m.failed || true
  [ -f /root/plm_gen/.oaar_640m.ready ] || touch /root/plm_gen/.oaar_640m.failed || true
}
trap mark_unready_failed EXIT
trap 'exit 1' INT TERM HUP

mkdir -p "${OAAR_CKPT_DIR}"

fetch_one() {
  local name="$1" exp_size="$2" exp_md5="$3" tag="$4"
  local url="https://zenodo.org/records/8045076/files/${name}?download=1"
  local dst="${OAAR_CKPT_DIR}/${name}"
  local part="${OAAR_CKPT_DIR}/${name}.part"

  if [ -f "$dst" ]; then
    local cur_sz
    cur_sz="$(stat -c%s "$dst" 2>/dev/null || echo 0)"
    if [ "$cur_sz" = "$exp_size" ]; then
      local cur_md5
      cur_md5="$(md5sum "$dst" | awk '{print $1}')"
      if [ "$cur_md5" = "$exp_md5" ]; then
        echo "[oaar-fetch] Existing $dst verified ($exp_size bytes, md5=$exp_md5)."
        touch "/root/plm_gen/.oaar_${tag}.ready"
        return 0
      fi
      rm -f "$dst"
    elif [ "$cur_sz" -gt 0 ] && [ "$cur_sz" -lt "$exp_size" ] && [ ! -f "$part" ]; then
      mv -f "$dst" "$part"
    else
      rm -f "$dst"
    fi
  fi

  local attempt part_sz got_sz got_md5
  for attempt in 1 2 3 4 5 6 7 8; do
    part_sz="$(stat -c%s "$part" 2>/dev/null || echo 0)"
    if [ "$part_sz" -gt "$exp_size" ]; then
      rm -f "$part"
      part_sz=0
    fi
    echo "[oaar-fetch] ${name} attempt ${attempt}/8 (starting at ${part_sz}/${exp_size} bytes) at $(date -u +%FT%TZ)..."
    curl -fSL -C - -A "Python-urllib/3.11" --connect-timeout 30 --speed-time 60 --speed-limit 20000 -o "$part" "$url" || true
    got_sz="$(stat -c%s "$part" 2>/dev/null || echo 0)"
    if [ "$got_sz" = "$exp_size" ]; then
      got_md5="$(md5sum "$part" | awk '{print $1}')"
      if [ "$got_md5" = "$exp_md5" ]; then
        mv -f "$part" "$dst"
        touch "/root/plm_gen/.oaar_${tag}.ready"
        echo "[oaar-fetch] SUCCESS: verified $dst ($exp_size bytes, md5=$exp_md5) at $(date -u +%FT%TZ)."
        return 0
      fi
      echo "[oaar-fetch] ERROR: MD5 mismatch for $name ($got_md5 != $exp_md5); resetting partial file."
      rm -f "$part"
    fi
    sleep 5
  done
  echo "[oaar-fetch] FATAL: failed to download verified $name after 8 attempts." >&2
  touch "/root/plm_gen/.oaar_${tag}.failed"
  return 1
}

rc=0
fetch_one "oaar-38M.tar"  "454881175"  "7d8959d06cc4373c220413ef00f99fab" "38m"  || rc=1
fetch_one "oaar-640M.tar" "7716114912" "e6e0f2a05be4b284dd7879e30cc6c421" "640m" || rc=1
exit "$rc"
EOF_OAAR
chmod +x /root/plm_gen/.fetch_oaar_all.sh
bash /root/plm_gen/.fetch_oaar_all.sh > /root/plm_gen/oaar_download.log 2>&1 &
OAAR_BG_PID=$!
echo "$OAAR_BG_PID" > /root/plm_gen/.oaar_fetching.pid
echo "[remote-w6] launched background Range-resuming oaar-38M/640M downloader (pid=$OAAR_BG_PID -> /root/plm_gen/oaar_download.log)"

export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"
export PY_EVO="$ENV_ROOT/dplm2_env/bin/python"
export PY_DPLM="$ENV_ROOT/dplm2_env/bin/python"
export PY_POET2="$ENV_ROOT/poet2_env/bin/python"
export PY_DAYHOFF="$ENV_ROOT/dayhoff_env/bin/python"

echo "[remote-w6] === Running round2/run_wave6_all.sh at $(date -u +%FT%TZ) ==="
bash round2/run_wave6_all.sh

if [ ! -f "$FILT_DIR/_ALL_DONE" ]; then
  echo "[remote-w6] ERROR: $FILT_DIR/_ALL_DONE sentinel missing after run_wave6_all.sh!" >&2
  exit 1
fi

echo "[remote-w6] === WAVE 6 GENERATION (<25%-ID CONDITIONING + <0.90 SYNTHETIC FILTERING) COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh "$FILT_DIR"/w6_*.fasta
echo "0" > /root/plm_gen/wave6_gen.done
