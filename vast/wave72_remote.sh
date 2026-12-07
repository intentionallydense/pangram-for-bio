#!/usr/bin/env bash
# vast/wave72_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Provisions 4 isolated generator venvs (dplm2, poet2, dayhoff, esm3), installs static mmseqs2 +
# foldseek binaries, clones ProteinMPNN, pre-stages checkpoints sequentially (zero races), and
# executes round2/run_wave72_all.sh (Phase 0 ESMFold+alloc, Phase 1 13-cell / 24-shard gen, Phase 2 filter).
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/wave72.done /root/plm_gen/wave72.failed

on_err() {
  local rc=$?
  echo "[remote-w72] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/wave72.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/wave72.done ] && [ ! -f /root/plm_gen/wave72.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/wave72.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export W72_CANARY="${W72_CANARY:-0}"
export W72_LIMIT="${W72_LIMIT:-0}"
export W72_UNCOND_CANARY_N="${W72_UNCOND_CANARY_N:-16}"
export W72_ESMFOLD_CANARY_LIMIT="${W72_ESMFOLD_CANARY_LIMIT:-24}"
export W72_AFDB_CANARY_LIMIT="${W72_AFDB_CANARY_LIMIT:-48}"
if [ "$W72_CANARY" -eq 1 ]; then
  export OUT_DIR="/root/plm_gen/sequences_wave72_canary"
  export FILT_DIR="/root/plm_gen/sequences_wave72_canary_filtered"
  [ "$W72_LIMIT" -gt 0 ] || export W72_LIMIT=12
else
  export OUT_DIR="/root/plm_gen/sequences_wave72"
  export FILT_DIR="/root/plm_gen/sequences_wave72_filtered"
fi
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
export W72_INPUTS="/root/plm_gen/inputs_round2/wave72"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

hf_run_with_stall_watchdog() {
  local label="$1"
  local py_bin="$2"
  local py_code="$3"
  local attempt rc extra_env pid prev_sz cur_sz stall_ticks elapsed
  mkdir -p /root/.cache/huggingface
  for attempt in 1 2 3 4; do
    if [ "$attempt" -le 2 ]; then
      extra_env="HF_HUB_DISABLE_XET=0"
    else
      extra_env="HF_HUB_DISABLE_XET=1"
    fi
    echo "[remote-w72]   fetching ${label} (attempt ${attempt}/4, ${extra_env}, stall_cap=120s)..."
    set +e
    env ${extra_env} "${py_bin}" -c "${py_code}" &
    pid=$!
    prev_sz=$(du -sb /root/.cache/huggingface 2>/dev/null | awk '{print $1+0}')
    stall_ticks=0
    elapsed=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
      elapsed=$((elapsed + 30))
      kill -0 "$pid" 2>/dev/null || break
      cur_sz=$(du -sb /root/.cache/huggingface 2>/dev/null | awk '{print $1+0}')
      if [ $((cur_sz - prev_sz)) -lt 4194304 ]; then
        stall_ticks=$((stall_ticks + 1))
      else
        stall_ticks=0
      fi
      prev_sz="$cur_sz"
      if [ "$stall_ticks" -ge 5 ] || [ "$elapsed" -ge 1500 ]; then
        echo "[remote-w72]   WARN ${label} stalled (${stall_ticks}x30s <4MB growth, elapsed=${elapsed}s); killing pid=${pid}..." >&2
        pkill -9 -P "$pid" 2>/dev/null || true
        kill -9 "$pid" 2>/dev/null || true
        break
      fi
    done
    wait "$pid"
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
      echo "[remote-w72]   pre-cached ${label}."
      return 0
    fi
    echo "[remote-w72]   WARN ${label} attempt ${attempt}/4 failed (rc=${rc}); clearing .incomplete blobs and retrying..." >&2
    find /root/.cache/huggingface/hub -name "*.incomplete" -delete 2>/dev/null || true
    sleep 3
  done
  echo "[remote-w72] ERROR: failed to download ${label} after 4 attempts" >&2
  return 1
}

hf_snapshot_safe() {
  local py_bin="$1"
  local repo_id="$2"
  hf_run_with_stall_watchdog "${repo_id}" "${py_bin}" "
from huggingface_hub import snapshot_download
snapshot_download('${repo_id}')
"
}

echo "[remote-w72] host=$(hostname) date=$(date -u +%FT%TZ) canary=${W72_CANARY}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 12 ] && JOBS=12
export MAX_JOBS="$JOBS"
echo "[remote-w72] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w72] installing mmseqs2 static binary..."
  curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

if ! command -v foldseek >/dev/null 2>&1; then
  echo "[remote-w72] installing foldseek static binary..."
  curl -fsSL https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz -o /tmp/foldseek.tar.gz
  tar -xzf /tmp/foldseek.tar.gz -C /tmp
  install -m 0755 /tmp/foldseek/bin/foldseek /usr/local/bin/foldseek
  rm -rf /tmp/foldseek /tmp/foldseek.tar.gz
fi
foldseek version || true

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
UV_BIN="$(command -v uv)"

echo "[remote-w72] provisioning 4 generator environments (dplm2, poet2, dayhoff, esm3) at $(date -u +%FT%TZ)..."
for _env_tag in dplm2 poet2 dayhoff esm3; do
  if [ ! -x "$ENV_ROOT/${_env_tag}_env/bin/python" ]; then
    bash round2/setup_wave4_envs.sh "$_env_tag"
  else
    echo "[remote-w72] reusing existing ${_env_tag}_env"
  fi
done

"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
  "torch==2.5.1" "accelerate<1.16" sentencepiece protobuf tokenizers \
  --extra-index-url https://download.pytorch.org/whl/cu124
if [ ! -d "$REPO_ROOT/ProteinMPNN" ]; then
  git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git "$REPO_ROOT/ProteinMPNN"
fi

echo "[remote-w72] verifying imports + pre-staging dplm2_env checkpoints (ESMFold, ESM-IF1, DPLM-2, SaProt, ZymCTRL)..."
"$ENV_ROOT/dplm2_env/bin/python" - <<'PY'
import os, ssl, sys, time, types, urllib.request, torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

assert torch.cuda.is_available(), f"dplm2_env CUDA unavailable (torch={torch.__version__})"
sys.path.insert(0, "/root/plm_gen/round2")
import construct_normalizer, filter_identity, gen_matched_nat_w7, esmfold_and_allocate_w71, gen_ar_models, gen_diffusion_models
import esm.inverse_folding
import esm.inverse_folding.util

dplm_src = "/root/plm_gen/repos/dplm/src"
sys.path.insert(0, dplm_src)
openfold_p = "/root/plm_gen/repos/dplm/vendor/openfold"
if os.path.isdir(openfold_p):
    sys.path.insert(0, openfold_p)
if "imp" not in sys.modules:
    sys.modules["imp"] = types.ModuleType("imp")
try:
    import attn_core_inplace_cuda  # noqa: F401
except ImportError:
    _ac = types.ModuleType("attn_core_inplace_cuda")
    _ac.forward_ = lambda logits, _r, _c: logits.copy_(torch.softmax(logits.float(), dim=-1).to(logits.dtype))
    _ac.backward_ = lambda *a, **kw: None
    sys.modules["attn_core_inplace_cuda"] = _ac
from byprot.models.dplm2.dplm2 import MultimodalDiffusionProteinLanguageModel
print(f"[remote-w72]   verified dplm2_env imports (torch={torch.__version__}).")

ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt_dir, exist_ok=True)
base_fbae = "https://dl.fbaipublicfiles.com/fair-esm"
fair_esm_specs = (
    (f"{base_fbae}/models/esm_if1_gvp4_t16_142M_UR50.pt", "esm_if1_gvp4_t16_142M_UR50.pt", 500_000_000),
    (f"{base_fbae}/models/esm2_t6_8M_UR50D.pt", "esm2_t6_8M_UR50D.pt", 20_000_000),
    (f"{base_fbae}/regression/esm2_t6_8M_UR50D-contact-regression.pt", "esm2_t6_8M_UR50D-contact-regression.pt", 1_000),
)
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
for url, fname, min_bytes in fair_esm_specs:
    dst = os.path.join(ckpt_dir, fname)
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"[remote-w72]   reusing cached {fname}")
        continue
    for attempt in range(1, 9):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
                code = getattr(r, "status", 200)
                mode = "ab" if (code == 206 and have > 0) else "wb"
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            if os.path.getsize(part) >= min_bytes:
                os.replace(part, dst)
                print(f"[remote-w72]   cached {fname}")
                break
        except Exception as exc:
            print(f"[remote-w72]   WARN {fname} attempt {attempt}/8: {exc}")
            time.sleep(4)
    else:
        raise RuntimeError(f"Failed to download {fname}")

PY

for _repo in \
  "facebook/esmfold_v1" \
  "airkingbd/dplm2_650m" \
  "airkingbd/struct_tokenizer" \
  "westlake-repl/SaProt_650M_AF2_inverse_folding" \
  "nferruz/ZymCTRL"; do
  hf_snapshot_safe "$ENV_ROOT/dplm2_env/bin/python" "$_repo"
done
"$ENV_ROOT/dplm2_env/bin/python" -c '
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained("facebook/esmfold_v1")
AutoTokenizer.from_pretrained("nferruz/ZymCTRL")
'

echo "[remote-w72] verifying PoET-2, Dayhoff-3B & ESM-3 envs + pre-staging checkpoints..."
"$ENV_ROOT/poet2_env/bin/python" - <<'PY'
import sys, torch
from pathlib import Path
assert torch.cuda.is_available()
sys.path.insert(0, "/root/plm_gen/repos/PoET-2/src")
from poet_2.models import poet_2_helpers
sys.path.insert(0, "/root/plm_gen/round2")
from gen_matched_nat_w7 import _ensure_poet2_ckpt
p2 = _ensure_poet2_ckpt(Path("/root/plm_gen/inputs/poet2/poet-2.ckpt"))
print(f"[remote-w72]   verified poet2_env + pre-cached {p2} ({p2.stat().st_size:,} bytes).")
PY

hf_snapshot_safe "$ENV_ROOT/dayhoff_env/bin/python" "microsoft/Dayhoff-3b-GR-HM-c"
"$ENV_ROOT/dayhoff_env/bin/python" - <<'PY'
import torch
from transformers import AutoConfig, AutoTokenizer
assert torch.cuda.is_available()
repo_id = "microsoft/Dayhoff-3b-GR-HM-c"
AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
print(f"[remote-w72]   verified dayhoff_env + pre-cached {repo_id}.")
PY

hf_run_with_stall_watchdog "esm3_sm_open_v1" "$ENV_ROOT/esm3_env/bin/python" '
import torch
from esm.models.esm3 import ESM3
assert torch.cuda.is_available()
_ = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cpu"))
print("[remote-w72]   verified esm3_env + pre-cached esm3_sm_open_v1.")
'

export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_DPLM2="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"
export PY_POET2="$ENV_ROOT/poet2_env/bin/python"
export PY_DAYHOFF="$ENV_ROOT/dayhoff_env/bin/python"
export PY_ESM3="$ENV_ROOT/esm3_env/bin/python"

echo "[remote-w72] === Running round2/run_wave72_all.sh (13 cells / 24 shards) at $(date -u +%FT%TZ) ==="
bash round2/run_wave72_all.sh

if [ ! -f "$FILT_DIR/_ALL_DONE" ]; then
  echo "[remote-w72] ERROR: $FILT_DIR/_ALL_DONE sentinel missing!" >&2
  exit 1
fi

echo "[remote-w72] === WAVE 7.2 GENERATION COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh "$FILT_DIR"/w72_*.fasta "$FILT_DIR"/w72_matched_pairs.tsv "$FILT_DIR"/wave72_filter_summary.txt
echo "0" > /root/plm_gen/wave72.done
