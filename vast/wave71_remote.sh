#!/usr/bin/env bash
# vast/wave71_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Provisions all 5 isolated generator venvs (dplm2_env, poet2_env, dayhoff_env, progen3_env, esm3_env)
# via round2/setup_wave4_envs.sh, installs static mmseqs2 + foldseek binaries, clones ProteinMPNN,
# pre-stages all HF/fair-esm/ESMFold/ESM-3/ProGen3/PoET-2 checkpoints sequentially (zero download races),
# and executes round2/run_wave71_all.sh (Phase 0 ESMFold+alloc, Phase 1 17-cell / 31-shard gen, Phase 2 filter).
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/wave71.done /root/plm_gen/wave71.failed

on_err() {
  local rc=$?
  echo "[remote-w71] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/wave71.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/wave71.done ] && [ ! -f /root/plm_gen/wave71.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/wave71.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export BASE_DIR="/root/plm_gen"
export ENV_ROOT="/root/plm_gen/envs"
export REPO_ROOT="/root/plm_gen/repos"
export INPUT_ROOT="/root/plm_gen/inputs"
export W71_CANARY="${W71_CANARY:-0}"
export W71_LIMIT="${W71_LIMIT:-0}"
export W71_UNCOND_CANARY_N="${W71_UNCOND_CANARY_N:-16}"
export W71_ESMFOLD_CANARY_LIMIT="${W71_ESMFOLD_CANARY_LIMIT:-24}"
export W71_AFDB_CANARY_LIMIT="${W71_AFDB_CANARY_LIMIT:-48}"
if [ "$W71_CANARY" -eq 1 ]; then
  export OUT_DIR="/root/plm_gen/sequences_wave71_canary"
  export FILT_DIR="/root/plm_gen/sequences_wave71_canary_filtered"
  [ "$W71_LIMIT" -gt 0 ] || export W71_LIMIT=12
else
  export OUT_DIR="/root/plm_gen/sequences_wave71"
  export FILT_DIR="/root/plm_gen/sequences_wave71_filtered"
fi
export MANIFEST="/root/plm_gen/inputs_round2/manifest.json"
export W71_INPUTS="/root/plm_gen/inputs_round2/wave71"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"

echo "[remote-w71] host=$(hostname) date=$(date -u +%FT%TZ) canary=${W71_CANARY}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
CORES=$(nproc)
MAX_BY_RAM=$(( RAM_GB / 4 ))
[ "$MAX_BY_RAM" -lt 2 ] && MAX_BY_RAM=2
JOBS=$(( CORES < MAX_BY_RAM ? CORES : MAX_BY_RAM ))
[ "$JOBS" -gt 12 ] && JOBS=12
export MAX_JOBS="$JOBS"
echo "[remote-w71] CORES=$CORES RAM_GB=$RAM_GB -> MAX_JOBS=$MAX_JOBS"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-w71] installing mmseqs2 static binary..."
  curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

if ! command -v foldseek >/dev/null 2>&1; then
  echo "[remote-w71] installing foldseek static binary (for SaProt 3Di extraction)..."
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

echo "[remote-w71] provisioning all 5 generator environments (dplm2, poet2, dayhoff, progen3, esm3) at $(date -u +%FT%TZ)..."
for _env_tag in dplm2 poet2 dayhoff progen3 esm3; do
  if [ ! -x "$ENV_ROOT/${_env_tag}_env/bin/python" ]; then
    bash round2/setup_wave4_envs.sh "$_env_tag"
  else
    echo "[remote-w71] reusing existing ${_env_tag}_env"
  fi
done

# ProteinMPNN + ProtMamba/AR/ESMFold helpers in dplm2_env (keep torch==2.5.1+cu124 pinned)
"$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
  "torch==2.5.1" "accelerate<1.16" sentencepiece protobuf tokenizers \
  --extra-index-url https://download.pytorch.org/whl/cu124
if [ ! -d "$REPO_ROOT/ProteinMPNN" ]; then
  git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git "$REPO_ROOT/ProteinMPNN"
fi

echo "[remote-w71] verifying imports + pre-staging dplm2_env checkpoints (ESMFold, ESM-IF1, DPLM-2, SaProt, ProGen2-xlarge, RITA_m/xl, ZymCTRL)..."
"$ENV_ROOT/dplm2_env/bin/python" - <<'PY'
import os, ssl, sys, time, types, urllib.request, torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer, EsmForProteinFolding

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
from byprot.datamodules.pdb_dataset import utils as _du
from byprot.datamodules.pdb_dataset.pdb_datamodule import collate_fn as _cf
from byprot.utils import recursive_to as _rt
print(f"[remote-w71]   verified dplm2_env imports (torch={torch.__version__}, ESMFold, ProtMamba, ESM-IF1, SaProt, DPLM-2, AR).")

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
        print(f"[remote-w71]   reusing cached {fname} ({os.path.getsize(dst):,} bytes)")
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
                print(f"[remote-w71]   cached {fname} ({os.path.getsize(dst):,} bytes)")
                break
        except Exception as exc:
            print(f"[remote-w71]   WARN {fname} download attempt {attempt}/8: {exc}")
            time.sleep(4)
    else:
        raise RuntimeError(f"Failed to download {fname}")

for repo_id in (
    "facebook/esmfold_v1",
    "airkingbd/dplm2_650m",
    "airkingbd/struct_tokenizer",
    "westlake-repl/SaProt_650M_AF2_inverse_folding",
    "hugohrban/progen2-xlarge",
    "lightonai/RITA_m",
    "lightonai/RITA_xl",
    "nferruz/ZymCTRL",
):
    snapshot_download(repo_id)
    print(f"[remote-w71]   pre-cached {repo_id}.")

# Pre-stage dynamic transformers_modules & tokenizers sequentially to avoid multi-worker race conditions
AutoTokenizer.from_pretrained("facebook/esmfold_v1")
AutoTokenizer.from_pretrained("nferruz/ZymCTRL")
for dyn_repo in ("hugohrban/progen2-xlarge", "lightonai/RITA_m", "lightonai/RITA_xl"):
    AutoConfig.from_pretrained(dyn_repo, trust_remote_code=True)
    AutoTokenizer.from_pretrained(dyn_repo, trust_remote_code=True)
    print(f"[remote-w71]   pre-staged dynamic transformers_modules for {dyn_repo}.")
PY

echo "[remote-w71] verifying PoET-2, Dayhoff, ProGen3 & ESM-3 envs + pre-staging checkpoints..."
"$ENV_ROOT/poet2_env/bin/python" - <<'PY'
import sys, torch
from pathlib import Path
assert torch.cuda.is_available(), f"poet2_env CUDA unavailable (torch={torch.__version__})"
sys.path.insert(0, "/root/plm_gen/repos/PoET-2/src")
from poet_2.models import poet_2_helpers
sys.path.insert(0, "/root/plm_gen/round2")
from gen_matched_nat_w7 import _ensure_poet2_ckpt
p2 = _ensure_poet2_ckpt(Path("/root/plm_gen/inputs/poet2/poet-2.ckpt"))
print(f"[remote-w71]   verified poet2_env (torch={torch.__version__}) + pre-cached {p2} ({p2.stat().st_size:,} bytes).")
PY

"$ENV_ROOT/dayhoff_env/bin/python" - <<'PY'
import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
assert torch.cuda.is_available(), f"dayhoff_env CUDA unavailable (torch={torch.__version__})"
repo_id = "microsoft/Dayhoff-170m-UR90"
snapshot_download(repo_id)
AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
print(f"[remote-w71]   verified dayhoff_env (torch={torch.__version__}) + pre-cached {repo_id}.")
PY

"$ENV_ROOT/progen3_env/bin/python" - <<'PY'
import torch
from huggingface_hub import snapshot_download
from progen3.generator import ProGen3Generator
from progen3.modeling import ProGen3ForCausalLM
assert torch.cuda.is_available(), f"progen3_env CUDA unavailable (torch={torch.__version__})"
repo_id = "Profluent-Bio/progen3-762m"
snapshot_download(repo_id)
print(f"[remote-w71]   verified progen3_env (torch={torch.__version__}) + pre-cached {repo_id}.")
PY

"$ENV_ROOT/esm3_env/bin/python" - <<'PY'
import torch
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig
assert torch.__version__.startswith("2.5.1"), f"Unexpected esm3_env torch version: {torch.__version__}"
assert torch.cuda.is_available(), f"esm3_env CUDA unavailable (torch={torch.__version__})"
_ = ESM3.from_pretrained("esm3_sm_open_v1", device=torch.device("cpu"))
print(f"[remote-w71]   verified esm3_env (torch={torch.__version__}) + pre-cached esm3_sm_open_v1.")
PY

export MAIN_PY="$ENV_ROOT/dplm2_env/bin/python"
export PY_DPLM2="$ENV_ROOT/dplm2_env/bin/python"
export PY_GPT="$ENV_ROOT/dplm2_env/bin/python"
export PY_POET2="$ENV_ROOT/poet2_env/bin/python"
export PY_DAYHOFF="$ENV_ROOT/dayhoff_env/bin/python"
export PY_PROGEN3="$ENV_ROOT/progen3_env/bin/python"
export PY_ESM3="$ENV_ROOT/esm3_env/bin/python"

echo "[remote-w71] === Running round2/run_wave71_all.sh (Phase 0 ESMFold+alloc + Phase 1 17 cells / 31 shards + Phase 2 filter) at $(date -u +%FT%TZ) ==="
bash round2/run_wave71_all.sh

if [ ! -f "$FILT_DIR/_ALL_DONE" ]; then
  echo "[remote-w71] ERROR: $FILT_DIR/_ALL_DONE sentinel missing after run_wave71_all.sh!" >&2
  exit 1
fi

echo "[remote-w71] === WAVE 7.1 BACKFILL GENERATION COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh "$FILT_DIR"/w71_*.fasta "$FILT_DIR"/w71_matched_pairs.tsv "$FILT_DIR"/wave71_filter_summary.txt
echo "0" > /root/plm_gen/wave71.done
