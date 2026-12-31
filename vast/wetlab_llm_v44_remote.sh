#!/usr/bin/env bash
# vast/wetlab_llm_v44_remote.sh — detached inference-only GPU worker under /root/plm_wetlab.
set -euo pipefail
cd /root/plm_wetlab
rm -f /root/plm_wetlab/job.done /root/plm_wetlab/job.failed

on_err() { local rc=$?; echo "[remote-wetlab] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_wetlab/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_wetlab/job.done ] && [ ! -f /root/plm_wetlab/job.failed ] && echo "EXIT:${rc}" > /root/plm_wetlab/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

echo "[remote-wetlab] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

PY_BIN="$(command -v python3)"
TORCH_VER="$("$PY_BIN" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')"
echo "[remote-wetlab] python=${PY_BIN} torch=${TORCH_VER}"
printf 'torch==%s\nnumpy<2\nsetuptools<81\n' "${TORCH_VER}" > /tmp/torch_pin.txt

echo "[remote-wetlab] installing SOTA evaluator packages..."
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "setuptools<81" wheel packaging ninja einops safetensors "numpy<2" \
  "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
  scikit-learn scipy pandas click tqdm sentencepiece protobuf fair-esm peft

"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"

"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

echo "[remote-wetlab] smoke-import check..."
"$PY_BIN" - <<'PY'
import sys
from pathlib import Path
import torch, transformers, peft, safetensors, flash_attn, megablocks, esm
from progen3.modeling import ProGen3ForCausalLM
from progen3.batch_preparer import ProGen3BatchPreparer

sys.path.insert(0, "/root/plm_wetlab/round2")
import eval_lockbox_v44_regimes as ev
import eval_wetlab_llm_v44 as ev_w
rel_root = Path("/root/plm_wetlab/releases")
for tag, sub, script, cls in (
    ("esm2_3b", "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B"),
    ("esmc_600m", "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC"),
    ("progen3_3b", "proteinlens-progen3-3b-v44", "infer_proteinlens_progen3.py", "ProteinLensProGen3"),
):
    mod = ev._load_module(f"smoke_{tag}", rel_root / sub / script)
    assert hasattr(mod, cls), f"{script} missing {cls}"
print("[remote-wetlab] smoke-import PASSED")
PY

echo "[remote-wetlab] staging ESM-2 3B fair-esm checkpoint..."
"$PY_BIN" - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t36_3B_UR50D.pt": "esm2_t36_3B_UR50D.pt",
    f"{base}/regression/esm2_t36_3B_UR50D-contact-regression.pt": "esm2_t36_3B_UR50D-contact-regression.pt",
}
ctx = ssl.create_default_context()
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print(f"  [cached] {name}")
        continue
    print(f"  [downloading] {name}...", flush=True)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(url, context=ctx, timeout=600) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
PY

echo "[remote-wetlab] === RUNNING 5-WAY SOTA EVALUATION ON 5,718 SEQUENCES ==="
"$PY_BIN" -u /root/plm_wetlab/round2/eval_wetlab_llm_v44.py \
  --work-dir /root/plm_wetlab/round2/eval_wetlab_llm_v44 \
  --releases-dir /root/plm_wetlab/releases \
  --nat-npz /root/plm_wetlab/round2/eval_wetlab_llm_v44/nat_inrange_sota_5fold.npz \
  --device cuda:0

touch /root/plm_wetlab/job.done
echo "[remote-wetlab] === COMPLETE at $(date -u +%FT%TZ) ==="
