#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_progen3_lora
rm -f /root/plm_gen_progen3_lora/job.done /root/plm_gen_progen3_lora/job.failed

on_err() { local rc=$?; echo "[remote-progen3-lora] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_progen3_lora/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_progen3_lora/job.done ] && [ ! -f /root/plm_gen_progen3_lora/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_progen3_lora/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-progen3-lora] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(); print(f'python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-progen3-lora] installing ProGen3 dependencies (pinning preinstalled torch)..."
TORCH_VER="$("$PY_BIN" -c 'import torch; print(torch.__version__)')"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "setuptools<81" wheel packaging ninja einops \
  "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
  fair-esm scikit-learn scipy pandas biopython click tqdm
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"
"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

echo "[remote-progen3-lora] pre-staging Profluent-Bio/progen3-3b..."
"$PY_BIN" - <<'PY'
import time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download("Profluent-Bio/progen3-3b")
print(f"[remote-progen3-lora] snapshot_download ready in {time.time() - t0:.1f}s", flush=True)
PY

EXTRA_ARGS_ARR=()
if [ -s /root/plm_gen_progen3_lora/.extra_args ]; then
  mapfile -t EXTRA_ARGS_ARR < /root/plm_gen_progen3_lora/.extra_args
fi

echo "[remote-progen3-lora] running pre-flight ProGen3 tokenizer + hidden-state parity + 3-step MegaBlocks bf16 smoke test..."
"$PY_BIN" -u round2/train_progen3_v44_lora.py \
  --smoke-test-progen3 \
  --model-id Profluent-Bio/progen3-3b \
  --lora-ranks 8 \
  --lora-micro-batch-size 16 \
  --lora-ckpt-every-n 0 \
  "${EXTRA_ARGS_ARR[@]}"

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_progen3_lora/round2/v4_split
OUT_ROOT="/root/plm_gen_progen3_lora/round2/progen3_3b_v44_lora"
mkdir -p "${OUT_ROOT}"

echo "[remote-progen3-lora] === Launching ProGen3-3B v4.4 All-Layer (L1..24) Attention-Only rsLoRA at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_progen3_v44_lora.py \
  --phase all \
  --v4-split-dir /root/plm_gen_progen3_lora/round2/v4_split \
  --out-dir "${OUT_ROOT}" \
  --model-id Profluent-Bio/progen3-3b \
  --oob-shards 1 \
  --folds 0 \
  --gen-protocols "" \
  --extract-batch-size 64 \
  --lora-ranks 8 \
  --lora-alpha-mode rslora \
  --lora-rslora-alpha 4.0 \
  --lora-start-layer 1 \
  --lora-early-cutoff 8 \
  --lora-rev-prob 0.5 \
  --lora-lr 2.8e-4 \
  --lora-early-lr-mult 0.75 \
  --lora-head-lr 5.0e-5 \
  --lora-head-wd 0.03 \
  --lora-wd 0.05 \
  --lora-epochs 4 \
  --lora-gen-epochs 3 \
  --lora-micro-batch-size 16 \
  --lora-effective-batch-size 256 \
  --lora-eval-batch-size 64 \
  --lora-ckpt-every-n 0 \
  "${EXTRA_ARGS_ARR[@]}" \
  2>&1 | tee "${OUT_ROOT}/progen3_3b_v44_lora_gpu.log"

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_progen3_lora/job.done
echo "[remote-progen3-lora] === PROGEN3-3B ALL-LAYER LORA COMPLETE at $(date -u +%FT%TZ) ==="
