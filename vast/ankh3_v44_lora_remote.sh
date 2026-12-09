#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_ankh3
rm -f /root/plm_gen_ankh3/job.done /root/plm_gen_ankh3/job.failed

on_err() { local rc=$?; echo "[remote-ankh3] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_ankh3/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_ankh3/job.done ] && [ ! -f /root/plm_gen_ankh3/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_ankh3/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-ankh3] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(); print(f'python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-ankh3] installing dependencies (pinning preinstalled torch)..."
TORCH_VER="$("$PY_BIN" -c 'import torch; print(torch.__version__)')"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "transformers>=4.44,<4.52" sentencepiece protobuf huggingface_hub safetensors \
  fair-esm scikit-learn scipy
"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

echo "[remote-ankh3] pre-staging ElnaggarLab/ankh3-large..."
"$PY_BIN" - <<'PY'
import time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download("ElnaggarLab/ankh3-large")
print(f"[remote-ankh3] snapshot_download ready in {time.time() - t0:.1f}s", flush=True)
PY

EXTRA_ARGS_ARR=()
if [ -s /root/plm_gen_ankh3/.extra_args ]; then
  mapfile -t EXTRA_ARGS_ARR < /root/plm_gen_ankh3/.extra_args
fi

echo "[remote-ankh3] running pre-flight HF tokenizer + fp32 hidden-state parity + padded bf16 VRAM smoke test..."
"$PY_BIN" -u round2/train_ankh3_v44_lora.py \
  --smoke-test-hf \
  --model-id ElnaggarLab/ankh3-large \
  --ankh3-prefix "[NLU]" \
  --lora-ranks 8 \
  --lora-micro-batch-size 16 \
  --lora-ckpt-every-n 2 \
  "${EXTRA_ARGS_ARR[@]}"

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_ankh3/round2/v4_split
OUT_ROOT="/root/plm_gen_ankh3/round2/ankh3_v44_lora"
mkdir -p "${OUT_ROOT}"

echo "[remote-ankh3] === Launching Ankh3-Large v4.4 All-Layer (L1..48) Attention-Only rsLoRA at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_ankh3_v44_lora.py \
  --phase all \
  --v4-split-dir /root/plm_gen_ankh3/round2/v4_split \
  --out-dir "${OUT_ROOT}" \
  --model-id ElnaggarLab/ankh3-large \
  --ankh3-prefix "[NLU]" \
  --oob-shards 1 \
  --folds 0 \
  --gen-protocols "" \
  --extract-batch-size 64 \
  --lora-ranks 8 \
  --lora-alpha-mode rslora \
  --lora-rslora-alpha 4.0 \
  --lora-start-layer 1 \
  --lora-early-cutoff 16 \
  --lora-lr 2.8e-4 \
  --lora-early-lr-mult 0.75 \
  --lora-head-lr 5.0e-5 \
  --lora-wd 0.05 \
  --lora-epochs 4 \
  --lora-gen-epochs 3 \
  --lora-micro-batch-size 16 \
  --lora-effective-batch-size 256 \
  --lora-eval-batch-size 64 \
  --lora-ckpt-every-n 2 \
  "${EXTRA_ARGS_ARR[@]}" \
  2>&1 | tee "${OUT_ROOT}/ankh3_v44_lora_gpu.log"

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_ankh3/job.done
echo "[remote-ankh3] === ANKH3-LARGE ALL-LAYER LORA COMPLETE at $(date -u +%FT%TZ) ==="
