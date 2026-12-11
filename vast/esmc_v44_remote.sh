#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_esmc_v44
rm -f /root/plm_gen_esmc_v44/job.done /root/plm_gen_esmc_v44/job.failed

on_err() { local rc=$?; echo "[remote-esmc] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_esmc_v44/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_esmc_v44/job.done ] && [ ! -f /root/plm_gen_esmc_v44/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_esmc_v44/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ -f /root/plm_gen_esmc_v44/.run_env ]; then
  # shellcheck disable=SC1091
  source /root/plm_gen_esmc_v44/.run_env
fi

ESMC_MODEL_ID="${ESMC_MODEL_ID:-biohub/ESMC-600M}"
ESMC_MODE="${ESMC_MODE:-both}"
ESMC_FOLDS="${ESMC_FOLDS:-0}"
ESMC_GEN_PROTOCOLS="${ESMC_GEN_PROTOCOLS:-}"
ESMC_FROZEN_FOLDS="${ESMC_FROZEN_FOLDS:-${ESMC_FOLDS}}"
ESMC_FROZEN_GEN_PROTOCOLS="${ESMC_FROZEN_GEN_PROTOCOLS:-${ESMC_GEN_PROTOCOLS}}"
ESMC_FROZEN_MAX_PARALLEL_FOLDS="${ESMC_FROZEN_MAX_PARALLEL_FOLDS:-0}"
ESMC_LORA_FOLDS="${ESMC_LORA_FOLDS:-${ESMC_FOLDS}}"
ESMC_LORA_GEN_PROTOCOLS="${ESMC_LORA_GEN_PROTOCOLS:-${ESMC_GEN_PROTOCOLS}}"
ESMC_FIXED_LAYERS="${ESMC_FIXED_LAYERS:-}"
ESMC_LORA_RANKS="${ESMC_LORA_RANKS:-8}"
ESMC_EXTRACT_BS="${ESMC_EXTRACT_BS:-128}"
ESMC_LORA_MICRO_BS="${ESMC_LORA_MICRO_BS:-16}"
ESMC_LORA_CKPT_EVERY_N="${ESMC_LORA_CKPT_EVERY_N:-0}"

echo "[remote-esmc] host=$(hostname) date=$(date -u +%FT%TZ) mode=${ESMC_MODE} frozen_folds=${ESMC_FROZEN_FOLDS} lora_folds=${ESMC_LORA_FOLDS} ranks=${ESMC_LORA_RANKS} model=${ESMC_MODEL_ID}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(); print(f'python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-esmc] installing lightweight dependencies (pinning preinstalled torch)..."
TORCH_VER="$("$PY_BIN" -c 'import torch; print(torch.__version__)')"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  safetensors huggingface_hub fair-esm scikit-learn scipy pandas biopython tqdm
"$PY_BIN" -c "import torch, safetensors, huggingface_hub; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

echo "[remote-esmc] pre-staging ${ESMC_MODEL_ID} weights + config + tokenizer..."
ESMC_MODEL_ID="${ESMC_MODEL_ID}" "$PY_BIN" - <<'PY'
import os, time
from huggingface_hub import hf_hub_download
repo = os.environ["ESMC_MODEL_ID"]
t0 = time.time()
for fn in ("config.json", "tokenizer.json", "model.safetensors"):
    p = hf_hub_download(repo_id=repo, filename=fn)
    print(f"[remote-esmc]   cached {fn} -> {p}", flush=True)
print(f"[remote-esmc] HF files ready in {time.time() - t0:.1f}s", flush=True)
PY

echo "[remote-esmc] running pre-flight ESMC-600M strict load + vocab + padding + Ubiquitin MLM + 3-step bf16 LoRA smoke test..."
"$PY_BIN" -u round2/train_esmc_v44_lora.py \
  --smoke-test-esmc \
  --model-id "${ESMC_MODEL_ID}" \
  --lora-ranks "${ESMC_LORA_RANKS}" \
  --lora-micro-batch-size "${ESMC_LORA_MICRO_BS}" \
  --lora-ckpt-every-n "${ESMC_LORA_CKPT_EVERY_N}"

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_esmc_v44/round2/v4_split

FROZEN_OUT="/root/plm_gen_esmc_v44/round2/esmc_600m_v44_frozen"
LORA_OUT="/root/plm_gen_esmc_v44/round2/esmc_600m_v44_lora"
mkdir -p "${FROZEN_OUT}" "${LORA_OUT}"

if [ "${ESMC_MODE}" = "both" ] || [ "${ESMC_MODE}" = "frozen" ]; then
  echo "[remote-esmc] === Launching ESMC-600M v4.4 Frozen Multi-Layer (folds=${ESMC_FROZEN_FOLDS}, gen=${ESMC_FROZEN_GEN_PROTOCOLS:-none}) at $(date -u +%FT%TZ) ==="
  FROZEN_ARGS=(
    --model-id "${ESMC_MODEL_ID}"
    --v4-split-dir /root/plm_gen_esmc_v44/round2/v4_split
    --out-dir "${FROZEN_OUT}"
    --oob-shards 1
    --folds "${ESMC_FROZEN_FOLDS}"
    --gen-protocols "${ESMC_FROZEN_GEN_PROTOCOLS}"
    --max-parallel-folds "${ESMC_FROZEN_MAX_PARALLEL_FOLDS}"
    --extract-batch-size "${ESMC_EXTRACT_BS}"
    --layers "6,13,20,26,30,33,35,36"
    --greedy-seeds 2
    --stage1-k-basis 72
    --k-basis 128
    --n-pcs 64
    --stats-mode logit2
    --seeds 3
    --gen-seeds 3
    --skip-split-gate
  )
  if [ -n "${ESMC_FIXED_LAYERS}" ]; then
    FROZEN_ARGS+=(--fixed-layers "${ESMC_FIXED_LAYERS}")
  fi
  "$PY_BIN" -u round2/train_esmc_v44_frozen.py "${FROZEN_ARGS[@]}" \
    2>&1 | tee "${FROZEN_OUT}/esmc_600m_v44_frozen_gpu.log"
fi

if [ "${ESMC_MODE}" = "both" ] || [ "${ESMC_MODE}" = "lora" ]; then
  echo "[remote-esmc] === Launching ESMC-600M v4.4 All-Layer (L1..36) Attention-Only rsLoRA (folds=${ESMC_LORA_FOLDS}, ranks=${ESMC_LORA_RANKS}, gen=${ESMC_LORA_GEN_PROTOCOLS:-none}) at $(date -u +%FT%TZ) ==="
  "$PY_BIN" -u round2/train_esmc_v44_lora.py \
    --phase all \
    --v4-split-dir /root/plm_gen_esmc_v44/round2/v4_split \
    --out-dir "${LORA_OUT}" \
    --esmc-frozen-dir "${FROZEN_OUT}" \
    --model-id "${ESMC_MODEL_ID}" \
    --oob-shards 1 \
    --folds "${ESMC_LORA_FOLDS}" \
    --gen-protocols "${ESMC_LORA_GEN_PROTOCOLS}" \
    --extract-batch-size "${ESMC_EXTRACT_BS}" \
    --lora-ranks "${ESMC_LORA_RANKS}" \
    --lora-alpha-mode rslora \
    --lora-rslora-alpha 4.0 \
    --lora-start-layer 1 \
    --lora-early-cutoff 12 \
    --lora-lr 2.8e-4 \
    --lora-early-lr-mult 0.75 \
    --lora-head-lr 5.0e-5 \
    --lora-head-wd 0.03 \
    --lora-wd 0.05 \
    --lora-epochs 4 \
    --lora-gen-epochs 3 \
    --lora-micro-batch-size "${ESMC_LORA_MICRO_BS}" \
    --lora-effective-batch-size 256 \
    --lora-eval-batch-size 64 \
    --lora-ckpt-every-n "${ESMC_LORA_CKPT_EVERY_N}" \
    --skip-split-gate \
    2>&1 | tee "${LORA_OUT}/esmc_600m_v44_lora_gpu.log"
fi

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_esmc_v44/job.done
echo "[remote-esmc] === ESMC-600M v4.4 (${ESMC_MODE}) COMPLETE at $(date -u +%FT%TZ) ==="
