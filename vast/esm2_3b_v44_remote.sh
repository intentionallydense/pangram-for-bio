#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_esm2_3b_v44
rm -f /root/plm_gen_esm2_3b_v44/job.done /root/plm_gen_esm2_3b_v44/job.failed

on_err() { local rc=$?; echo "[remote-esm2-3b] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_esm2_3b_v44/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_esm2_3b_v44/job.done ] && [ ! -f /root/plm_gen_esm2_3b_v44/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_esm2_3b_v44/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ -f /root/plm_gen_esm2_3b_v44/.run_env ]; then
  # shellcheck disable=SC1091
  source /root/plm_gen_esm2_3b_v44/.run_env
fi

ESM2_3B_MODEL_ID="${ESM2_3B_MODEL_ID:-esm2_t36_3B_UR50D}"
ESM2_3B_MODE="${ESM2_3B_MODE:-both}"
ESM2_3B_FOLDS="${ESM2_3B_FOLDS:-0}"
ESM2_3B_GEN_PROTOCOLS="${ESM2_3B_GEN_PROTOCOLS:-loao_Dayhoff,loao_EvoDiff}"
ESM2_3B_FROZEN_FOLDS="${ESM2_3B_FROZEN_FOLDS:-${ESM2_3B_FOLDS}}"
ESM2_3B_FROZEN_GEN_PROTOCOLS="${ESM2_3B_FROZEN_GEN_PROTOCOLS:-${ESM2_3B_GEN_PROTOCOLS}}"
ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS="${ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS:-0}"
ESM2_3B_LORA_FOLDS="${ESM2_3B_LORA_FOLDS:-${ESM2_3B_FOLDS}}"
ESM2_3B_LORA_GEN_PROTOCOLS="${ESM2_3B_LORA_GEN_PROTOCOLS:-${ESM2_3B_GEN_PROTOCOLS}}"
ESM2_3B_FIXED_LAYERS="${ESM2_3B_FIXED_LAYERS:-}"
ESM2_3B_LORA_RANKS="${ESM2_3B_LORA_RANKS:-4,8}"
ESM2_3B_LORA_GEN_RANKS="${ESM2_3B_LORA_GEN_RANKS:-8}"
ESM2_3B_EXTRACT_BS="${ESM2_3B_EXTRACT_BS:-64}"
ESM2_3B_LORA_MICRO_BS="${ESM2_3B_LORA_MICRO_BS:-16}"
ESM2_3B_LORA_EVAL_BS="${ESM2_3B_LORA_EVAL_BS:-32}"
ESM2_3B_LORA_CKPT_EVERY_N="${ESM2_3B_LORA_CKPT_EVERY_N:-4}"

echo "[remote-esm2-3b] host=$(hostname) date=$(date -u +%FT%TZ) mode=${ESM2_3B_MODE} frozen_folds=${ESM2_3B_FROZEN_FOLDS} lora_folds=${ESM2_3B_LORA_FOLDS} ranks=${ESM2_3B_LORA_RANKS} model=${ESM2_3B_MODEL_ID}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(); print(f'python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-esm2-3b] installing lightweight dependencies (pinning preinstalled torch)..."
TORCH_VER="$("$PY_BIN" -c 'import torch; print(torch.__version__)')"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  fair-esm scikit-learn scipy pandas biopython tqdm
"$PY_BIN" -c "import torch, esm; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

echo "[remote-esm2-3b] pre-staging ${ESM2_3B_MODEL_ID} weights into torch hub cache (prevents multi-GPU download races)..."
ESM2_3B_MODEL_ID="${ESM2_3B_MODEL_ID}" "$PY_BIN" - <<'PY'
import os, time, esm
mid = os.environ["ESM2_3B_MODEL_ID"]
t0 = time.time()
if mid == "esm2_t36_3B_UR50D":
    m, _ = esm.pretrained.esm2_t36_3B_UR50D()
else:
    m, _ = esm.pretrained.load_model_and_alphabet(mid)
print(f"[remote-esm2-3b] cached {mid} (layers={len(m.layers)}, d_emb={m.embed_dim}) in {time.time() - t0:.1f}s", flush=True)
del m
PY

echo "[remote-esm2-3b] running pre-flight ESM-2 3B padding + Ubiquitin MLM + 3-step bf16 LoRA smoke test..."
"$PY_BIN" -u round2/train_esm2_3b_v44_lora.py \
  --smoke-test-esm2-3b \
  --model-id "${ESM2_3B_MODEL_ID}" \
  --lora-ranks "${ESM2_3B_LORA_RANKS}" \
  --lora-micro-batch-size "${ESM2_3B_LORA_MICRO_BS}" \
  --lora-ckpt-every-n "${ESM2_3B_LORA_CKPT_EVERY_N}"

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_esm2_3b_v44/round2/v4_split

FROZEN_OUT="/root/plm_gen_esm2_3b_v44/round2/esm2_3b_v44_frozen"
LORA_OUT="/root/plm_gen_esm2_3b_v44/round2/esm2_3b_v44_lora"
mkdir -p "${FROZEN_OUT}" "${LORA_OUT}"

if [ "${ESM2_3B_MODE}" = "both" ] || [ "${ESM2_3B_MODE}" = "frozen" ]; then
  echo "[remote-esm2-3b] === Launching ESM-2 3B v4.4 Frozen Multi-Layer (folds=${ESM2_3B_FROZEN_FOLDS}, gen=${ESM2_3B_FROZEN_GEN_PROTOCOLS:-none}) at $(date -u +%FT%TZ) ==="
  FROZEN_ARGS=(
    --model-id "${ESM2_3B_MODEL_ID}"
    --v4-split-dir /root/plm_gen_esm2_3b_v44/round2/v4_split
    --out-dir "${FROZEN_OUT}"
    --oob-shards 1
    --folds "${ESM2_3B_FROZEN_FOLDS}"
    --gen-protocols "${ESM2_3B_FROZEN_GEN_PROTOCOLS}"
    --max-parallel-folds "${ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS}"
    --extract-batch-size "${ESM2_3B_EXTRACT_BS}"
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
  if [ -n "${ESM2_3B_FIXED_LAYERS}" ]; then
    FROZEN_ARGS+=(--fixed-layers "${ESM2_3B_FIXED_LAYERS}")
  fi
  "$PY_BIN" -u round2/train_esm2_3b_v44_frozen.py "${FROZEN_ARGS[@]}" \
    2>&1 | tee "${FROZEN_OUT}/esm2_3b_v44_frozen_gpu.log"
fi

if [ "${ESM2_3B_MODE}" = "both" ] || [ "${ESM2_3B_MODE}" = "lora" ]; then
  echo "[remote-esm2-3b] === Launching ESM-2 3B v4.4 All-Layer (L1..36) Attention-Only rsLoRA (folds=${ESM2_3B_LORA_FOLDS}, ranks=${ESM2_3B_LORA_RANKS}, gen=${ESM2_3B_LORA_GEN_PROTOCOLS:-none}) at $(date -u +%FT%TZ) ==="
  "$PY_BIN" -u round2/train_esm2_3b_v44_lora.py \
    --phase all \
    --v4-split-dir /root/plm_gen_esm2_3b_v44/round2/v4_split \
    --out-dir "${LORA_OUT}" \
    --esm2-3b-frozen-dir "${FROZEN_OUT}" \
    --model-id "${ESM2_3B_MODEL_ID}" \
    --oob-shards 1 \
    --folds "${ESM2_3B_LORA_FOLDS}" \
    --gen-protocols "${ESM2_3B_LORA_GEN_PROTOCOLS}" \
    --extract-batch-size "${ESM2_3B_EXTRACT_BS}" \
    --lora-ranks "${ESM2_3B_LORA_RANKS}" \
    --lora-gen-ranks "${ESM2_3B_LORA_GEN_RANKS}" \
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
    --lora-micro-batch-size "${ESM2_3B_LORA_MICRO_BS}" \
    --lora-effective-batch-size 256 \
    --lora-eval-batch-size "${ESM2_3B_LORA_EVAL_BS}" \
    --lora-ckpt-every-n "${ESM2_3B_LORA_CKPT_EVERY_N}" \
    --skip-split-gate \
    2>&1 | tee "${LORA_OUT}/esm2_3b_v44_lora_gpu.log"
fi

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_esm2_3b_v44/job.done
echo "[remote-esm2-3b] === ESM-2 3B v4.4 (${ESM2_3B_MODE}) COMPLETE at $(date -u +%FT%TZ) ==="
