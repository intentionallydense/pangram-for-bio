#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_progen3
rm -f /root/plm_gen_progen3/job.done /root/plm_gen_progen3/job.failed

on_err() { local rc=$?; echo "[remote-progen3] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_progen3/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_progen3/job.done ] && [ ! -f /root/plm_gen_progen3/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_progen3/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-progen3] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(); print(f'python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-progen3] installing ProGen3 dependencies (pinning preinstalled torch)..."
TORCH_VER="$("$PY_BIN" -c 'import torch; print(torch.__version__)')"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "setuptools<81" wheel packaging ninja einops \
  "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
  scikit-learn scipy pandas biopython click tqdm
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"
"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

echo "[remote-progen3] pre-staging Profluent-Bio/progen3-3b + GPU alignment smoke test..."
"$PY_BIN" - <<'PY'
import sys, time, torch
sys.path.insert(0, "/root/plm_gen_progen3/round2")
from huggingface_hub import snapshot_download
import train_progen3_v44_frozen as p3

t0 = time.time()
snapshot_download("Profluent-Bio/progen3-3b")
print(f"[remote-progen3] snapshot_download ready in {time.time() - t0:.1f}s", flush=True)

model, bp, aa20_ids, d_emb, n_layers = p3._default_progen3_loader("Profluent-Bio/progen3-3b", "cuda:0")
assert d_emb == 1280 and n_layers == 24, f"Unexpected ProGen3-3B dims: d={d_emb}, L={n_layers}"
aa20_t = torch.tensor(aa20_ids, device="cuda:0", dtype=torch.long)
specs = [
    ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "DEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRST", 4),
    ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ", "TAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG", 3),
]
# Note: prepare_esm_input sets tok_off = 1 + esm_off -> esm_off = tok_off - 1
specs_ok = [
    ("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "DEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRST", 3),  # esm_off=2
    ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQ", "TAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG", 3),  # esm_off=2
]
reps, lp20, aa_np = p3._progen3_forward_aligned(
    model, bp, specs_ok, [4, 17, 24], aa20_t, torch.device("cuda:0"), direction_mode="bidir", verify_alignment=True
)
for k, sp in enumerate(specs_ok):
    assert reps[24][k].shape == (len(sp[1]), 1280) and torch.isfinite(reps[24][k]).all()
    assert lp20[k].shape == (len(sp[1]), 20) and torch.isfinite(lp20[k]).all()
print("[remote-progen3] GPU SMOKE TEST PASS (N->C & C->N alignment + MegaBlocks + FlashAttn verified)!", flush=True)
del model
torch.cuda.empty_cache()
PY

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_progen3/round2/v4_split
OUT_ROOT="/root/plm_gen_progen3/round2/progen3_3b_v44_frozen"
mkdir -p "${OUT_ROOT}"

EXTRA_ARGS_ARR=()
if [ -s /root/plm_gen_progen3/.extra_args ]; then
  mapfile -t EXTRA_ARGS_ARR < /root/plm_gen_progen3/.extra_args
fi

echo "[remote-progen3] === Launching ProGen3-3B v4.4 Frozen Multi-Layer Study at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_progen3_v44_frozen.py \
  --model-id Profluent-Bio/progen3-3b \
  --direction-mode bidir \
  --v4-split-dir /root/plm_gen_progen3/round2/v4_split \
  --out-dir "${OUT_ROOT}" \
  --oob-shards 1 \
  --layers 4,9,13,17,20,22,23,24 \
  --stage1-k-basis 72 \
  --k-basis 128 \
  --n-pcs 64 \
  --stats-mode logit2 \
  --extract-batch-size 64 \
  --folds 0,1,2,3,4 \
  --greedy-seeds 2 \
  --seeds 3 \
  --gen-seeds 3 \
  --head-d-model 128 \
  "${EXTRA_ARGS_ARR[@]}" \
  2>&1 | tee "${OUT_ROOT}/progen3_3b_v44_frozen_gpu.log"

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_progen3/job.done
echo "[remote-progen3] === PROGEN3-3B FROZEN STUDY COMPLETE at $(date -u +%FT%TZ) ==="
