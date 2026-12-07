#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen_lora33
rm -f /root/plm_gen_lora33/job.done /root/plm_gen_lora33/job.failed

on_err() { local rc=$?; echo "[remote-lora33] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_gen_lora33/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_gen_lora33/job.done ] && [ ! -f /root/plm_gen_lora33/job.failed ] && echo "EXIT:${rc}" > /root/plm_gen_lora33/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-lora33] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 4, f'Need >=4 GPUs, got {torch.cuda.device_count()}'"
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

"$PY_BIN" - <<'PY'
import os, ssl, time, urllib.request, torch
esm_ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(esm_ckpt, exist_ok=True)
esm_base = "https://dl.fbaipublicfiles.com/fair-esm"
files = [
    (f"{esm_base}/models/esm2_t33_650M_UR50D.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D.pt"), 2_500_000_000),
    (f"{esm_base}/regression/esm2_t33_650M_UR50D-contact-regression.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D-contact-regression.pt"), 1_000),
]
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
for url, dst, min_bytes in files:
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes: continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0 and min_bytes > 100_000: req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=45) as r:
                code = getattr(r, "status", 200)
                if code == 200 and have > 0: have = 0
                cl = r.headers.get("Content-Length")
                if cl is not None and expected_total is None: expected_total = have + int(cl)
                with open(part, "ab" if (code == 206 and have > 0) else "wb") as f:
                    while True:
                        chunk = r.read(4 * 1024 * 1024)
                        if not chunk: break
                        f.write(chunk); have += len(chunk)
            if expected_total is not None and have < expected_total: time.sleep(3); continue
            if have < min_bytes: raise RuntimeError(f"Small file: {have}")
            os.replace(part, dst); break
        except Exception as exc:
            print(f"[remote-lora33] WARN attempt {attempt}: {exc}", flush=True); time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted download attempts for {dst}")
PY

"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_lora33/round2/v4_split
OUT_ROOT="/root/plm_gen_lora33/round2/esm2_v44_lora_all33"
mkdir -p "${OUT_ROOT}"

EXTRA_ARGS_ARR=()
if [ -s /root/plm_gen_lora33/.extra_args ]; then
  mapfile -t EXTRA_ARGS_ARR < /root/plm_gen_lora33/.extra_args
fi

echo "[remote-lora33] === Launching Pure Pangram All-Layer (L1..33) LoRA r=2,4,8 (rslora, lr=2.8e-4, 4ep/3ep) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_esm2_v44_sweep.py \
  --phase lora \
  --v4-split-dir /root/plm_gen_lora33/round2/v4_split \
  --out-dir "${OUT_ROOT}" \
  --oob-shards 1 \
  --lora-ranks 2,4,8 \
  --lora-alpha-mode rslora \
  --lora-rslora-alpha 4.0 \
  --lora-folds 0,1 \
  --lora-start-layer 1 \
  --lora-early-cutoff 11 \
  --lora-lr 2.8e-4 \
  --lora-early-lr-mult 0.75 \
  --lora-head-lr 5.0e-5 \
  --lora-epochs 4 \
  --lora-gen-epochs 3 \
  --lora-micro-batch-size 32 \
  --lora-effective-batch-size 256 \
  --lora-eval-batch-size 128 \
  --lora-ckpt-every-n 0 \
  "${EXTRA_ARGS_ARR[@]}" \
  2>&1 | tee "${OUT_ROOT}/esm2_v44_lora_all33_gpu.log"

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_lora33/job.done
echo "[remote-lora33] === ALL-LAYER LORA COMPLETE at $(date -u +%FT%TZ) ==="
