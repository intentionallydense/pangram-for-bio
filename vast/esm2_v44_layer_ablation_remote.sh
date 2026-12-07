#!/usr/bin/env bash
# vast/esm2_v44_layer_ablation_remote.sh — runs detached on the rented 80GB Vast instance under /root/plm_gen_ablation.
set -euo pipefail

cd /root/plm_gen_ablation
rm -f /root/plm_gen_ablation/ablation.done /root/plm_gen_ablation/ablation.failed

on_err() {
  local rc=$?
  echo "[remote-esm2-ablation] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen_ablation/ablation.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen_ablation/ablation.done ] && [ ! -f /root/plm_gen_ablation/ablation.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen_ablation/ablation.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-esm2-ablation] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 1; print(f'[remote-esm2-ablation] python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-esm2-ablation] installing fair-esm, scikit-learn, scipy..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

echo "[remote-esm2-ablation] pre-staging ESM-2 650M checkpoint (Range-resuming downloader)..."
"$PY_BIN" - <<'PY'
import os, ssl, time, urllib.request, torch

esm_ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(esm_ckpt, exist_ok=True)
esm_base = "https://dl.fbaipublicfiles.com/fair-esm"
files = [
    (f"{esm_base}/models/esm2_t33_650M_UR50D.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D.pt"), 2_500_000_000),
    (f"{esm_base}/regression/esm2_t33_650M_UR50D-contact-regression.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D-contact-regression.pt"), 1_000),
]

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

for url, dst, min_bytes in files:
    name = os.path.basename(dst)
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"[remote-esm2-ablation]   cached: {dst} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0 and min_bytes > 100_000:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-esm2-ablation]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=45) as r:
                code = getattr(r, "status", 200)
                if code == 200 and have > 0:
                    have = 0
                cl = r.headers.get("Content-Length")
                if cl is not None and expected_total is None:
                    expected_total = have + int(cl)
                mode = "ab" if (code == 206 and have > 0) else "wb"
                last_log = have
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if have - last_log >= 256 * 1024 * 1024:
                            mb_s = (have / 1e6) / max(0.1, time.time() - t0)
                            print(f"[remote-esm2-ablation]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-esm2-ablation]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-esm2-ablation]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

echo "[remote-esm2-ablation] === Pre-flight v4.4 split gate ==="
"$PY_BIN" -u round2/pre_gpu_split_gate.py --split-dir /root/plm_gen_ablation/round2/v4_split

OUT_ROOT="/root/plm_gen_ablation/round2/esm2_v44_layer_ablation"
mkdir -p "${OUT_ROOT}"

EXTRA_ARGS_ARR=()
if [ -s /root/plm_gen_ablation/.ablation_extra_args ]; then
  mapfile -t EXTRA_ARGS_ARR < /root/plm_gen_ablation/.ablation_extra_args
fi

echo "[remote-esm2-ablation] === Launching ESM-2 650M v4.4 Layer & Stats Ablation at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_esm2_v44_layer_ablation.py \
  --v4-split-dir /root/plm_gen_ablation/round2/v4_split \
  --out-dir "${OUT_ROOT}" \
  --oob-shards 1 \
  --layers 6,12,18,24,27,30,32,33 \
  --n-pcs-per-layer 32 \
  --k-basis 72 \
  --extract-batch-size 128 \
  --max-layers 3 \
  --greedy-seeds 2 \
  --confirm-folds 0,1 \
  --confirm-seeds 3 \
  --loao-protocols loao_PoET-2,loao_EvoDiff,loao_Dayhoff,loao_ProtMamba \
  --loao-seeds 2 \
  --head-d-model 128 \
  "${EXTRA_ARGS_ARR[@]}" \
  2>&1 | tee "${OUT_ROOT}/esm2_v44_layer_ablation_gpu.log"

echo "DONE $(date -u +%FT%TZ)" > /root/plm_gen_ablation/ablation.done
echo "[remote-esm2-ablation] === ABLATION COMPLETE at $(date -u +%FT%TZ) ==="
