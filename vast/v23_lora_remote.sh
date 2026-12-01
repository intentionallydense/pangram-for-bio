#!/usr/bin/env bash
# vast/v23_lora_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Installs lightweight deps (`fair-esm scikit-learn scipy`) on top of container PyTorch 2.5.1+cu124,
# pre-stages `esm2_t33_650M_UR50D.pt`, runs `round2/train_lora_detector_v2_3.py`, and deletes the
# temporary `_v23_full1280_store` mmap directory once checkpoints & reports are saved.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/v23_all.done /root/plm_gen/v23_all.failed

on_err() {
  local rc=$?
  echo "[remote-v23] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/v23_all.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/v23_all.done ] && [ ! -f /root/plm_gen/v23_all.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/v23_all.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-v23] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in ' + '$PY_BIN'; print('[remote-v23] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-v23] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

echo "[remote-v23] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
"$PY_BIN" - <<'PY'
import os, ssl, time, urllib.request, torch

ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = [
    (f"{base}/models/esm2_t33_650M_UR50D.pt", "esm2_t33_650M_UR50D.pt", 2_500_000_000),
    (f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt", "esm2_t33_650M_UR50D-contact-regression.pt", 1_000),
]
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

for url, name, min_bytes in files:
    dst = os.path.join(ckpt, name)
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"[remote-v23]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-v23]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-v23]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-v23]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-v23]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-v23]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.extra_train_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.extra_train_args || true
fi

SLOT_ARGS=()
if [[ " ${EXTRA_ARGS_ARR[*]:-} " != *" --gpu-slots "* ]] && [[ " ${EXTRA_ARGS_ARR[*]:-} " != *" --num-gpus "* ]]; then
  AUTO_SLOTS="$("$PY_BIN" - <<'PY'
import torch
n = torch.cuda.device_count()
if 2 <= n < 4:
    min_gb = min(torch.cuda.get_device_properties(i).total_memory / (1024**3) for i in range(n))
    if min_gb >= 44.0:
        slots = [f"cuda:{i}" for _ in range(2) for i in range(n)]
        print(",".join(slots))
PY
)"
  if [ -n "$AUTO_SLOTS" ]; then
    echo "[remote-v23] Detected 48GB+ GPUs with <4 physical cards; packing 2 workers/GPU (--gpu-slots $AUTO_SLOTS)"
    SLOT_ARGS=(--gpu-slots "$AUTO_SLOTS")
  fi
fi

echo "[remote-v23] === Running round2/test_v23_lora_pipeline.py quick sanity check ==="
"$PY_BIN" -u round2/test_v23_lora_pipeline.py

echo "[remote-v23] === Launching PerTokenDetector v2.3 Training & Benchmark at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_3.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta \
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_pool.fasta \
  --wave5-dir /root/plm_gen/sequences_wave5_filtered \
  --wave55-dir /root/plm_gen/sequences_wave55_filtered \
  --raw-cache-dir /root/plm_gen/_v23_raw_cache \
  --full-store-dir /root/plm_gen/_v23_full1280_store \
  --checkpoint-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_3.pt \
  --fold-checkpoints-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_3_folds.pt \
  --oof-out /root/plm_gen/round2/oof_predictions_v2_3.tsv \
  --w55-stress-out /root/plm_gen/round2/wave55_stress_predictions_v2_3.tsv \
  --report-out /root/plm_gen/round2/train_lora_detector_v2_3_report.txt \
  "${SLOT_ARGS[@]}" \
  "${EXTRA_ARGS_ARR[@]}"

rm -rf /root/plm_gen/_v23_full1280_store /root/plm_gen/_v23_raw_cache || true

echo "[remote-v23] === v2.3 COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  /root/plm_gen/round2/checkpoints/pertoken_detector_v2_3*.pt \
  /root/plm_gen/round2/oof_predictions_v2_3.tsv \
  /root/plm_gen/round2/wave55_stress_predictions_v2_3.tsv \
  /root/plm_gen/round2/train_lora_detector_v2_3_report.txt
echo "0" > /root/plm_gen/v23_all.done
