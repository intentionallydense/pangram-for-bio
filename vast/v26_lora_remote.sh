#!/usr/bin/env bash
# vast/v26_lora_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/v26_all.done /root/plm_gen/v26_all.failed

on_err() {
  local rc=$?
  echo "[remote-v26] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/v26_all.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/v26_all.done ] && [ ! -f /root/plm_gen/v26_all.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/v26_all.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-v26] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in ' + '$PY_BIN'; print('[remote-v26] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-v26] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

echo "[remote-v26] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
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
        print(f"[remote-v26]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-v26]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-v26]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-v26]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-v26]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-v26]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.extra_train_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.extra_train_args || true
fi

if ls /root/plm_gen/sequences_wave6_filtered/*.fasta >/dev/null 2>&1; then
  echo "[remote-v26] Detected optional Wave-6 filtered FASTAs in /root/plm_gen/sequences_wave6_filtered/"
else
  echo "[remote-v26] No Wave-6 FASTAs present; proceeding with Wave 1-5.5 + 4-stratum AuxNat v2.6"
fi

echo "[remote-v26] === Running CUDA pre-flight check (round2/test_v26_lora_pipeline.py --fast-preflight) ==="
"$PY_BIN" -u round2/test_v26_lora_pipeline.py --fast-preflight

echo "[remote-v26] === Launching PerTokenDetector v2.6 Training & Benchmark (args: ${EXTRA_ARGS_ARR[*]:-default}) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_6.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta \
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_v26.fasta \
  --wave5-dir /root/plm_gen/sequences_wave5_filtered \
  --wave55-dir /root/plm_gen/sequences_wave55_filtered \
  --wave6-dir /root/plm_gen/sequences_wave6_filtered \
  --v24-ref-oof /root/plm_gen/round2/oof_predictions_v2_4.tsv \
  --v24-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_4.tsv \
  --v25-ref-oof /root/plm_gen/round2/oof_predictions_v2_5.tsv \
  --v25-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_5.tsv \
  --raw-cache-dir /root/plm_gen/_v26_raw_cache \
  --checkpoint-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_6.pt \
  --fold-checkpoints-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_6_folds.pt \
  --midlayer-acts-out /root/plm_gen/round2/checkpoints/v2_6_eval_L6_L12_activations.pt \
  --oof-out /root/plm_gen/round2/oof_predictions_v2_6.tsv \
  --w55-stress-out /root/plm_gen/round2/wave55_stress_predictions_v2_6.tsv \
  --report-out /root/plm_gen/round2/train_lora_detector_v2_6_report.txt \
  "${EXTRA_ARGS_ARR[@]}"

rm -rf /root/plm_gen/_v26_raw_cache || true

echo "[remote-v26] === v2.6 COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  /root/plm_gen/round2/checkpoints/pertoken_detector_v2_6*.pt \
  /root/plm_gen/round2/checkpoints/v2_6_eval_L6_L12_activations.pt \
  /root/plm_gen/round2/oof_predictions_v2_6.tsv \
  /root/plm_gen/round2/wave55_stress_predictions_v2_6.tsv \
  /root/plm_gen/round2/train_lora_detector_v2_6_report.txt
echo "0" > /root/plm_gen/v26_all.done
