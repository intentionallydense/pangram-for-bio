#!/usr/bin/env bash
# vast/v27_lora_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/v27_all.done /root/plm_gen/v27_all.failed

on_err() {
  local rc=$?
  echo "[remote-v27] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/v27_all.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/v27_all.done ] && [ ! -f /root/plm_gen/v27_all.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/v27_all.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-v27] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in ' + '$PY_BIN'; print('[remote-v27] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-v27] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-v27] installing mmseqs2 static binary (for <25%-ID OOB val isolation & Section 3b FP audit)..."
  curl --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 15 -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

echo "[remote-v27] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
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
        print(f"[remote-v27]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-v27]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-v27]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-v27]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-v27]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-v27]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.extra_train_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.extra_train_args || true
fi

echo "[remote-v27] === Running CUDA pre-flight checks (test_v27_detector_head.py + test_v27_lora_pipeline.py --fast-preflight) ==="
"$PY_BIN" -u round2/test_v27_detector_head.py
"$PY_BIN" -u round2/test_v27_lora_pipeline.py --fast-preflight

echo "[remote-v27] === Launching PerTokenDetector v2.7 Training & Benchmark (args: ${EXTRA_ARGS_ARR[*]:-default}) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta \
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_v26.fasta \
  --wave5-dir /root/plm_gen/sequences_wave5_filtered \
  --wave55-dir /root/plm_gen/sequences_wave55_filtered \
  --wave6-dir /root/plm_gen/sequences_wave6_filtered \
  --w55-clean-manifest /root/plm_gen/round2/w55_holdout_clean_manifest.tsv \
  --w55-train-excl-tsv /root/plm_gen/round2/w55_train_leak_exclusions.tsv \
  --aux-v26-strict-excl-tsv /root/plm_gen/round2/aux_v26_strict_exclusions.tsv \
  --v24-ref-oof /root/plm_gen/round2/oof_predictions_v2_4.tsv \
  --v24-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_4.tsv \
  --v25-ref-oof /root/plm_gen/round2/oof_predictions_v2_5.tsv \
  --v25-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_5.tsv \
  --v26-ref-oof /root/plm_gen/round2/oof_predictions_v2_6.tsv \
  --v26-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_6.tsv \
  --raw-cache-dir /root/plm_gen/_v27_raw_cache \
  --checkpoint-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_7.pt \
  --fold-checkpoints-out /root/plm_gen/round2/checkpoints/pertoken_detector_v2_7_folds.pt \
  --oof-out /root/plm_gen/round2/oof_predictions_v2_7.tsv \
  --w55-stress-out /root/plm_gen/round2/wave55_stress_predictions_v2_7.tsv \
  --report-out /root/plm_gen/round2/train_lora_detector_v2_7_report.txt \
  "${EXTRA_ARGS_ARR[@]}"

rm -rf /root/plm_gen/_v27_raw_cache || true

echo "[remote-v27] === v2.7 COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  /root/plm_gen/round2/checkpoints/pertoken_detector_v2_7*.pt \
  /root/plm_gen/round2/oof_predictions_v2_7.tsv \
  /root/plm_gen/round2/wave55_stress_predictions_v2_7.tsv \
  /root/plm_gen/round2/train_lora_detector_v2_7_report.txt
echo "0" > /root/plm_gen/v27_all.done
