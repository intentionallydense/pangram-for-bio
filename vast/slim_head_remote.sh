#!/usr/bin/env bash
# vast/slim_head_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/slim_all.done /root/plm_gen/slim_all.failed

on_err() {
  local rc=$?
  echo "[remote-slim] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/slim_all.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/slim_all.done ] && [ ! -f /root/plm_gen/slim_all.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/slim_all.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-slim] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in ' + '$PY_BIN'; print('[remote-slim] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-slim] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

echo "[remote-slim] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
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
        print(f"[remote-slim]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-slim]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-slim]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-slim]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-slim]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-slim]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.extra_train_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.extra_train_args || true
fi

echo "[remote-slim] === Running CUDA pre-flight check (round2/test_slim_head_v26.py --fast-preflight) ==="
"$PY_BIN" -u round2/test_slim_head_v26.py --fast-preflight

echo "[remote-slim] === Launching Slim Detector Head Shootout on v2.6 Data (args: ${EXTRA_ARGS_ARR[*]:-default}) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/eval_slim_head_v26.py \
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta \
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_v26.fasta \
  --wave5-dir /root/plm_gen/sequences_wave5_filtered \
  --wave55-dir /root/plm_gen/sequences_wave55_filtered \
  --wave6-dir /root/plm_gen/sequences_wave6_filtered \
  --v26-ref-oof /root/plm_gen/round2/oof_predictions_v2_6.tsv \
  --v26-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_6.tsv \
  --slim-report-out /root/plm_gen/round2/eval_slim_head_v26_report.txt \
  --slim-preds-out /root/plm_gen/round2/slim_head_v26_predictions.tsv \
  --slim-ckpt-out /root/plm_gen/round2/checkpoints/slim_head_v26_fold0.pt \
  "${EXTRA_ARGS_ARR[@]}"

echo "[remote-slim] === SLIM SHOOTOUT COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  /root/plm_gen/round2/eval_slim_head_v26_report.txt \
  /root/plm_gen/round2/slim_head_v26_predictions.tsv \
  /root/plm_gen/round2/checkpoints/slim_head_v26_fold0.pt
echo "0" > /root/plm_gen/slim_all.done
