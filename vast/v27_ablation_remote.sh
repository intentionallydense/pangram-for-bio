#!/usr/bin/env bash
# vast/v27_ablation_remote.sh — runs detached on the rented GPU instance under /root/plm_gen.
# Runs the 2-arm v2.7 converged-head ablation sharing a single ESM-2 raw+L12 cache:
#   Arm 1 (clean_186d):   186d (L12+L24+L33, 0 x_global, 0 legacy scalars) + converged Stage-A init (--epochs 16 --stage-b-init-from-head16)
#   Arm 2 (scalars_192d): 192d (L12+L24+L33 + 6 legacy scalars, 0 x_global) + converged Stage-A init (--epochs 16 --stage-b-init-from-head16 --include-legacy-scalars)
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/v27_ablation.done /root/plm_gen/v27_ablation.failed

on_err() {
  local rc=$?
  echo "[remote-v27-abl] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/v27_ablation.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/v27_ablation.done ] && [ ! -f /root/plm_gen/v27_ablation.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/v27_ablation.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-v27-abl] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable in ' + '$PY_BIN'; print('[remote-v27-abl] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-v27-abl] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-v27-abl] installing mmseqs2 static binary..."
  curl --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 15 -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

echo "[remote-v27-abl] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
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
        print(f"[remote-v27-abl]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-v27-abl]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-v27-abl]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-v27-abl]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-v27-abl]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-v27-abl]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.ablation_extra_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.ablation_extra_args || true
fi

echo "[remote-v27-abl] === Running CUDA pre-flight checks ==="
"$PY_BIN" -u round2/test_v27_detector_head.py
"$PY_BIN" -u round2/test_v27_lora_pipeline.py --fast-preflight

OUT_ROOT="/root/plm_gen/round2/ablation_v2_7_fullhead"
mkdir -p "${OUT_ROOT}/clean_186d/checkpoints" "${OUT_ROOT}/scalars_192d/checkpoints"

COMMON_ARGS=(
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_v26.fasta
  --wave5-dir /root/plm_gen/sequences_wave5_filtered
  --wave55-dir /root/plm_gen/sequences_wave55_filtered
  --wave6-dir /root/plm_gen/sequences_wave6_filtered
  --w55-clean-manifest /root/plm_gen/round2/w55_holdout_clean_manifest.tsv
  --w55-train-excl-tsv /root/plm_gen/round2/w55_train_leak_exclusions.tsv
  --v24-ref-oof /root/plm_gen/round2/oof_predictions_v2_4.tsv
  --v24-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_4.tsv
  --v25-ref-oof /root/plm_gen/round2/oof_predictions_v2_5.tsv
  --v25-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_5.tsv
  --v26-ref-oof /root/plm_gen/round2/oof_predictions_v2_6.tsv
  --v26-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_6.tsv
  --v27-ref-oof /root/plm_gen/round2/oof_predictions_v2_7.tsv
  --raw-cache-dir /root/plm_gen/_v27_ablation_raw_cache
  --use-l12
  --epochs 16
  --stage-b-init-from-head16
  --lora-r 16
  --lora-start-layer 12
  --proj-adapter-r 8
  --proj-adapter-lr 1.2e-4
  --skip-loao
  --skip-final-prod
)

echo "[remote-v27-abl] === ARM 1/2: clean_186d (WITHOUT 6 legacy scalars, converged head16 init) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  "${COMMON_ARGS[@]}" \
  --save-raw-cache \
  --checkpoint-out "${OUT_ROOT}/clean_186d/checkpoints/pertoken_detector_v2_7_clean186_fullhead.pt" \
  --fold-checkpoints-out "${OUT_ROOT}/clean_186d/checkpoints/pertoken_detector_v2_7_clean186_fullhead_folds.pt" \
  --oof-out "${OUT_ROOT}/clean_186d/oof_predictions_clean186.tsv" \
  --w55-stress-out "${OUT_ROOT}/clean_186d/wave55_stress_predictions_clean186.tsv" \
  --report-out "${OUT_ROOT}/clean_186d/report_clean186.txt" \
  "${EXTRA_ARGS_ARR[@]}"

echo "[remote-v27-abl] === ARM 2/2: scalars_192d (WITH 6 legacy scalars, converged head16 init, reusing raw cache) at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  "${COMMON_ARGS[@]}" \
  --include-legacy-scalars \
  --reuse-raw-cache \
  --checkpoint-out "${OUT_ROOT}/scalars_192d/checkpoints/pertoken_detector_v2_7_scalars192_fullhead.pt" \
  --fold-checkpoints-out "${OUT_ROOT}/scalars_192d/checkpoints/pertoken_detector_v2_7_scalars192_fullhead_folds.pt" \
  --oof-out "${OUT_ROOT}/scalars_192d/oof_predictions_scalars192.tsv" \
  --w55-stress-out "${OUT_ROOT}/scalars_192d/wave55_stress_predictions_scalars192.tsv" \
  --report-out "${OUT_ROOT}/scalars_192d/report_scalars192.txt" \
  "${EXTRA_ARGS_ARR[@]}"

rm -rf /root/plm_gen/_v27_ablation_raw_cache || true

echo "[remote-v27-abl] === ABLATION COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  "${OUT_ROOT}/clean_186d/report_clean186.txt" \
  "${OUT_ROOT}/clean_186d/oof_predictions_clean186.tsv" \
  "${OUT_ROOT}/clean_186d/wave55_stress_predictions_clean186.tsv" \
  "${OUT_ROOT}/scalars_192d/report_scalars192.txt" \
  "${OUT_ROOT}/scalars_192d/oof_predictions_scalars192.tsv" \
  "${OUT_ROOT}/scalars_192d/wave55_stress_predictions_scalars192.tsv"
echo "0" > /root/plm_gen/v27_ablation.done
