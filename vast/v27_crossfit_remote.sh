#!/usr/bin/env bash
# vast/v27_crossfit_remote.sh — runs detached on the rented 2x GPU instance under /root/plm_gen.
# Runs the 2-arm Fold-0 Cross-Fit Dual-Head Ensemble LoRA shootout sharing ONE ESM-2 raw+L12 cache:
#   Step 1 (2 GPUs): Build & save shared Fold-0 raw+L12 ESM-2 cache once (~18 min).
#   Step 2 (parallel, GPU 0 vs GPU 1, ~75 min):
#     Arm 1 (GPU 0, logit2_188d): 188d (L12+L24+L33 + margin_lp + rank_mass, ZERO unsigned norms)
#                                 + 2-way cluster-aware cross-fit (2x3-seed frozen ensemble heads)
#                                 + full ~31.5k natural pool (--use-all-aux-nat)
#                                 + locked tau (--stage-b-tau-mode frozen) + r=16 QKV+FFN LoRA (3 ep)
#     Arm 2 (GPU 1, all6_192d):   192d (L12+L24+L33 + all 6 legacy scalars) with identical cross-fit settings
set -euo pipefail

cd /root/plm_gen
echo "$$" > /root/plm_gen/v27_crossfit_remote.pid
rm -f /root/plm_gen/v27_crossfit.done /root/plm_gen/v27_crossfit.failed

on_err() {
  local rc=$?
  echo "[remote-v27-cf] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/v27_crossfit.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/v27_crossfit.done ] && [ ! -f /root/plm_gen/v27_crossfit.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/v27_crossfit.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-v27-cf] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('[remote-v27-cf] python=$PY_BIN torch=' + torch.__version__ + ' gpus=' + str(torch.cuda.device_count()))"
echo "[remote-v27-cf] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-v27-cf] installing mmseqs2 static binary..."
  curl --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 15 -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

echo "[remote-v27-cf] pre-staging esm2_t33_650M_UR50D checkpoint (Range-resuming downloader)..."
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
        print(f"[remote-v27-cf]   cached: {name} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-v27-cf]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-v27-cf]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-v27-cf]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-v27-cf]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-v27-cf]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.crossfit_extra_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.crossfit_extra_args || true
fi

echo "[remote-v27-cf] === Running CUDA pre-flight checks ==="
"$PY_BIN" -u round2/test_v27_detector_head.py
"$PY_BIN" -u round2/test_v27_lora_pipeline.py --fast-preflight

OUT_ROOT="/root/plm_gen/round2/ablation_v2_7_crossfit"
mkdir -p "${OUT_ROOT}/logit2_188d/checkpoints" "${OUT_ROOT}/all6_192d/checkpoints" "/tmp/cf_cache_stage"

COMMON_BASE=(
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
  --raw-cache-dir /root/plm_gen/_v27_crossfit_raw_cache
  --use-l12
  --skip-loao
  --skip-final-prod
)

echo "[remote-v27-cf] === STEP 1/2: Extracting shared Fold-0 ESM-2 raw+L12 cache on 2 GPUs at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  "${COMMON_BASE[@]}" \
  --skip-lora \
  --save-raw-cache \
  --epochs 1 \
  --oob-epochs 1 \
  --stage-a-seeds 1 \
  --checkpoint-out "/tmp/cf_cache_stage/dummy.pt" \
  --fold-checkpoints-out "/tmp/cf_cache_stage/dummy_folds.pt" \
  --oof-out "/tmp/cf_cache_stage/dummy_oof.tsv" \
  --w55-stress-out "/tmp/cf_cache_stage/dummy_w55.tsv" \
  --report-out "/tmp/cf_cache_stage/dummy_report.txt" \
  "${EXTRA_ARGS_ARR[@]}"
rm -rf /tmp/cf_cache_stage || true

ARM_COMMON=(
  "${COMMON_BASE[@]}"
  --reuse-raw-cache
  --epochs 16
  --stage-b-crossfit
  --stage-b-tau-mode frozen
  --lora-arms ffn
  --lora-r 16
  --lora-start-layer 12
  --proj-adapter-r 8
  --proj-adapter-lr 1.2e-4
  --num-gpus 1
)

echo "[remote-v27-cf] === STEP 2/2: Launching parallel Cross-Fit Stage-B shootout (GPU 0: logit2_188d vs GPU 1: all6_192d) at $(date -u +%FT%TZ) ==="
CUDA_VISIBLE_DEVICES=0 "$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  "${ARM_COMMON[@]}" \
  --legacy-scalar-mode logit2 \
  --checkpoint-out "${OUT_ROOT}/logit2_188d/checkpoints/pertoken_detector_v2_7_crossfit_188d.pt" \
  --fold-checkpoints-out "${OUT_ROOT}/logit2_188d/checkpoints/pertoken_detector_v2_7_crossfit_188d_folds.pt" \
  --oof-out "${OUT_ROOT}/logit2_188d/oof_predictions_crossfit188.tsv" \
  --w55-stress-out "${OUT_ROOT}/logit2_188d/wave55_stress_predictions_crossfit188.tsv" \
  --report-out "${OUT_ROOT}/logit2_188d/report_crossfit188.txt" \
  "${EXTRA_ARGS_ARR[@]}" \
  >"${OUT_ROOT}/logit2_188d/arm_gpu0.log" 2>&1 &
PID_188=$!

# Stagger 45s so both workers do not spike disk I/O + host RAM loading the raw cache simultaneously
sleep 45

CUDA_VISIBLE_DEVICES=1 "$PY_BIN" -u round2/train_lora_detector_v2_7.py \
  "${ARM_COMMON[@]}" \
  --legacy-scalar-mode all6 \
  --checkpoint-out "${OUT_ROOT}/all6_192d/checkpoints/pertoken_detector_v2_7_crossfit_192d.pt" \
  --fold-checkpoints-out "${OUT_ROOT}/all6_192d/checkpoints/pertoken_detector_v2_7_crossfit_192d_folds.pt" \
  --oof-out "${OUT_ROOT}/all6_192d/oof_predictions_crossfit192.tsv" \
  --w55-stress-out "${OUT_ROOT}/all6_192d/wave55_stress_predictions_crossfit192.tsv" \
  --report-out "${OUT_ROOT}/all6_192d/report_crossfit192.txt" \
  "${EXTRA_ARGS_ARR[@]}" \
  >"${OUT_ROOT}/all6_192d/arm_gpu1.log" 2>&1 &
PID_192=$!

echo "[remote-v27-cf] Parallel arms started: PID_188=${PID_188} (GPU 0), PID_192=${PID_192} (GPU 1)"
RC_188=0
RC_192=0
wait "$PID_188" || RC_188=$?
echo "[remote-v27-cf] Arm 1 (logit2_188d) finished rc=${RC_188} at $(date -u +%FT%TZ)"
wait "$PID_192" || RC_192=$?
echo "[remote-v27-cf] Arm 2 (all6_192d) finished rc=${RC_192} at $(date -u +%FT%TZ)"

if [ "$RC_188" -ne 0 ] || [ "$RC_192" -ne 0 ]; then
  echo "[remote-v27-cf] ERROR: parallel arm failed (rc_188=${RC_188}, rc_192=${RC_192})" >&2
  exit 1
fi

rm -rf /root/plm_gen/_v27_crossfit_raw_cache || true

echo "[remote-v27-cf] === CROSS-FIT SHOOTOUT COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  "${OUT_ROOT}/logit2_188d/report_crossfit188.txt" \
  "${OUT_ROOT}/logit2_188d/oof_predictions_crossfit188.tsv" \
  "${OUT_ROOT}/logit2_188d/wave55_stress_predictions_crossfit188.tsv" \
  "${OUT_ROOT}/all6_192d/report_crossfit192.txt" \
  "${OUT_ROOT}/all6_192d/oof_predictions_crossfit192.tsv" \
  "${OUT_ROOT}/all6_192d/wave55_stress_predictions_crossfit192.tsv"
echo "0" > /root/plm_gen/v27_crossfit.done
