#!/usr/bin/env bash
# vast/pangram_lora_remote.sh — runs detached on the rented 2-GPU Vast instance under /root/plm_gen.
set -euo pipefail

cd /root/plm_gen
rm -f /root/plm_gen/pangram_lora.done /root/plm_gen/pangram_lora.failed

on_err() {
  local rc=$?
  echo "[remote-pangram] ERROR: exited with code $rc at $(date -u +%FT%TZ)" >&2
  echo "$rc" > /root/plm_gen/pangram_lora.failed
  exit "$rc"
}
on_exit() {
  local rc=$?
  if [ ! -f /root/plm_gen/pangram_lora.done ] && [ ! -f /root/plm_gen/pangram_lora.failed ]; then
    echo "EXIT:${rc}" > /root/plm_gen/pangram_lora.failed
  fi
}
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[remote-pangram] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

PY_BIN="$(command -v python3)"
"$PY_BIN" -c "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, f'Need >=2 CUDA GPUs, got {torch.cuda.device_count()}'; print(f'[remote-pangram] python={\"$PY_BIN\"} torch={torch.__version__} gpus={torch.cuda.device_count()}')"

echo "[remote-pangram] installing fair-esm, scikit-learn, scipy into container python ($PY_BIN)..."
"$PY_BIN" -m pip install -q --no-cache-dir fair-esm scikit-learn scipy

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-pangram] installing mmseqs2 static binary..."
  curl --retry 5 --retry-all-errors --retry-delay 3 --connect-timeout 15 -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

echo "[remote-pangram] pre-staging ESM-2 650M & Tranception_Large checkpoints (Range-resuming downloader)..."
"$PY_BIN" - <<'PY'
import os, ssl, time, urllib.request, torch

esm_ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
tr_ckpt = "/root/plm_gen/_tranception_large"
os.makedirs(esm_ckpt, exist_ok=True)
os.makedirs(tr_ckpt, exist_ok=True)

esm_base = "https://dl.fbaipublicfiles.com/fair-esm"
hf_base = "https://huggingface.co/OATML-Markslab/Tranception_Large/resolve/main"
files = [
    (f"{esm_base}/models/esm2_t33_650M_UR50D.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D.pt"), 2_500_000_000),
    (f"{esm_base}/regression/esm2_t33_650M_UR50D-contact-regression.pt", os.path.join(esm_ckpt, "esm2_t33_650M_UR50D-contact-regression.pt"), 1_000),
    (f"{hf_base}/config.json", os.path.join(tr_ckpt, "config.json"), 200),
    (f"{hf_base}/pytorch_model.bin", os.path.join(tr_ckpt, "pytorch_model.bin"), 2_870_000_000),
]

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

for url, dst, min_bytes in files:
    name = os.path.basename(dst)
    part = dst + ".part"
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"[remote-pangram]   cached: {dst} ({os.path.getsize(dst):,} bytes)", flush=True)
        continue
    expected_total = None
    for attempt in range(1, 13):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        if have > 0 and min_bytes > 100_000:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        print(f"[remote-pangram]   downloading {name} (attempt {attempt}/12, offset={have / 1e6:.1f} MB)...", flush=True)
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
                            print(f"[remote-pangram]     progress {name}: {have / 1e6:.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                            last_log = have
            if expected_total is not None and have < expected_total:
                print(f"[remote-pangram]   WARN: short read ({have} < {expected_total}); resuming...", flush=True)
                time.sleep(3)
                continue
            if have < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {have} < {min_bytes}")
            os.replace(part, dst)
            print(f"[remote-pangram]   saved {os.path.getsize(dst):,} bytes -> {dst}", flush=True)
            break
        except Exception as exc:
            print(f"[remote-pangram]   WARN attempt {attempt}/12 on {name}: {exc}; resuming in 4s...", flush=True)
            time.sleep(4)
    else:
        raise RuntimeError(f"Exhausted 12 Range-resume attempts for {name}")
PY

echo "[remote-pangram] === Running CUDA pre-flight unit & parity checks (test_pangram_lora.py --fast-preflight) ==="
"$PY_BIN" -u round2/test_pangram_lora.py --fast-preflight

echo "[remote-pangram] === Smoke-testing real Tranception_Large weight load & padding invariance on GPU 1 ==="
CUDA_VISIBLE_DEVICES=1 "$PY_BIN" -u - <<'PY'
import sys, torch
import torch.nn.functional as F
sys.path.insert(0, "/root/plm_gen/round2")
import pangram_lora_detector as pld
m_fp32, bc = pld.load_tranception_pretrained("/root/plm_gen/_tranception_large", device="cuda:0", force_dtype=torch.float32)
_, _, t_pair = bc([("a", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG"), ("b", "ACDEFGHIKLMNPQRSTVWY" * 6)])
_, _, t_solo = bc([("a", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVG")])
t_pair, t_solo = t_pair.to("cuda:0"), t_solo.to("cuda:0")
with torch.no_grad():
    hp32 = m_fp32.forward_hidden(t_pair, attention_mask=t_pair.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=False)
    hs32 = m_fp32.forward_hidden(t_solo, attention_mask=t_solo.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=False)
diff32 = float((hp32[0, : t_solo.size(1)] - hs32[0]).abs().max().item())
print(f"[remote-pangram] Real Tranception_Large (36L, 1280d, 700M) fp32 batch-pad max_diff={diff32:.3e}", flush=True)
assert diff32 < 1e-4, f"Real Tranception_Large fp32 padding leak: {diff32}"

m_bf16 = pld._cast_tranception_backbone_cuda(m_fp32, device="cuda:0")
with torch.no_grad():
    hp = m_bf16.forward_hidden(t_pair, attention_mask=t_pair.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=True)
    hs = m_bf16.forward_hidden(t_solo, attention_mask=t_solo.ne(pld.TRANCEPTION_PAD_IDX), split_idx=0, use_bf16_autocast=True)
a = hp[0, : t_solo.size(1)].float()
b = hs[0].float()
max_diff = float((a - b).abs().max().item())
mean_diff = float((a - b).abs().mean().item())
cos_sim = float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0).item())
print(f"[remote-pangram] Real Tranception_Large bf16 batch-pad max_diff={max_diff:.3e} mean_diff={mean_diff:.3e} cos={cos_sim:.6f}", flush=True)
assert cos_sim > 0.999 and mean_diff < 2e-2 and max_diff < 0.5, f"Unexpected bf16 pad drift: max={max_diff}, mean={mean_diff}, cos={cos_sim}"
PY

OUT_ROOT="/root/plm_gen/round2/pangram_lora_v3"
mkdir -p "${OUT_ROOT}"

EXTRA_ARGS_ARR=()
if [ -f /root/plm_gen/.pangram_extra_args ]; then
  read -r -a EXTRA_ARGS_ARR < /root/plm_gen/.pangram_extra_args || true
fi

COMMON_ARGS=(
  --fold 0
  --out-root "${OUT_ROOT}"
  --natural-fasta /root/plm_gen/round2/natural_strata_12k.fasta
  --aux-natural-fasta /root/plm_gen/round2/natural_aux_hardmine_v26.fasta
  --wave5-dir /root/plm_gen/sequences_wave5_filtered
  --wave55-dir /root/plm_gen/sequences_wave55_filtered
  --wave6-dir /root/plm_gen/sequences_wave6_filtered
  --wave7-dir /root/plm_gen/sequences_wave7_filtered
  --wave71-dir /root/plm_gen/sequences_wave71_filtered
  --w7-protmamba-keep-manifest /root/plm_gen/round2/w7_protmamba_ql_keep_manifest.tsv
  --w71-zymctrl-keep-manifest /root/plm_gen/round2/w71_zymctrl_ql_keep_manifest.tsv
  --aux-v26-strict-excl-tsv /root/plm_gen/round2/aux_v26_strict_exclusions.tsv
  --w55-clean-manifest /root/plm_gen/round2/w55_holdout_clean_manifest.tsv
  --w55-train-excl-tsv /root/plm_gen/round2/w55_train_leak_exclusions_v3.tsv
  --matched-family-pairs-tsv /root/plm_gen/round2/matched_family_pairs_v3_w71.tsv
  --matched-family-nat-fasta /root/plm_gen/round2/natural_matched_family_v3_w71.fasta
  --v3-ref-oof /root/plm_gen/round2/v3_run5_backup/oof_predictions_v3.tsv
  --v3-ref-w55 /root/plm_gen/round2/v3_run5_backup/wave55_stress_predictions_v3.tsv
  --v27-ref-oof /root/plm_gen/round2/oof_predictions_v2_7.tsv
  --v27-ref-w55 /root/plm_gen/round2/wave55_stress_predictions_v2_7.tsv
  --mmseqs-threads 8
)

echo "[remote-pangram] === Launching Parallel 2-GPU Pangram Attention-LoRA Shootout at $(date -u +%FT%TZ) ==="
(
  CUDA_VISIBLE_DEVICES=0 "$PY_BIN" -u round2/train_pangram_lora_shootout.py \
    --backbone esm2_650m \
    --device cuda:0 \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS_ARR[@]}" \
    2>&1 | tee "${OUT_ROOT}/esm2_650m_gpu.log" | sed -u -n '/^===/p; /^\[esm2_650m/p; /Traceback/p; /Error:/p; /Exception:/p'
) &
PID_ESM=$!

(
  CUDA_VISIBLE_DEVICES=1 "$PY_BIN" -u round2/train_pangram_lora_shootout.py \
    --backbone tranception_large \
    --tranception-dir /root/plm_gen/_tranception_large \
    --device cuda:0 \
    "${COMMON_ARGS[@]}" \
    "${EXTRA_ARGS_ARR[@]}" \
    2>&1 | tee "${OUT_ROOT}/tranception_large_gpu.log" | sed -u -n '/^===/p; /^\[tranception_large/p; /Traceback/p; /Error:/p; /Exception:/p'
) &
PID_TR=$!

# Fail-fast monitor: if either GPU worker exits non-zero, terminate the sibling immediately instead of
# burning 2+ hours of Vast credits waiting for the surviving worker to finish.
# Note: inspect /proc/<pid>/stat for 'Z' (zombie) because `kill -0` still returns 0 on unreaped zombies!
is_worker_done() {
  local pid="$1"
  [ ! -r "/proc/${pid}/stat" ] && return 0
  local st
  st="$(sed -n 's/^.*) \([^ ]*\) .*/\1/p' "/proc/${pid}/stat" 2>/dev/null || true)"
  [ -z "$st" ] || [ "$st" = "Z" ] || [ "$st" = "X" ]
}

RC_ESM=""
RC_TR=""
while [ -z "$RC_ESM" ] || [ -z "$RC_TR" ]; do
  if [ -z "$RC_ESM" ] && is_worker_done "$PID_ESM"; then
    RC_ESM=0
    wait "$PID_ESM" || RC_ESM=$?
    if [ "$RC_ESM" -ne 0 ] && [ -z "$RC_TR" ]; then
      echo "[remote-pangram] FAIL-FAST: esm2_650m worker exited with code ${RC_ESM}; terminating tranception_large sibling..." >&2
      pkill -TERM -P "$PID_TR" 2>/dev/null || true
      kill -TERM "$PID_TR" 2>/dev/null || true
    fi
  fi
  if [ -z "$RC_TR" ] && is_worker_done "$PID_TR"; then
    RC_TR=0
    wait "$PID_TR" || RC_TR=$?
    if [ "$RC_TR" -ne 0 ] && [ -z "$RC_ESM" ]; then
      echo "[remote-pangram] FAIL-FAST: tranception_large worker exited with code ${RC_TR}; terminating esm2_650m sibling..." >&2
      pkill -TERM -P "$PID_ESM" 2>/dev/null || true
      kill -TERM "$PID_ESM" 2>/dev/null || true
    fi
  fi
  if [ -z "$RC_ESM" ] || [ -z "$RC_TR" ]; then
    sleep 5
  fi
done

if [ "$RC_ESM" -ne 0 ] || [ "$RC_TR" -ne 0 ]; then
  echo "[remote-pangram] ERROR: Worker failure (RC_ESM=${RC_ESM}, RC_TR=${RC_TR})!" >&2
  echo "=== Tail of esm2_650m_gpu.log ===" >&2
  tail -n 45 "${OUT_ROOT}/esm2_650m_gpu.log" >&2 || true
  echo "=== Tail of tranception_large_gpu.log ===" >&2
  tail -n 45 "${OUT_ROOT}/tranception_large_gpu.log" >&2 || true
  exit 1
fi

echo "[remote-pangram] === Both GPU workers succeeded! Aggregating report & MMseqs2 FP audit at $(date -u +%FT%TZ) ==="
"$PY_BIN" -u round2/train_pangram_lora_shootout.py \
  --aggregate-only \
  "${COMMON_ARGS[@]}" \
  "${EXTRA_ARGS_ARR[@]}"

rm -rf /root/plm_gen/_tranception_large || true

echo "[remote-pangram] === PANGRAM ATTENTION-LORA SHOOTOUT COMPLETE at $(date -u +%FT%TZ) ==="
ls -lh \
  "${OUT_ROOT}/shootout_report.txt" \
  "${OUT_ROOT}/shootout_summary.json" \
  "${OUT_ROOT}/oof_predictions_pangram_f0.tsv" \
  "${OUT_ROOT}/wave55_predictions_pangram_f0.tsv" \
  "${OUT_ROOT}/esm2_650m/results_fold0.pt" \
  "${OUT_ROOT}/tranception_large/results_fold0.pt"
echo "0" > /root/plm_gen/pangram_lora.done
