#!/usr/bin/env bash
# vast/v27_crossfit_run.sh — End-to-end Vast.ai runner for the 2-arm Fold-0 Cross-Fit LoRA shootout:
#   Arm 1 (GPU 0, logit2_188d): 188d (+margin_lp, +rank_mass, ZERO unsigned norms) + 2-way cross-fit 2x3-seed
#                               frozen ensemble heads + full ~31.5k naturals + locked tau + r=16 QKV+FFN LoRA
#   Arm 2 (GPU 1, all6_192d):   192d (+all 6 legacy scalars) with identical cross-fit settings
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_crossfit_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./v27_lora_config.sh

VAST_DISK_GB="${VAST_DISK_GB_CF:-210}"
VAST_LABEL="plm-v27-crossfit"
VAST_DEADLINE_MIN="${VAST_DEADLINE_MIN_CF:-240}"

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_crossfit_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

EXTRA_ARGS="--folds 0"
if [ "$#" -gt 0 ]; then
  EXTRA_ARGS="$*"
fi

LOCAL_WAVE6_DIR=""
if [ -f "${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/sequences_wave6_filtered"
elif [ -f "${PROJECT_DIR}/round2/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/round2/sequences_wave6_filtered"
fi
[ -n "$LOCAL_WAVE6_DIR" ] || { echo "[v27-cf] ERROR: Missing Wave-6 directory." >&2; exit 2; }

for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_pool.fasta" \
  "${PROJECT_DIR}/round2/sequences_pilot/pg2_fulldist.fasta" \
  "${PROJECT_DIR}/round2/w55_holdout_clean_manifest.tsv" \
  "${PROJECT_DIR}/round2/w55_train_leak_exclusions.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_4.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_4.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_5.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_5.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/detector_head_v2_7.py" \
  "${PROJECT_DIR}/round2/l12_cache_v2_7.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_6.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_7.py" \
  "${PROJECT_DIR}/round2/test_v27_detector_head.py" \
  "${PROJECT_DIR}/round2/test_v27_lora_pipeline.py"; do
  [ -s "$_req" ] || { echo "[v27-cf] ERROR: Missing $_req" >&2; exit 2; }
done

OUT_LOCAL="${PROJECT_DIR}/round2/ablation_v2_7_crossfit"
mkdir -p "${OUT_LOCAL}/logit2_188d/checkpoints" "${OUT_LOCAL}/all6_192d/checkpoints"

RUNNER_LOG_FILE="${OUT_LOCAL}/vast_v27_crossfit_runner.log"
RUNNER_STATUS_FILE="${OUT_LOCAL}/vast_v27_crossfit_runner.status"
RUNNER_PID_FILE="${OUT_LOCAL}/vast_v27_crossfit_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[v27-cf] pid=$$ extra_args='${EXTRA_ARGS}' logging to ${RUNNER_LOG_FILE}"
: > "${RUNNER_LOG_FILE}"
exec >> "${RUNNER_LOG_FILE}" 2>&1

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
teardown_cf_label() {
  local rows
  rows="$(vastai_json show instances 2>/dev/null || echo '[]')"
  printf '%s' "$rows" | LABEL_T="${VAST_LABEL}" python3 -I -c '
import json, os, sys
lbl = os.environ["LABEL_T"]
try: d = json.load(sys.stdin)
except Exception: d = []
for row in (d if isinstance(d, list) else []):
    if row.get("label") == lbl and row.get("id"):
        print(row["id"])
' | while read -r iid; do
    [ -n "$iid" ] && vastai destroy instance "$iid" -y --raw >/dev/null 2>&1 || true
  done
}
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[v27-cf] CRITICAL: Remote completed but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c 'sleep 5400; vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true' _ "${INSTANCE_ID}" </dev/null >>"${OUT_LOCAL}/vast_v27_crossfit_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[v27-cf] cleanup: tearing down Vast.ai instance=${INSTANCE_ID:-none} (exit_rc=${exit_rc})..." >&2
  [ -n "${INSTANCE_ID:-}" ] && vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  teardown_cf_label
  if [ "$exit_rc" -eq 0 ]; then
    echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  else
    echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  fi
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[v27-cf-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  teardown_cf_label
) &
WD_PID=$!
echo "[v27-cf] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN}m, label ${VAST_LABEL}, args='${EXTRA_ARGS}')"

query="rentable=true num_gpus>=2 gpu_ram>=${VAST_MIN_GPU_RAM:-38} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54445027}"
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[v27-cf] searching offers (attempt ${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[v27-cf] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" GPU_FILTER="${VAST_GPU_NAME_FILTER:-}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
       "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060", "5090", "5080", "5070",
       "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell")
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("4090", "L40", "6000 Ada", "6000_Ada", "5880", "A100", "H100")
cands_pref, cands_fb = [], []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip: continue
    gname = str(o.get("gpu_name", "")); geo = str(o.get("geolocation", ""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo): continue
    cc_raw = o.get("compute_cap")
    if cc_raw is not None:
        try:
            cc_f = float(cc_raw)
            cc_val = int(round(cc_f * 100)) if cc_f < 20 else int(round(cc_f))
            if not (800 <= cc_val <= 900): continue
        except Exception: pass
    ngpu = int(o.get("num_gpus") or 1)
    gram_mb = float(o.get("gpu_ram") or 0.0)
    gram_gb = gram_mb / 1024.0 if gram_mb > 200 else gram_mb
    if not (ngpu >= 2 and gram_gb >= 38.0): continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 500.0)
    score = (dlperf * (1.10 if ngpu == 2 else 1.0) * (1.25 if any(fa in gname for fa in fast_arch) else 1.0) * (1.10 if inet >= 1000 else 1.0)) / max(dph, 0.25)
    if gpu_filter and gpu_filter in gname.lower() and ngpu == 2:
        cands_pref.append((score, o))
    else:
        cands_fb.append((score, o))
cands = cands_pref if cands_pref else cands_fb
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')
  if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
    echo "[v27-cf] no matching >=2x38GB GPU offer under \$${VAST_MAX_DPH}/hr" >&2; exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[v27-cf] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2; exit 1
  fi
  echo "[v27-cf] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-v27-crossfit dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
  created="$(vastai create instance "$offer_id" \
    --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" \
    --ssh --direct --label "$VAST_LABEL" \
    --onstart-cmd "$onstart" --raw 2>&1)" || true
  INSTANCE_ID="$(printf '%s' "$created" | python3 -I -c 'import sys,json; d=json.load(sys.stdin) if sys.stdin else {}; print(d.get("new_contract") or "")' 2>/dev/null || true)"
  if [ -z "$INSTANCE_ID" ]; then
    echo "[v27-cf] create failed on offer $offer_id; skipping." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"; continue
  fi
  echo "[v27-cf] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  for _i in $(seq 1 $(( VAST_SSH_WAIT_MIN * 6 )) ); do
    info="$(vastai_json show instance "$INSTANCE_ID")" || true
    mapfile -t conn < <(printf '%s' "$info" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = {}
if isinstance(d, list): d = d[0] if d else {}
print(d.get("actual_status") or "")
pub_ip = d.get("public_ipaddr") or ""
ports = d.get("ports") or {}
tcp22 = ports.get("22/tcp") or []
dir_port = str(tcp22[0].get("HostPort") or "") if tcp22 and isinstance(tcp22, list) else ""
print(pub_ip); print(dir_port); print(d.get("ssh_host") or ""); print(d.get("ssh_port") or "")
')
    st="${conn[0]:-}"; pub_ip="${conn[1]:-}"; dir_port="${conn[2]:-}"; proxy_host="${conn[3]:-}"; proxy_port="${conn[4]:-}"
    if [ "$st" = "running" ]; then
      if [ -n "$pub_ip" ] && [ -n "$dir_port" ] && ssh -i "$SSH_KEY" -p "$dir_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o BatchMode=yes "root@${pub_ip}" "true" 2>/dev/null; then
        host="$pub_ip"; port="$dir_port"; ssh_ready=1; echo "[v27-cf] connected direct root@${host}:${port}"; break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1; echo "[v27-cf] connected proxy root@${host}:${port}"; break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o BatchMode=yes "root@${host}" '
      export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
      python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
req = urllib.request.Request("https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt", headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=10) as r: got = len(r.read())
mb_s = (got / 1e6) / max(0.05, time.time() - t0)
print(f"PROBE_OK {mb_s:.1f}MB/s" if (got >= 16000000 and mb_s >= 3.0) else f"PROBE_SLOW {mb_s:.2f}MB/s")
PY
    ' 2>/dev/null || echo "PROBE_ERR")"
    echo "[v27-cf] S3 probe on offer ${offer_id}: ${probe_ok}"
    if [[ "$probe_ok" == PROBE_OK* ]]; then break; fi
    ssh_ready=0
  fi
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""; SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[v27-cf] exhausted provisioning attempts"; exit 1; }

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
rsync_retry() {
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then return 0; fi
    sleep 8
  done
  return 1
}

echo "[v27-cf] pushing scripts, FASTAs, and reference TSVs..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6_filtered" || exit 1

rsync_retry --include '*.py' --include 'natural_strata_12k.fasta' --include 'natural_aux_hardmine_pool.fasta' --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
gzip -c "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | $SSH "root@${host}" "gunzip -c > ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta" || exit 1
rsync_retry \
  --include 'w55_holdout_clean_manifest.tsv' \
  --include 'w55_train_leak_exclusions.tsv' \
  --include 'oof_predictions_v2_4.tsv' --include 'wave55_stress_predictions_v2_4.tsv' \
  --include 'oof_predictions_v2_5.tsv' --include 'wave55_stress_predictions_v2_5.tsv' \
  --include 'oof_predictions_v2_6.tsv' --include 'wave55_stress_predictions_v2_6.tsv' \
  --include 'oof_predictions_v2_7.tsv' \
  --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
tar -C "$LOCAL_WAVE6_DIR" -czf - . | $SSH "root@${host}" "tar -C ${REMOTE_ROOT}/sequences_wave6_filtered -xzf -" || exit 1
rsync_retry --include 'pg2_fulldist.fasta' --exclude '*' "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave55_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" || exit 1
rsync_retry "./v27_crossfit_remote.sh" "root@${host}:${REMOTE_ROOT}/v27_crossfit_remote.sh" || exit 1

printf '%s\n' "${EXTRA_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.crossfit_extra_args" || exit 1
echo "[v27-cf] launching detached v27_crossfit_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
$SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/v27_crossfit_remote.sh && rm -f ${REMOTE_ROOT}/v27_crossfit_remote.pid && setsid -f bash ${REMOTE_ROOT}/v27_crossfit_remote.sh </dev/null >${REMOTE_ROOT}/v27_crossfit_remote.log 2>&1; for _w in 1 2 3 4 5; do [ -s ${REMOTE_ROOT}/v27_crossfit_remote.pid ] && break; sleep 1; done; test -s ${REMOTE_ROOT}/v27_crossfit_remote.pid" || exit 1

ssh_fail_streak=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/v27_crossfit.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/v27_crossfit.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/v27_crossfit.failed)";
    elif [ -f /root/plm_gen/v27_crossfit_remote.pid ] && [ -s /root/plm_gen/v27_crossfit_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/v27_crossfit_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 2 /root/plm_gen/v27_crossfit_remote.log 2>/dev/null || true
    tail -n 1 /root/plm_gen/round2/ablation_v2_7_crossfit/logit2_188d/arm_gpu0.log 2>/dev/null | sed "s/^/[188d] /" || true
    tail -n 1 /root/plm_gen/round2/ablation_v2_7_crossfit/all6_192d/arm_gpu1.log 2>/dev/null | sed "s/^/[192d] /" || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"
  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[v27-cf $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-320)"
  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    [ "$ssh_fail_streak" -ge 25 ] && exit 1
    sleep 45; continue
  fi
  ssh_fail_streak=0
  if [[ "$st_head" == "STATE=DONE" ]]; then break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    rsync_retry "root@${host}:${REMOTE_ROOT}/v27_crossfit_remote.log" "${OUT_LOCAL}/v27_crossfit_gpu.log" || true
    rsync_retry "root@${host}:${REMOTE_ROOT}/round2/ablation_v2_7_crossfit/" "${OUT_LOCAL}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/v27_crossfit_remote.log" "${OUT_LOCAL}/v27_crossfit_gpu.log" || true
rsync_retry "root@${host}:${REMOTE_ROOT}/round2/ablation_v2_7_crossfit/" "${OUT_LOCAL}/" || pull_ok=0
for req_f in \
  "${OUT_LOCAL}/logit2_188d/report_crossfit188.txt" \
  "${OUT_LOCAL}/logit2_188d/oof_predictions_crossfit188.tsv" \
  "${OUT_LOCAL}/logit2_188d/wave55_stress_predictions_crossfit188.tsv" \
  "${OUT_LOCAL}/all6_192d/report_crossfit192.txt" \
  "${OUT_LOCAL}/all6_192d/oof_predictions_crossfit192.tsv" \
  "${OUT_LOCAL}/all6_192d/wave55_stress_predictions_crossfit192.tsv"; do
  [ -s "$req_f" ] || { echo "[v27-cf] ERROR: Missing $req_f after pull" >&2; pull_ok=0; }
done
if [ "$pull_ok" -ne 1 ]; then PRESERVE_ON_PULL_FAIL=1; exit 1; fi
echo "[v27-cf] Pulled both cross-fit shootout arms cleanly; tearing down instance $INSTANCE_ID."
