#!/usr/bin/env bash
# vast/slim_head_run.sh — End-to-end Vast.ai runner for the Stage-A Slim Detector Head Shootout
# (`230k` UncappedPerTokenDetector vs stepwise `~40k` SlimPerTokenDetector ablations + 4-arch Mini-LOAO)
# on the exact v2.6 dataset.
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/slim_head_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./slim_head_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/slim_head_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

EXTRA_TRAIN_ARGS="${*:-${VAST_DEFAULT_TRAIN_ARGS}}"

LOCAL_WAVE6_DIR=""
if [ -f "${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/sequences_wave6_filtered"
elif [ -f "${PROJECT_DIR}/round2/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/round2/sequences_wave6_filtered"
else
  echo "[slim-run] ERROR: Missing completed Wave-6 directory (${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE)." >&2
  exit 2
fi

for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_pool.fasta" \
  "${PROJECT_DIR}/round2/sequences_pilot/pg2_fulldist.fasta" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/train_pertoken_detector.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_3.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_4.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_5.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_6.py" \
  "${PROJECT_DIR}/round2/eval_slim_head_v26.py" \
  "${PROJECT_DIR}/round2/test_slim_head_v26.py"; do
  if [ ! -s "$_req" ]; then
    echo "[slim-run] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done

RUNNER_LOG_FILE="${PROJECT_DIR}/round2/vast_slim_head_runner.log"
RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_slim_head_runner.status"
RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_slim_head_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[slim-run] pid=$$ args='${EXTRA_TRAIN_ARGS}' logging to ${RUNNER_LOG_FILE}"
: > "${RUNNER_LOG_FILE}"
exec >> "${RUNNER_LOG_FILE}" 2>&1

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0

cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[slim-run] CRITICAL: Remote completed shootout but final rsync failed! Preserving instance ${INSTANCE_ID} for 60m manual pull grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 3600
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./slim_head_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${PROJECT_DIR}/round2/vast_slim_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[slim-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./slim_head_teardown.sh || echo "[slim-run] WARNING: slim_head_teardown reported an issue" >&2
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
  echo "[slim-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./slim_head_teardown.sh
) &
WD_PID=$!
echo "[slim-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL}, args='${EXTRA_TRAIN_ARGS}')"

query="rentable=true num_gpus>=2 gpu_ram>=23.5 cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102}"
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[slim-run] searching offers (attempt ${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[slim-run] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" GPU_FILTER="${VAST_GPU_NAME_FILTER:-}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("4090", "L40", "6000 Ada", "6000_Ada", "5880", "A100", "H100")
cands_pref = []
cands_fallback = []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip:
        continue
    gname = str(o.get("gpu_name", ""))
    geo = str(o.get("geolocation", ""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo):
        continue
    cc_raw = o.get("compute_cap")
    if cc_raw is not None:
        try:
            cc_f = float(cc_raw)
            cc_val = int(round(cc_f * 100)) if cc_f < 20 else int(round(cc_f))
            if not (800 <= cc_val <= 900):
                continue
        except Exception:
            pass
    ngpu = int(o.get("num_gpus") or 1)
    gram_mb = float(o.get("gpu_ram") or 0.0)
    gram_gb = gram_mb / 1024.0 if gram_mb > 200 else gram_mb
    if "4090" in gname and gram_gb > 30.0:
        continue
    if not (ngpu >= 2 and gram_gb >= 23.5):
        continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 500.0)
    topo_bonus = 1.10 if ngpu == 2 else 1.0
    arch_bonus = 1.25 if any(fa in gname for fa in fast_arch) else 1.0
    inet_bonus = 1.15 if inet >= 1000 else 1.0
    score = (dlperf * topo_bonus * arch_bonus * inet_bonus) / max(dph, 0.25)
    if gpu_filter and gpu_filter in gname.lower() and ngpu == 2:
        cands_pref.append((score, o))
    else:
        cands_fallback.append((score, o))
cands = cands_pref if cands_pref else cands_fallback
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')

  if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
    echo "[slim-run] no matching >=2x24GB GPU offer under \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[slim-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  echo "[slim-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-v26-slim dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
  created="$(vastai create instance "$offer_id" \
    --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" \
    --ssh --direct --label "$VAST_LABEL" \
    --onstart-cmd "$onstart" --raw 2>&1)" || true

  INSTANCE_ID="$(printf '%s' "$created" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("new_contract") or "")
')"
  if [ -z "$INSTANCE_ID" ]; then
    echo "[slim-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
    continue
  fi
  echo "[slim-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  echo "[slim-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
print(pub_ip)
print(dir_port)
print(d.get("ssh_host") or "")
print(d.get("ssh_port") or "")
')
    st="${conn[0]:-}"
    pub_ip="${conn[1]:-}"; dir_port="${conn[2]:-}"
    proxy_host="${conn[3]:-}"; proxy_port="${conn[4]:-}"
    if [ "$st" = "running" ]; then
      if [ -n "$pub_ip" ] && [ -n "$dir_port" ] && \
         ssh -i "$SSH_KEY" -p "$dir_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o BatchMode=yes "root@${pub_ip}" "true" 2>/dev/null; then
        host="$pub_ip"; port="$dir_port"; ssh_ready=1
        echo "[slim-run] connected via direct SSH root@${host}:${port}"
        break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
         ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1
        echo "[slim-run] connected via proxy SSH root@${host}:${port}"
        break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    echo "[slim-run] probing live S3 download speed from root@${host}:${port}..."
    probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o BatchMode=yes "root@${host}" '
      export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
      python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
req = urllib.request.Request(
    "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",
    headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"},
)
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
    got = len(r.read())
dt = max(0.05, time.time() - t0)
mb_s = (got / 1e6) / dt
print(f"PROBE_OK {mb_s:.1f}MB/s" if (got >= 16000000 and mb_s >= 3.0) else f"PROBE_SLOW {mb_s:.2f}MB/s")
PY
    ' 2>/dev/null || echo "PROBE_ERR")"
    echo "[slim-run] S3 probe result on offer ${offer_id}: ${probe_ok}"
    if [[ "$probe_ok" == PROBE_OK* ]]; then
      break
    fi
    echo "[slim-run] instance $INSTANCE_ID failed S3 throughput gate (${probe_ok}); destroying and retrying..." >&2
    ssh_ready=0
  else
    echo "[slim-run] instance $INSTANCE_ID failed SSH readiness; destroying and retrying..." >&2
  fi
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[slim-run] exhausted all 4 provisioning attempts"; exit 1; }

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[slim-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

echo "[slim-run] pushing round2 scripts, FASTAs, and v2.6 reference TSVs..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6_filtered" || exit 1

rsync_retry \
  --include '*.py' \
  --include 'natural_strata_12k.fasta' \
  --include 'natural_aux_hardmine_pool.fasta' \
  --include 'oof_predictions_v2_6.tsv' \
  --include 'wave55_stress_predictions_v2_6.tsv' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1

gzip -c "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | \
  $SSH "root@${host}" "gunzip -c > ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp && mv -f ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta" || exit 1

tar -C "$LOCAL_WAVE6_DIR" -czf - . | \
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/sequences_wave6_filtered && tar -C ${REMOTE_ROOT}/sequences_wave6_filtered -xzf -" || exit 1

rsync_retry \
  --include 'pg2_fulldist.fasta' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || exit 1

rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave55_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" || exit 1
rsync_retry "./slim_head_remote.sh" "root@${host}:${REMOTE_ROOT}/slim_head_remote.sh" || exit 1

printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.extra_train_args" || exit 1
echo "[slim-run] launching detached slim_head_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
$SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/slim_head_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/slim_head_remote.sh </dev/null >${REMOTE_ROOT}/slim_head_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/slim_head_remote.pid" || exit 1

ssh_fail_streak=0
mkdir -p "${PROJECT_DIR}/round2/checkpoints"

while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/slim_all.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/slim_all.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/slim_all.failed)";
    elif [ -f /root/plm_gen/slim_head_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/slim_head_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 4 /root/plm_gen/slim_head_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[slim-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 20 ]; then
      echo "[slim-run] ERROR: 20 consecutive SSH failures; aborting and tearing down." >&2
      exit 1
    fi
    sleep 30
    continue
  fi
  ssh_fail_streak=0

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[slim-run] Remote slim head shootout completed! Pulling final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[slim-run] ERROR: Remote slim shootout failed ($st_head). Pulling logs before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/slim_head_remote.log" "${PROJECT_DIR}/round2/eval_slim_head_v26_gpu.log" || true
    exit 1
  fi
  sleep 30
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/slim_head_remote.log" "${PROJECT_DIR}/round2/eval_slim_head_v26_gpu.log" || true
rsync_retry \
  --include 'eval_slim_head_v26_report.txt' \
  --include 'slim_head_v26_predictions.tsv' \
  --exclude '*' \
  "root@${host}:${REMOTE_ROOT}/round2/" "${PROJECT_DIR}/round2/" || pull_ok=0
rsync_retry \
  --include 'slim_head_v26_fold0.pt' \
  --exclude '*' \
  "root@${host}:${REMOTE_ROOT}/round2/checkpoints/" "${PROJECT_DIR}/round2/checkpoints/" || pull_ok=0

for req_file in \
  "${PROJECT_DIR}/round2/eval_slim_head_v26_report.txt" \
  "${PROJECT_DIR}/round2/slim_head_v26_predictions.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/slim_head_v26_fold0.pt"; do
  if [ ! -s "$req_file" ]; then
    echo "[slim-run] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[slim-run] Pulled slim head shootout artifacts verified:"
ls -lh \
  "${PROJECT_DIR}/round2/eval_slim_head_v26_report.txt" \
  "${PROJECT_DIR}/round2/slim_head_v26_predictions.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/slim_head_v26_fold0.pt"
echo "[slim-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
