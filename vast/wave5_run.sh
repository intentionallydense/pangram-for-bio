#!/usr/bin/env bash
# vast/wave5_run.sh — End-to-end Vast.ai runner for Wave 5 hard-tier synthetic generation
#                     + MMseqs2 <0.90 filtering + Single-Stage PerTokenDetector v2 training,
#                     with detached SSH-resilient execution, incremental artifact pull, and
#                     guaranteed instance teardown on exit.
#
# Run via:
#   with-secret vastai_api_key -- bash vast/wave5_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./wave5_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/wave5_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"
EXTRA_TRAIN_ARGS="$*"

INSTANCE_ID=""
WD_PID=""
cleanup() {
  echo "[wave5-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./wave5_teardown.sh || echo "[wave5-run] WARNING: wave5_teardown reported an issue" >&2
  bash ./teardown.sh >/dev/null 2>&1 || true
  [ -n "${WD_PID:-}" ] && kill "$WD_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[wave5-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./wave5_teardown.sh
) &
WD_PID=$!
echo "[wave5-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

# Search offers: >=31GB VRAM/GPU (for 2+ GPU Ada rigs) OR >=40GB VRAM (for 1-GPU rigs), >=48GB CPU RAM
query="rentable=true gpu_ram>=31 cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

SKIP_OFFERS=""
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3; do
  echo "[wave5-run] searching offers (attempt ${prov_try}/3): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[wave5-run] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
try:
    d = json.load(sys.stdin)
except Exception:
    d = []
bad = ("CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan")
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
cands = []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip:
        continue
    gname = str(o.get("gpu_name", ""))
    geo = str(o.get("geolocation", ""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo):
        continue
    ngpu = int(o.get("num_gpus") or 1)
    vram = float(o.get("gpu_ram") or 0)
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 300.0)
    if not ((ngpu >= 2 and vram >= 31000) or (ngpu == 1 and vram >= 40000)):
        continue
    mult = 1.35 if ngpu >= 2 else 1.0
    inet_bonus = 1.10 if inet >= 700 else 1.0
    score = (dlperf * mult * inet_bonus) / max(dph, 0.05)
    cands.append((score, o))
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(best.get("gpu_ram")) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')

  if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
    echo "[wave5-run] no matching GPU offer under \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[wave5-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  echo "[wave5-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-wave5 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
    echo "[wave5-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
    continue
  fi
  echo "[wave5-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  echo "[wave5-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
        echo "[wave5-run] connected via direct SSH root@${host}:${port}"
        break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
         ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1
        echo "[wave5-run] connected via proxy SSH root@${host}:${port}"
        break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    break
  fi
  echo "[wave5-run] instance $INSTANCE_ID (offer $offer_id) failed SSH readiness; destroying and retrying next offer..." >&2
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[wave5-run] exhausted all 3 provisioning attempts"; exit 1; }

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

echo "[wave5-run] pushing code, natural_strata_9k, inputs_cache (incl. wave5/), repos_cache/dplm, and clean sequence dirs..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/inputs_round2 ${REMOTE_ROOT}/repos ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5 ${REMOTE_ROOT}/sequences_wave5_filtered"

rsync -az -e "$RSH" \
  --include '*.py' \
  --include '*.sh' \
  --include 'natural_strata_*.fasta' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/"

rsync -az -e "$RSH" "${PROJECT_DIR}/round2/inputs_cache/" "root@${host}:${REMOTE_ROOT}/inputs_round2/"
if [ -d "${PROJECT_DIR}/round2/repos_cache/dplm" ]; then
  rsync -az -e "$RSH" --exclude '__pycache__' "${PROJECT_DIR}/round2/repos_cache/dplm/" "root@${host}:${REMOTE_ROOT}/repos/dplm/"
fi
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/"
rsync -az -e "$RSH" "./wave5_remote.sh" "root@${host}:${REMOTE_ROOT}/wave5_remote.sh"

echo "[wave5-run] launching detached wave5_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
$SSH "root@${host}" "chmod +x ${REMOTE_ROOT}/wave5_remote.sh && EXTRA_TRAIN_ARGS='${EXTRA_TRAIN_ARGS}' nohup bash ${REMOTE_ROOT}/wave5_remote.sh > ${REMOTE_ROOT}/wave5_remote.log 2>&1 < /dev/null & echo \$! > ${REMOTE_ROOT}/wave5_remote.pid"

phase1_pulled=0
mkdir -p "${PROJECT_DIR}/sequences_wave5" "${PROJECT_DIR}/sequences_wave5_filtered" "${PROJECT_DIR}/round2/checkpoints"

while true; do
  sleep 90
  status_line="$($SSH "root@${host}" '
    if [ -f /root/plm_gen/wave5_all.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/wave5_all.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/wave5_all.failed)";
    elif [ -f /root/plm_gen/phase1_wave5.done ]; then echo "STATE=PHASE2";
    else echo "STATE=PHASE1"; fi
    n_f=$(ls -1 /root/plm_gen/sequences_wave5/*.fasta 2>/dev/null | wc -l)
    echo "FASTAS=$n_f"
    tail -n 2 /root/plm_gen/wave5_remote.log 2>/dev/null || true
    tail -n 1 /root/plm_gen/sequences_wave5/logs/_stream_a.log 2>/dev/null || true
    tail -n 1 /root/plm_gen/sequences_wave5/logs/_stream_b.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[wave5-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-220)"

  # Incremental backup of completed raw FASTAs & Phase 1 filtered FASTAs
  rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5/" "${PROJECT_DIR}/sequences_wave5/" 2>/dev/null || true
  if [[ "$st_head" == "STATE=PHASE2" ]] && [ "$phase1_pulled" -eq 0 ]; then
    echo "[wave5-run] Phase 1 complete — syncing sequences_wave5_filtered back to local disk now!"
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" "${PROJECT_DIR}/sequences_wave5_filtered/" || true
    phase1_pulled=1
  fi

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[wave5-run] Remote pipeline completed! Pulling final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[wave5-run] ERROR: Remote pipeline failed ($st_head). Pulling logs & partial artifacts before teardown..." >&2
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/wave5_remote.log" "${PROJECT_DIR}/sequences_wave5/_wave5_remote.log" || true
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5/" "${PROJECT_DIR}/sequences_wave5/" || true
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" "${PROJECT_DIR}/sequences_wave5_filtered/" || true
    exit 1
  fi
done

rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/wave5_remote.log" "${PROJECT_DIR}/sequences_wave5/_wave5_remote.log" || true
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5/" "${PROJECT_DIR}/sequences_wave5/"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" "${PROJECT_DIR}/sequences_wave5_filtered/"
rsync -az -e "$RSH" --include 'train_pertoken_detector*report*.txt' --exclude '*' "root@${host}:${REMOTE_ROOT}/round2/" "${PROJECT_DIR}/round2/"
rsync -az -e "$RSH" --include '*.pt' --exclude '*' "root@${host}:${REMOTE_ROOT}/round2/checkpoints/" "${PROJECT_DIR}/round2/checkpoints/"

echo "[wave5-run] Pulled artifacts verified:"
ls -lh "${PROJECT_DIR}/sequences_wave5_filtered/"*.fasta "${PROJECT_DIR}/round2/train_pertoken_detector_v2_report.txt" "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2.pt"
echo "[wave5-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
