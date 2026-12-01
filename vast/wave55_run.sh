#!/usr/bin/env bash
# vast/wave55_run.sh — End-to-end Vast.ai runner for Wave 5.5 hard-evader synthetic generation
#                      + MMseqs2 <0.90 filtering + Out-of-Sample Rejection Mining +
#                      Single-Stage PerTokenDetector v2.2 (Scratch vs Warm-Start) training & LOAO/Part-B benchmark,
#                      with detached SSH-resilient execution, incremental artifact pull, and
#                      guaranteed instance teardown on exit.
#
# Run via:
#   with-secret vastai_api_key -- bash vast/wave55_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./wave55_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/wave55_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"
SKIP_PHASE1=0
ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
if [ "${1:-}" = "--attach" ]; then
  ATTACH_MODE=1
  ATTACH_INSTANCE_ID="${2:?--attach requires INSTANCE_ID HOST PORT}"
  ATTACH_HOST="${3:?--attach requires INSTANCE_ID HOST PORT}"
  ATTACH_PORT="${4:?--attach requires INSTANCE_ID HOST PORT}"
  shift 4
elif [ "${1:-}" = "--phase2-only" ]; then
  SKIP_PHASE1=1
  shift
  EXPECTED_W55_FILT=(
    w55_poet2_fulldist
    w55_evodiff_640m
    w55_poet2_homolog
    w55_dayhoff_170m_fulldist
    w55_dayhoff_3b_homolog
    w55_pg2_fulldist
    w55_zymctrl_fulldist
    w55_rita_xl_fulldist
    w55_progen3_762m_fulldist
    w55_progen2_large_fulldist
    w55_protmamba_qlfix
    w55_poet2_struct
    w55_esm_if1
  )
  for _wcell in "${EXPECTED_W55_FILT[@]}"; do
    _wfa="${PROJECT_DIR}/sequences_wave55_filtered/${_wcell}.fasta"
    _wcnt="$(grep -c '^>' "$_wfa" 2>/dev/null || true)"
    if [ ! -s "$_wfa" ] || [ "${_wcnt:-0}" -lt 50 ]; then
      echo "[wave55-run] ERROR: --phase2-only requires >=50 filtered seqs in $_wfa (found ${_wcnt:-0}); aborting before renting GPU." >&2
      exit 2
    fi
  done
fi
EXTRA_TRAIN_ARGS="$*"

RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_w55_runner.status"
RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_w55_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[wave55-run] CRITICAL: Remote completed Phase 2 but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m manual pull grace period before automatic API teardown." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      echo "[wave55-grace] 90m manual-pull grace expired — destroying instance $1 via Vast.ai API." >&2
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./wave55_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${PROJECT_DIR}/round2/vast_w55_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[wave55-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./wave55_teardown.sh || echo "[wave55-run] WARNING: wave55_teardown reported an issue" >&2
  if [ "$exit_rc" -eq 0 ]; then
    echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  else
    echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  fi
}
trap cleanup EXIT INT TERM

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[wave55-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./wave55_teardown.sh
) &
WD_PID=$!
echo "[wave55-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[wave55-run] re-attached to running instance $INSTANCE_ID at root@${host}:${port} at $(date -u +%FT%TZ)"
else
# Search offers: Ampere / Ada / Hopper GPUs (>=23.5GB VRAM/GPU, multi-GPU preferred, >=64GB CPU RAM)
# Excludes Blackwell (5090/5080/B200/PRO 6000) because poet2_env uses cu118 custom flash-attn wheel.
query="rentable=true gpu_ram>=23.5 cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

SKIP_OFFERS=""
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3; do
  echo "[wave55-run] searching offers (attempt ${prov_try}/3): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[wave55-run] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
try:
    d = json.load(sys.stdin)
except Exception:
    d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
    "H100", "H200",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
cands_4p = []
cands_3 = []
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
            if not (800 <= cc_val <= 890):
                continue
        except Exception:
            pass
    ngpu = int(o.get("num_gpus") or 1)
    vram = float(o.get("gpu_ram") or 0)
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 400.0)
    # Require >=4 effective parallel workers on primary pass (e.g. 4x 24GB 4090/3090 or 2x 48GB L40S/A6000/A40),
    # with 3x 24GB as fallback only if zero >=4-worker offers exist under ceiling (never <=2 workers).
    workers_per_gpu = 2 if vram >= 44000 else 1
    eff_workers = min(8, ngpu * workers_per_gpu)
    if eff_workers < 3:
        continue
    w_bonus = 1.30 if eff_workers >= 4 else 1.0
    inet_bonus = 1.12 if inet >= 800 else 1.0
    score = (dlperf * w_bonus * inet_bonus) / max(dph, 0.10)
    if eff_workers >= 4:
        cands_4p.append((score, eff_workers, o))
    else:
        cands_3.append((score, eff_workers, o))
cands = cands_4p if cands_4p else cands_3
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][2]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')

  if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
    echo "[wave55-run] no matching GPU offer under \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[wave55-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  echo "[wave55-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-wave55 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
    echo "[wave55-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
    continue
  fi
  echo "[wave55-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  echo "[wave55-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
        echo "[wave55-run] connected via direct SSH root@${host}:${port}"
        break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
         ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1
        echo "[wave55-run] connected via proxy SSH root@${host}:${port}"
        break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    break
  fi
  echo "[wave55-run] instance $INSTANCE_ID (offer $offer_id) failed SSH readiness; destroying and retrying next offer..." >&2
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[wave55-run] exhausted all 3 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[wave55-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

if [ "$ATTACH_MODE" -eq 0 ]; then
echo "[wave55-run] pushing code, natural_strata_12k, inputs_cache (incl. wave5/ & wave55/), repos_cache (dplm & evodiff), and clean sequence dirs..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/inputs_round2 ${REMOTE_ROOT}/repos ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55 ${REMOTE_ROOT}/sequences_wave55_filtered" || exit 1

rsync_retry \
  --include '*.py' \
  --include '*.sh' \
  --include 'natural_strata_*.fasta' \
  --include 'natural_aux_*.fasta' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1

rsync_retry "${PROJECT_DIR}/round2/inputs_cache/" "root@${host}:${REMOTE_ROOT}/inputs_round2/" || exit 1
for _repo_c in dplm evodiff; do
  if [ -d "${PROJECT_DIR}/round2/repos_cache/${_repo_c}" ]; then
    rsync_retry --exclude '__pycache__' "${PROJECT_DIR}/round2/repos_cache/${_repo_c}/" "root@${host}:${REMOTE_ROOT}/repos/${_repo_c}/" || exit 1
  fi
done
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/" || exit 1
rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" || exit 1
if [ "$SKIP_PHASE1" = "1" ]; then
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave55_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" || exit 1
fi
rsync_retry "./wave55_remote.sh" "root@${host}:${REMOTE_ROOT}/wave55_remote.sh" || exit 1

printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.extra_train_args" || exit 1
echo "[wave55-run] launching detached wave55_remote.sh (SKIP_PHASE1=${SKIP_PHASE1}) on root@${host}:${port} at $(date -u +%FT%TZ)..."
$SSH "root@${host}" "chmod +x ${REMOTE_ROOT}/wave55_remote.sh && SKIP_PHASE1='${SKIP_PHASE1}' setsid bash ${REMOTE_ROOT}/wave55_remote.sh </dev/null >${REMOTE_ROOT}/wave55_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/wave55_remote.pid" || exit 1
fi

phase1_pulled=0
ssh_fail_streak=0
mkdir -p "${PROJECT_DIR}/sequences_wave55" "${PROJECT_DIR}/sequences_wave55_filtered" "${PROJECT_DIR}/round2/checkpoints"

while true; do
  sleep 90
  status_line="$($SSH "root@${host}" '
    if [ -f /root/plm_gen/wave55_all.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/wave55_all.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/wave55_all.failed)";
    elif [ -f /root/plm_gen/wave55_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/wave55_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    elif [ -f /root/plm_gen/phase1_wave55.done ]; then echo "STATE=PHASE2";
    else echo "STATE=PHASE1"; fi
    n_f=$(ls -1 /root/plm_gen/sequences_wave55/*.fasta 2>/dev/null | wc -l)
    echo "FASTAS=$n_f"
    tail -n 3 /root/plm_gen/wave55_remote.log 2>/dev/null || true
    tail -n 1 /root/plm_gen/sequences_wave55/logs/_worker_*.log 2>/dev/null | grep -v "^==>" | tail -n 3 || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[wave55-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-230)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 20 ]; then
      echo "[wave55-run] ERROR: 20 consecutive SSH failures (~30m); aborting and tearing down." >&2
      exit 1
    fi
    continue
  fi
  ssh_fail_streak=0

  # Incremental backup of completed raw FASTAs & Phase-1 filtered FASTAs
  rsync -az --exclude '.combined_nat_ref.fa' --exclude '.shards/' -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave55/" "${PROJECT_DIR}/sequences_wave55/" 2>/dev/null || true
  if [[ "$st_head" == "STATE=PHASE2" ]] && [ "$phase1_pulled" -eq 0 ]; then
    echo "[wave55-run] Phase 1 complete — syncing sequences_wave55_filtered back to local disk now!"
    rsync_retry "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" "${PROJECT_DIR}/sequences_wave55_filtered/" || true
    echo "PHASE2 $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    phase1_pulled=1
  fi

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[wave55-run] Remote pipeline completed! Pulling final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[wave55-run] ERROR: Remote pipeline failed ($st_head). Pulling logs & partial artifacts before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/wave55_remote.log" "${PROJECT_DIR}/round2/train_pertoken_v2_2_gpu.log" || true
    rsync_retry --delete --exclude '.combined_nat_ref.fa' --exclude '.shards/' "root@${host}:${REMOTE_ROOT}/sequences_wave55/" "${PROJECT_DIR}/sequences_wave55/" || true
    rsync_retry "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" "${PROJECT_DIR}/sequences_wave55_filtered/" || true
    exit 1
  fi
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/wave55_remote.log" "${PROJECT_DIR}/round2/train_pertoken_v2_2_gpu.log" || true
if [ "$SKIP_PHASE1" != "1" ]; then
  rsync_retry --delete --exclude '.combined_nat_ref.fa' --exclude '.shards/' "root@${host}:${REMOTE_ROOT}/sequences_wave55/" "${PROJECT_DIR}/sequences_wave55/" || pull_ok=0
  rsync_retry "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" "${PROJECT_DIR}/sequences_wave55_filtered/" || pull_ok=0
fi
rsync_retry \
  --include 'train_pertoken_detector*report*.txt' \
  --include 'oof_predictions*.tsv' \
  --include 'wave55_mining_summary.tsv' \
  --exclude '*' \
  "root@${host}:${REMOTE_ROOT}/round2/" "${PROJECT_DIR}/round2/" || pull_ok=0
rsync_retry --include '*.pt' --exclude '*' "root@${host}:${REMOTE_ROOT}/round2/checkpoints/" "${PROJECT_DIR}/round2/checkpoints/" || pull_ok=0

for req_file in \
  "${PROJECT_DIR}/round2/train_pertoken_detector_v2_2_report.txt" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_2.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2_2.pt"; do
  if [ ! -s "$req_file" ]; then
    echo "[wave55-run] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[wave55-run] Pulled artifacts verified:"
ls -lh \
  "${PROJECT_DIR}/sequences_wave55_filtered/"*.fasta \
  "${PROJECT_DIR}/round2/train_pertoken_detector_v2_2_report.txt" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_2.tsv" \
  "${PROJECT_DIR}/round2/wave55_mining_summary.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2_2"*.pt
echo "[wave55-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
