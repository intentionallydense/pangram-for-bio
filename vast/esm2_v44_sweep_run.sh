#!/usr/bin/env bash
# vast/esm2_v44_sweep_run.sh — End-to-end Vast.ai runner for the 2-GPU ESM-2 650M v4.4 Sweep:
#   - Phase 1: Frozen 188d (L12+L24+L33+logit2) d_model=128 & 256 heads (1-seed + 3-seed) across
#              ALL 5 folds + 9 Fold-0 generalization protocols + Stage-A Pangram LP
#   - Phase 2: Pangram Attention-Only LoRA r=2,4,8 (alpha=r, scaling=1.0) on Folds 0,1 +
#              Fold-0 4-arch LOAO + lofo_esm_lineage_strict
#   - Automatically stages ONLY round2/*.py + round2/v4_split/ (~56 MB!) + any existing resume
#     artifacts in round2/esm2_v44_sweep/ (zero legacy v3 FASTA staging!).
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_run.sh
#
# Pass 2 example (extend winning LoRA rank(s) to Folds 2,3,4 using saved LP inits):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_run.sh \
#     --phase lora --lora-folds 2,3,4 --lora-gen-protocols ""
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_v44_sweep_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_sweep_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
FILTERED_ARGS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --attach)
      ATTACH_MODE=1
      ATTACH_INSTANCE_ID="${2:?--attach requires INSTANCE_ID HOST PORT}"
      ATTACH_HOST="${3:?--attach requires INSTANCE_ID HOST PORT}"
      ATTACH_PORT="${4:?--attach requires INSTANCE_ID HOST PORT}"
      shift 4
      ;;
    *)
      FILTERED_ARGS+=("$1")
      shift
      ;;
  esac
done
EXTRA_TRAIN_ARGS="${FILTERED_ARGS[*]:-}"

mkdir -p "${LOCAL_OUT_ROOT}"

# Hard fail-closed local pre-GPU split & provenance gate BEFORE renting any GPU ($0.00 cost on failure!)
for _req in \
  "${PROJECT_DIR}/round2/train_esm2_v44_sweep.py" \
  "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" \
  "${V4_SPLIT_DIR}/v4_sequences.tsv" \
  "${V4_SPLIT_DIR}/v4_matched_pairs.tsv" \
  "${V4_SPLIT_DIR}/v4_viral_exclusions.tsv" \
  "${V4_SPLIT_DIR}/v4_split_metadata.json" \
  "${V4_SPLIT_DIR}/v4_split_loader.py"; do
  if [ ! -s "$_req" ]; then
    echo "[esm2-v44-run] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done

echo "[esm2-v44-run] Running fail-closed local pre_gpu_split_gate.py on ${V4_SPLIT_DIR}..."
if ! "${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" --split-dir "${V4_SPLIT_DIR}"; then
  echo "[esm2-v44-run] ERROR: pre_gpu_split_gate.py FAILED; aborting before renting GPU!" >&2
  exit 2
fi

RUNNER_LOG_FILE="${LOCAL_OUT_ROOT}/vast_esm2_v44_runner.log"
RUNNER_STATUS_FILE="${LOCAL_OUT_ROOT}/vast_esm2_v44_runner.status"
RUNNER_PID_FILE="${LOCAL_OUT_ROOT}/vast_esm2_v44_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[esm2-v44-run] pid=$$ extra_args='${EXTRA_TRAIN_ARGS}' out=${LOCAL_OUT_ROOT}"

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[esm2-v44-run] CRITICAL: Remote completed sweep but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./esm2_v44_sweep_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${LOCAL_OUT_ROOT}/vast_esm2_v44_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[esm2-v44-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./esm2_v44_sweep_teardown.sh || echo "[esm2-v44-run] WARNING: teardown reported an issue" >&2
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
  echo "[esm2-v44-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./esm2_v44_sweep_teardown.sh
) &
WD_PID=$!
echo "[esm2-v44-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[esm2-v44-run] attached to instance $INSTANCE_ID at root@${host}:${port} at $(date -u +%FT%TZ)"
else
  query="rentable=true num_gpus>=${VAST_NUM_GPUS:-4} gpu_ram>=${VAST_MIN_GPU_RAM:-75} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

  SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873}"
  host=""; port=""; ssh_ready=0
  for prov_try in 1 2 3 4; do
    echo "[esm2-v44-run] searching offers (attempt ${prov_try}/4): $query"
    offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[esm2-v44-run] offer search failed"; exit 1; }

    read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" WANT_GPUS="${VAST_NUM_GPUS:-4}" MIN_VRAM="${VAST_MIN_GPU_RAM:-75}" GPU_FILTER="${VAST_GPU_NAME_FILTER:-H100}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
want_gpus = int(os.environ.get("WANT_GPUS", "4"))
min_vram = float(os.environ.get("MIN_VRAM", "75"))
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("H200", "H100", "L40", "6000 Ada", "6000_Ada", "A100")
cands_pref, cands_fallback = [], []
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
    if not (ngpu >= want_gpus and gram_gb >= min_vram):
        continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 500.0)
    topo_bonus = 1.20 if ngpu == want_gpus else 1.0
    arch_bonus = 1.40 if ("H100" in gname or "H200" in gname) else (1.15 if any(fa in gname for fa in fast_arch) else 1.0)
    inet_bonus = 1.10 if inet >= 1000 else 1.0
    score = (dlperf * topo_bonus * arch_bonus * inet_bonus) / max(dph, 0.25)
    if gpu_filter and (gpu_filter in gname.lower() or "h200" in gname.lower()) and ngpu == want_gpus:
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
      echo "[esm2-v44-run] no matching >=${VAST_NUM_GPUS:-4}x${VAST_MIN_GPU_RAM:-75}GB GPU offer (>=${VAST_MIN_CPU_RAM}GB RAM) under \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
      echo "[esm2-v44-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    echo "[esm2-v44-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

    onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-esm2-v44 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
      echo "[esm2-v44-run] create on offer $offer_id failed; skipping offer." >&2
      SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
      continue
    fi
    echo "[esm2-v44-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

    echo "[esm2-v44-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
          echo "[esm2-v44-run] connected via direct SSH root@${host}:${port}"
          break
        fi
        if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
           ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
          host="$proxy_host"; port="$proxy_port"; ssh_ready=1
          echo "[esm2-v44-run] connected via proxy SSH root@${host}:${port}"
          break
        fi
      fi
      sleep 10
    done

    if [ "$ssh_ready" -eq 1 ]; then
      echo "[esm2-v44-run] probing live S3 download speed for ESM-2 650M..."
      probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -o BatchMode=yes "root@${host}" '
        export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
        python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
u = "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt"
req = urllib.request.Request(u, headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=12) as r:
    got = len(r.read())
dt = max(0.05, time.time() - t0)
sp = (got / 1e6) / dt
print(f"PROBE_OK s3={sp:.1f}MB/s" if (got >= 16000000 and sp >= 5.0) else f"PROBE_SLOW got={got} s3={sp:.1f}MB/s")
PY
      ' 2>/dev/null || echo "PROBE_ERR")"
      echo "[esm2-v44-run] Throughput probe on offer ${offer_id}: ${probe_ok}"
      if [[ "$probe_ok" == PROBE_OK* ]]; then
        break
      fi
      echo "[esm2-v44-run] instance $INSTANCE_ID failed throughput gate (${probe_ok}); destroying and retrying..." >&2
      ssh_ready=0
    else
      echo "[esm2-v44-run] instance $INSTANCE_ID failed SSH readiness; destroying and retrying..." >&2
    fi
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
    INSTANCE_ID=""
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
  done
  [ "$ssh_ready" -eq 1 ] || { echo "[esm2-v44-run] exhausted all 4 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[esm2-v44-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

stage_inputs() {
  echo "[esm2-v44-run] staging lean v4.4 split (~56 MB) + round2/*.py + any resume artifacts..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_OUT_ROOT}" || return 1

  rsync_retry \
    --include '*.py' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || return 1

  rsync_retry \
    --include 'v4_sequences.tsv' \
    --include 'v4_matched_pairs.tsv' \
    --include 'v4_viral_exclusions.tsv' \
    --include 'v4_split_metadata.json' \
    --include 'v4_split_loader.py' \
    --exclude '*' \
    "${V4_SPLIT_DIR}/" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || return 1

  # Stage any existing heads / lp_inits / lora results so Pass 2 (--phase lora --lora-folds 2,3,4) resumes seamlessly!
  for sub in heads lp_inits lora; do
    if [ -d "${LOCAL_OUT_ROOT}/${sub}" ] && [ -n "$(ls -A "${LOCAL_OUT_ROOT}/${sub}" 2>/dev/null)" ]; then
      echo "[esm2-v44-run]   staging existing ${sub}/ for resume..."
      rsync_retry --exclude '.claims/' "${LOCAL_OUT_ROOT}/${sub}/" "root@${host}:${REMOTE_OUT_ROOT}/${sub}/" || return 1
    fi
  done

  rsync_retry "./esm2_v44_sweep_remote.sh" "root@${host}:${REMOTE_ROOT}/esm2_v44_sweep_remote.sh" || return 1
  return 0
}

write_extra_args() {
  if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
    printf '%s\n' "${FILTERED_ARGS[@]}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.esm2_v44_extra_args"
  else
    $SSH "root@${host}" ": > ${REMOTE_ROOT}/.esm2_v44_extra_args"
  fi
}

if [ "$ATTACH_MODE" -eq 0 ]; then
  stage_inputs || exit 1
  write_extra_args || exit 1
  echo "[esm2-v44-run] launching detached esm2_v44_sweep_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
  $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/esm2_v44_sweep_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/esm2_v44_sweep_remote.sh </dev/null >${REMOTE_ROOT}/esm2_v44_sweep_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/esm2_v44_sweep_remote.pid" || exit 1
else
  attach_state="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/esm2_v44_sweep.done ]; then echo "DONE";
    elif [ -f /root/plm_gen/esm2_v44_sweep_remote.pid ] && kill -0 "$(cat /root/plm_gen/esm2_v44_sweep_remote.pid)" 2>/dev/null; then echo "RUNNING";
    else echo "IDLE"; fi
  ' | tr -d ' \r\n')"
  echo "[esm2-v44-run] --attach remote state=${attach_state}"
  if [ "$attach_state" = "IDLE" ]; then
    stage_inputs || exit 1
    write_extra_args || exit 1
    $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/esm2_v44_sweep_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/esm2_v44_sweep_remote.sh </dev/null >${REMOTE_ROOT}/esm2_v44_sweep_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/esm2_v44_sweep_remote.pid" || exit 1
  fi
fi

ssh_fail_streak=0
loop_tick=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/esm2_v44_sweep.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/esm2_v44_sweep.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/esm2_v44_sweep.failed)";
    elif [ -f /root/plm_gen/esm2_v44_sweep_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/esm2_v44_sweep_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 3 /root/plm_gen/esm2_v44_sweep_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[esm2-v44-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[esm2-v44-run] ERROR: 25 consecutive SSH failures; aborting and tearing down." >&2
      exit 1
    fi
    sleep 45
    continue
  fi
  ssh_fail_streak=0

  # Periodic lightweight artifact sync (every ~15 min) so completed folds/ranks are safe locally mid-run
  loop_tick=$((loop_tick + 1))
  if [ "$((loop_tick % 20))" -eq 0 ] && [[ "$st_head" == "STATE=RUNNING" ]]; then
    rsync_retry --exclude 'checkpoints/' --exclude '.claims/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" >/dev/null 2>&1 || true
  fi

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[esm2-v44-run] Remote sweep completed! Pulling all final artifacts & checkpoints..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[esm2-v44-run] ERROR: Remote sweep failed ($st_head). Pulling logs & partial artifacts before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_sweep_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_sweep_remote.log" || true
    rsync_retry --exclude '.claims/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_sweep_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_sweep_remote.log" || true
rsync_retry --exclude '.claims/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || pull_ok=0

for req_file in \
  "${LOCAL_OUT_ROOT}/sweep_report.txt" \
  "${LOCAL_OUT_ROOT}/sweep_summary.json" \
  "${LOCAL_OUT_ROOT}/oof_predictions_esm2_v44.tsv"; do
  if [ ! -s "$req_file" ]; then
    echo "[esm2-v44-run] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[esm2-v44-run] Pulled ESM-2 v4.4 sweep artifacts verified:"
ls -lh "${LOCAL_OUT_ROOT}/sweep_report.txt" "${LOCAL_OUT_ROOT}/sweep_summary.json" "${LOCAL_OUT_ROOT}/oof_predictions_esm2_v44.tsv"
echo "[esm2-v44-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
