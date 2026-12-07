#!/usr/bin/env bash
# vast/esm2_v44_lora_all33_run.sh — Isolated Vast.ai runner for Pure Pangram All-Layer (L1..33) LoRA.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_v44_lora_all33_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_lora_all33_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

FILTERED_ARGS=("$@")
mkdir -p "${LOCAL_OUT_ROOT}"

echo "[esm2-v44-lora33] Running fail-closed local pre_gpu_split_gate.py..."
"${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" --split-dir "${V4_SPLIT_DIR}" || exit 2

RUNNER_STATUS_FILE="${LOCAL_OUT_ROOT}/vast_lora33_runner.status"
echo "$$" > "${LOCAL_OUT_ROOT}/vast_lora33_runner.pid"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""; WD_PID=""; PRESERVE_ON_PULL_FAIL=0; MAIN_PID="$$"
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c 'sleep 5400; vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true; bash ./esm2_v44_lora_all33_teardown.sh || true' _ "${INSTANCE_ID}" </dev/null >>"${LOCAL_OUT_ROOT}/grace_teardown.log" 2>&1 &
    return
  fi
  echo "[esm2-v44-lora33] cleanup: tearing down instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc}..." >&2
  [ -n "${INSTANCE_ID:-}" ] && vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  bash ./esm2_v44_lora_all33_teardown.sh || true
  [ "$exit_rc" -eq 0 ] && echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}" || echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[esm2-v44-lora33-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — tearing down." >&2
  bash ./esm2_v44_lora_all33_teardown.sh || true
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
) &
WD_PID=$!

query="rentable=true num_gpus>=${VAST_NUM_GPUS} gpu_ram>=${VAST_MIN_GPU_RAM} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873}"
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[esm2-v44-lora33] searching offers (${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || exit 1
  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" WANT_GPUS="${VAST_NUM_GPUS}" MIN_VRAM="${VAST_MIN_GPU_RAM}" GPU_FILTER="${VAST_GPU_NAME_FILTER}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
want_gpus = int(os.environ.get("WANT_GPUS", "4"))
min_vram = float(os.environ.get("MIN_VRAM", "75"))
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP","Quadro","RTX 8000","Q RTX","V100","P100","P40","T4","Titan","2080","GTX","4080","4070","4060","5090","5080","5070","B200","B100","B300","GB200","PRO 6000","PRO_6000","PRO 5000","Blackwell")
slow_geo = (", CN",", HK",", TW",", VN","China","Hong Kong")
cands_pref, cands_fb = [], []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip: continue
    gname, geo = str(o.get("gpu_name","")), str(o.get("geolocation",""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo): continue
    cc_raw = o.get("compute_cap")
    if cc_raw is not None:
        try:
            cc_f = float(cc_raw); cc_val = int(round(cc_f*100)) if cc_f < 20 else int(round(cc_f))
            if not (800 <= cc_val <= 900): continue
        except Exception: pass
    ngpu = int(o.get("num_gpus") or 1)
    gram_mb = float(o.get("gpu_ram") or 0.0); gram_gb = gram_mb/1024.0 if gram_mb > 200 else gram_mb
    if not (ngpu >= want_gpus and gram_gb >= min_vram): continue
    dph = float(o.get("dph_total") or 1e9); dlperf = float(o.get("dlperf") or 50.0); inet = float(o.get("inet_down") or 500.0)
    score = (dlperf * (1.20 if ngpu == want_gpus else 1.0) * (1.45 if ("H100" in gname or "H200" in gname) else 1.15) * (1.10 if inet >= 1000 else 1.0)) / max(dph, 0.25)
    if gpu_filter and (gpu_filter in gname.lower() or "h200" in gname.lower()) and ngpu == want_gpus: cands_pref.append((score, o))
    else: cands_fb.append((score, o))
cands = cands_pref if cands_pref else cands_fb
if cands:
    cands.sort(key=lambda x: x[0], reverse=True); best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')
  [ -n "${offer_id:-}" ] && [ "$offer_id" != "null" ] || { echo "[esm2-v44-lora33] no matching offer" >&2; exit 1; }
  awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}" && { echo "[esm2-v44-lora33] offer > ceiling" >&2; exit 1; }
  echo "[esm2-v44-lora33] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-lora33 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
  created="$(vastai create instance "$offer_id" --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" --ssh --direct --label "$VAST_LABEL" --onstart-cmd "$onstart" --raw 2>&1)" || true
  INSTANCE_ID="$(printf '%s' "$created" | python3 -I -c 'import sys,json; d=json.load(sys.stdin) if sys.stdin else {}; print(d.get("new_contract") or "")' 2>/dev/null || true)"
  if [ -z "$INSTANCE_ID" ]; then SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"; continue; fi
  echo "[esm2-v44-lora33] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  for _i in $(seq 1 $(( VAST_SSH_WAIT_MIN * 6 )) ); do
    info="$(vastai_json show instance "$INSTANCE_ID")" || true
    mapfile -t conn < <(printf '%s' "$info" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = {}
if isinstance(d, list): d = d[0] if d else {}
print(d.get("actual_status") or "")
print(d.get("public_ipaddr") or "")
tcp22 = (d.get("ports") or {}).get("22/tcp") or []
print(str(tcp22[0].get("HostPort") or "") if tcp22 and isinstance(tcp22, list) else "")
print(d.get("ssh_host") or ""); print(d.get("ssh_port") or "")
')
    if [ "${conn[0]:-}" = "running" ]; then
      if [ -n "${conn[1]:-}" ] && [ -n "${conn[2]:-}" ] && ssh -i "$SSH_KEY" -p "${conn[2]}" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o BatchMode=yes "root@${conn[1]}" "true" 2>/dev/null; then
        host="${conn[1]}"; port="${conn[2]}"; ssh_ready=1; break
      fi
      if [ -n "${conn[3]:-}" ] && [ -n "${conn[4]:-}" ] && ssh -i "$SSH_KEY" -p "${conn[4]}" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${conn[3]}" "true" 2>/dev/null; then
        host="${conn[3]}"; port="${conn[4]}"; ssh_ready=1; break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -o BatchMode=yes "root@${host}" '
      export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
      python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
req = urllib.request.Request("https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt", headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=12) as r: got = len(r.read())
sp = (got/1e6)/max(0.05, time.time()-t0)
print(f"PROBE_OK s3={sp:.1f}MB/s" if (got >= 16000000 and sp >= 5.0) else f"PROBE_SLOW got={got} s3={sp:.1f}MB/s")
PY
    ' 2>/dev/null || echo "PROBE_ERR")"
    echo "[esm2-v44-lora33] Throughput probe on ${offer_id}: ${probe_ok}"
    [[ "$probe_ok" == PROBE_OK* ]] && break
    ssh_ready=0
  fi
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""; SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || exit 1

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
rsync_retry() { for try in 1 2 3; do rsync -az -e "$RSH" "$@" && return 0; sleep 8; done; return 1; }

$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_OUT_ROOT}" || exit 1
rsync_retry --include '*.py' --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
rsync_retry --include 'v4_sequences.tsv' --include 'v4_matched_pairs.tsv' --include 'v4_viral_exclusions.tsv' --include 'v4_split_metadata.json' --include 'v4_split_loader.py' --exclude '*' "${V4_SPLIT_DIR}/" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || exit 1

# Stage Phase-1 lp_inits/ and heads/ for zero-extraction LP-FT init & side-by-side aggregation!
rsync_retry "${PHASE1_SRC_ROOT}/lp_inits/" "root@${host}:${REMOTE_OUT_ROOT}/lp_inits/" || exit 1
rsync_retry "${PHASE1_SRC_ROOT}/heads/" "root@${host}:${REMOTE_OUT_ROOT}/heads/" || exit 1
[ -d "${LOCAL_OUT_ROOT}/lora" ] && [ -n "$(ls -A "${LOCAL_OUT_ROOT}/lora" 2>/dev/null)" ] && rsync_retry --exclude '.claims/' "${LOCAL_OUT_ROOT}/lora/" "root@${host}:${REMOTE_OUT_ROOT}/lora/" || true

rsync_retry "./esm2_v44_lora_all33_remote.sh" "root@${host}:${REMOTE_ROOT}/esm2_v44_lora_all33_remote.sh" || exit 1
if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then printf '%s\n' "${FILTERED_ARGS[@]}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.extra_args" || exit 1; else $SSH "root@${host}" ": > ${REMOTE_ROOT}/.extra_args" || exit 1; fi

echo "[esm2-v44-lora33] launching remote at $(date -u +%FT%TZ)..."
$SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/esm2_v44_lora_all33_remote.sh; nohup setsid bash ${REMOTE_ROOT}/esm2_v44_lora_all33_remote.sh </dev/null >${REMOTE_ROOT}/esm2_v44_lora_all33_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/job.pid" || exit 1

ssh_fail_streak=0; loop_tick=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen_lora33/job.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen_lora33/job.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen_lora33/job.failed)";
    elif [ -f /root/plm_gen_lora33/job.pid ] && ! kill -0 "$(cat /root/plm_gen_lora33/job.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 3 /root/plm_gen_lora33/esm2_v44_lora_all33_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"
  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[esm2-v44-lora33 $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"
  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1)); [ "$ssh_fail_streak" -ge 25 ] && exit 1; sleep 45; continue
  fi
  ssh_fail_streak=0; loop_tick=$((loop_tick + 1))
  [ "$((loop_tick % 20))" -eq 0 ] && [[ "$st_head" == "STATE=RUNNING" ]] && rsync_retry --exclude 'checkpoints/' --exclude '.claims/' --exclude 'heads/' --exclude 'lp_inits/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" >/dev/null 2>&1 || true
  if [[ "$st_head" == "STATE=DONE" ]]; then break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_lora_all33_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_lora_all33_remote.log" || true
    rsync_retry --exclude '.claims/' --exclude 'heads/' --exclude 'lp_inits/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_lora_all33_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_lora_all33_remote.log" || true
rsync_retry --exclude '.claims/' --exclude 'heads/' --exclude 'lp_inits/' "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || pull_ok=0
for req in "${LOCAL_OUT_ROOT}/sweep_report.txt" "${LOCAL_OUT_ROOT}/sweep_summary.json" "${LOCAL_OUT_ROOT}/oof_predictions_esm2_v44.tsv"; do
  [ -s "$req" ] || pull_ok=0
done
[ "$pull_ok" -eq 1 ] || { PRESERVE_ON_PULL_FAIL=1; exit 1; }
echo "[esm2-v44-lora33] Pulled all-layer LoRA artifacts verified:"
ls -lh "${LOCAL_OUT_ROOT}/sweep_report.txt" "${LOCAL_OUT_ROOT}/sweep_summary.json" "${LOCAL_OUT_ROOT}/oof_predictions_esm2_v44.tsv"
echo "[esm2-v44-lora33] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
