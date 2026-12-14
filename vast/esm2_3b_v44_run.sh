#!/usr/bin/env bash
# vast/esm2_3b_v44_run.sh — Isolated Vast.ai runner for ESM-2 3B v4.4 Frozen Multi-Layer + All-Layer Attention-LoRA.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_3b_v44_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_3b_v44_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

if [ "$#" -gt 0 ]; then
  echo "[esm2-3b-v44] ERROR: positional CLI args ($*) are not accepted; configure via env vars." >&2
  exit 2
fi

case "${ESM2_3B_MODE}" in
  both|frozen|lora) ;;
  *) echo "[esm2-3b-v44] ERROR: invalid ESM2_3B_MODE='${ESM2_3B_MODE}' (expected both|frozen|lora)" >&2; exit 2 ;;
esac

mkdir -p "${LOCAL_FROZEN_ROOT}" "${LOCAL_LORA_ROOT}"
PRIMARY_OUT_ROOT="${LOCAL_LORA_ROOT}"
[ "${ESM2_3B_MODE}" = "frozen" ] && PRIMARY_OUT_ROOT="${LOCAL_FROZEN_ROOT}"

echo "[esm2-3b-v44] Running fail-closed local pre_gpu_split_gate.py..."
"${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" --split-dir "${V4_SPLIT_DIR}" || exit 2

RUNNER_STATUS_FILE="${PRIMARY_OUT_ROOT}/vast_esm2_3b_runner.status"
echo "$$" > "${PRIMARY_OUT_ROOT}/vast_esm2_3b_runner.pid"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""; WD_PID=""; PRESERVE_ON_PULL_FAIL=0; MAIN_PID="$$"
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c 'sleep 5400; vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true; bash ./esm2_3b_v44_teardown.sh || true' _ "${INSTANCE_ID}" </dev/null >>"${PRIMARY_OUT_ROOT}/grace_teardown.log" 2>&1 &
    return
  fi
  echo "[esm2-3b-v44] cleanup: tearing down instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc}..." >&2
  if [ "$exit_rc" -ne 0 ] && [ -n "${host:-}" ] && [ -n "${port:-}" ] && [ -n "${RSH:-}" ]; then
    echo "[esm2-3b-v44] cleanup: attempting best-effort final rsync before teardown..." >&2
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/esm2_3b_v44_remote.log" "${PRIMARY_OUT_ROOT}/esm2_3b_v44_remote.log" >/dev/null 2>&1 || true
    [ "${ESM2_3B_MODE}" != "lora" ] && rsync -az -e "$RSH" --exclude '*.tmp*' --exclude '.fold_claims/' "root@${host}:${REMOTE_FROZEN_ROOT}/" "${LOCAL_FROZEN_ROOT}/" >/dev/null 2>&1 || true
    [ "${ESM2_3B_MODE}" != "frozen" ] && rsync -az -e "$RSH" --exclude '*.tmp*' --exclude '.claims/' "root@${host}:${REMOTE_LORA_ROOT}/" "${LOCAL_LORA_ROOT}/" >/dev/null 2>&1 || true
  fi
  [ -n "${INSTANCE_ID:-}" ] && vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  bash ./esm2_3b_v44_teardown.sh || true
  [ "$exit_rc" -eq 0 ] && echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}" || echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[esm2-3b-v44-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — signaling main runner for final pull + teardown." >&2
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
  sleep 120
  bash ./esm2_3b_v44_teardown.sh || true
) &
WD_PID=$!

query="rentable=true num_gpus>=${VAST_NUM_GPUS} gpu_ram>=${VAST_MIN_GPU_RAM} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873,56435404,56435409}"
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[esm2-3b-v44] searching offers (${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || exit 1
  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" WANT_GPUS="${VAST_NUM_GPUS}" MIN_VRAM="${VAST_MIN_GPU_RAM}" MAX_DPH="${VAST_MAX_DPH}" GPU_FILTER="${VAST_GPU_NAME_FILTER}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
want_gpus = int(os.environ.get("WANT_GPUS", "4"))
min_vram = float(os.environ.get("MIN_VRAM", "75"))
max_dph = float(os.environ.get("MAX_DPH", "12.00"))
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP","Quadro","RTX 8000","Q RTX","V100","P100","P40","T4","Titan","2080","GTX","4080","4070","4060","5090","5080","5070","B200","B100","B300","GB200","GH200","PRO 6000","PRO_6000","PRO 5000","Blackwell")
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
    dph = float(o.get("dph_total") or 1e9)
    if dph > max_dph: continue
    dlperf = float(o.get("dlperf") or 50.0); inet = float(o.get("inet_down") or 500.0)
    score = (dlperf * (1.25 if ngpu == want_gpus else 1.0) * (1.50 if ("H100" in gname or "H200" in gname) else 1.10) * (1.10 if inet >= 1000 else 1.0)) / max(dph, 0.25)
    if gpu_filter and (gpu_filter in gname.lower() or "h200" in gname.lower()) and ngpu == want_gpus: cands_pref.append((score, o))
    else: cands_fb.append((score, o))
cands = cands_pref if cands_pref else cands_fb
if cands:
    cands.sort(key=lambda x: x[0], reverse=True); best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')
  [ -n "${offer_id:-}" ] && [ "$offer_id" != "null" ] || { echo "[esm2-3b-v44] no matching offer under \$${VAST_MAX_DPH}/hr" >&2; exit 1; }
  awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}" && { echo "[esm2-3b-v44] offer ${offer_id} (\$${offer_dph}/hr) > ceiling (\$${VAST_MAX_DPH}/hr)" >&2; exit 1; }
  echo "[esm2-3b-v44] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-esm2-3b-v44 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
  created="$(vastai create instance "$offer_id" --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" --ssh --direct --label "$VAST_LABEL" --onstart-cmd "$onstart" --raw 2>&1)" || true
  INSTANCE_ID="$(printf '%s' "$created" | python3 -I -c 'import sys,json; d=json.load(sys.stdin) if sys.stdin else {}; print(d.get("new_contract") or "")' 2>/dev/null || true)"
  if [ -z "$INSTANCE_ID" ]; then SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"; continue; fi
  echo "[esm2-3b-v44] created instance $INSTANCE_ID (label=${VAST_LABEL})"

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
    need_ram_gib="${VAST_MIN_AVAIL_RAM_GIB_LORA:-120}"
    if [ "${ESM2_3B_MODE}" != "lora" ]; then
      if [ -z "${ESM2_3B_FIXED_LAYERS}" ]; then
        need_ram_gib="${VAST_MIN_AVAIL_RAM_GIB:-220}"
      else
        need_ram_gib="${VAST_MIN_AVAIL_RAM_GIB_STAGE2:-120}"
      fi
    fi
    probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o BatchMode=yes "root@${host}" "NEED_RAM_GIB=${need_ram_gib}"' bash -s' <<'REMOTE_PROBE' 2>/dev/null || echo "PROBE_ERR"
      export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
      python3 - << "PY"
import os, ssl, time, urllib.request
need_gib = float(os.environ.get("NEED_RAM_GIB", "220"))
mem_avail_gib = None
with open("/proc/meminfo") as f:
    for line in f:
        if line.startswith("MemAvailable:"):
            mem_avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
            break
cg_avail_gib = None
try:
    with open("/sys/fs/cgroup/memory.max") as fm, open("/sys/fs/cgroup/memory.current") as fc:
        m_s = fm.read().strip()
        if m_s != "max":
            cg_avail_gib = max(0.0, (float(m_s) - float(fc.read().strip())) / (1024.0 ** 3))
except Exception:
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes") as fm, open("/sys/fs/cgroup/memory/memory.usage_in_bytes") as fc:
            lim = int(fm.read().strip())
            if 0 < lim < (1 << 60):
                cg_avail_gib = max(0.0, float(lim - int(fc.read().strip())) / (1024.0 ** 3))
    except Exception:
        pass
eff_gib = mem_avail_gib if cg_avail_gib is None else min(mem_avail_gib, cg_avail_gib)
if eff_gib is None or eff_gib < need_gib:
    print(f"PROBE_LOW_RAM eff={eff_gib:.1f}GiB host={mem_avail_gib} cg={cg_avail_gib} need={need_gib:.0f}GiB")
    raise SystemExit(0)
ctx = ssl.create_default_context()
req = urllib.request.Request("https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt", headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=15) as r: got = len(r.read())
sp = (got/1e6)/max(0.05, time.time()-t0)
print(f"PROBE_OK dl={sp:.1f}MB/s ram={eff_gib:.1f}GiB" if (got >= 16000000 and sp >= 5.0) else f"PROBE_SLOW got={got} dl={sp:.1f}MB/s ram={eff_gib:.1f}GiB")
PY
REMOTE_PROBE
    )"
    echo "[esm2-3b-v44] Throughput & RAM probe on ${offer_id}: ${probe_ok}"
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
ssh_retry() { for try in 1 2 3; do $SSH "$@" && return 0; sleep 6; done; return 1; }

ssh_retry "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_FROZEN_ROOT} ${REMOTE_LORA_ROOT}" || exit 1
rsync_retry --include '*.py' --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
rsync_retry --include 'v4_sequences.tsv' --include 'v4_matched_pairs.tsv' --include 'v4_viral_exclusions.tsv' --include 'v4_split_metadata.json' --include 'v4_split_loader.py' --exclude '*' "${V4_SPLIT_DIR}/" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || exit 1

# Stage resumable prior outputs if any
for sub in stage1_greedy main gen checkpoints; do
  [ -d "${LOCAL_FROZEN_ROOT}/${sub}" ] && [ -n "$(ls -A "${LOCAL_FROZEN_ROOT}/${sub}" 2>/dev/null)" ] && rsync_retry "${LOCAL_FROZEN_ROOT}/${sub}/" "root@${host}:${REMOTE_FROZEN_ROOT}/${sub}/" || true
done
for sub in lp_inits lp lora checkpoints; do
  [ -d "${LOCAL_LORA_ROOT}/${sub}" ] && [ -n "$(ls -A "${LOCAL_LORA_ROOT}/${sub}" 2>/dev/null)" ] && rsync_retry --exclude '.claims/' "${LOCAL_LORA_ROOT}/${sub}/" "root@${host}:${REMOTE_LORA_ROOT}/${sub}/" || true
done

rsync_retry "./esm2_3b_v44_remote.sh" "root@${host}:${REMOTE_ROOT}/esm2_3b_v44_remote.sh" || exit 1
_run_env_payload="$(
  printf 'ESM2_3B_MODEL_ID=%q\n' "${ESM2_3B_MODEL_ID}"
  printf 'ESM2_3B_MODE=%q\n' "${ESM2_3B_MODE}"
  printf 'ESM2_3B_FOLDS=%q\n' "${ESM2_3B_FOLDS}"
  printf 'ESM2_3B_GEN_PROTOCOLS=%q\n' "${ESM2_3B_GEN_PROTOCOLS}"
  printf 'ESM2_3B_FROZEN_FOLDS=%q\n' "${ESM2_3B_FROZEN_FOLDS}"
  printf 'ESM2_3B_FROZEN_GEN_PROTOCOLS=%q\n' "${ESM2_3B_FROZEN_GEN_PROTOCOLS}"
  printf 'ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS=%q\n' "${ESM2_3B_FROZEN_MAX_PARALLEL_FOLDS}"
  printf 'ESM2_3B_LORA_FOLDS=%q\n' "${ESM2_3B_LORA_FOLDS}"
  printf 'ESM2_3B_LORA_GEN_PROTOCOLS=%q\n' "${ESM2_3B_LORA_GEN_PROTOCOLS}"
  printf 'ESM2_3B_FIXED_LAYERS=%q\n' "${ESM2_3B_FIXED_LAYERS}"
  printf 'ESM2_3B_LORA_RANKS=%q\n' "${ESM2_3B_LORA_RANKS}"
  printf 'ESM2_3B_LORA_GEN_RANKS=%q\n' "${ESM2_3B_LORA_GEN_RANKS}"
  printf 'ESM2_3B_EXTRACT_BS=%q\n' "${ESM2_3B_EXTRACT_BS}"
  printf 'ESM2_3B_LORA_MICRO_BS=%q\n' "${ESM2_3B_LORA_MICRO_BS}"
  printf 'ESM2_3B_LORA_EVAL_BS=%q\n' "${ESM2_3B_LORA_EVAL_BS}"
  printf 'ESM2_3B_LORA_CKPT_EVERY_N=%q\n' "${ESM2_3B_LORA_CKPT_EVERY_N}"
)"
for _try in 1 2 3; do
  printf '%s\n' "${_run_env_payload}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.run_env" && break
  [ "$_try" -eq 3 ] && exit 1
  sleep 6
done

echo "[esm2-3b-v44] launching remote (mode=${ESM2_3B_MODE}, frozen_folds=${ESM2_3B_FROZEN_FOLDS}, lora_folds=${ESM2_3B_LORA_FOLDS}, ranks=${ESM2_3B_LORA_RANKS}) at $(date -u +%FT%TZ)..."
ssh_retry -n "root@${host}" "chmod +x ${REMOTE_ROOT}/esm2_3b_v44_remote.sh; nohup setsid bash ${REMOTE_ROOT}/esm2_3b_v44_remote.sh </dev/null >${REMOTE_ROOT}/esm2_3b_v44_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/job.pid" || exit 1

ssh_fail_streak=0; loop_tick=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen_esm2_3b_v44/job.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen_esm2_3b_v44/job.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen_esm2_3b_v44/job.failed)";
    elif [ -f /root/plm_gen_esm2_3b_v44/job.pid ] && ! kill -0 "$(cat /root/plm_gen_esm2_3b_v44/job.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 3 /root/plm_gen_esm2_3b_v44/esm2_3b_v44_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"
  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[esm2-3b-v44 $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"
  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1)); [ "$ssh_fail_streak" -ge 25 ] && exit 1; sleep 45; continue
  fi
  ssh_fail_streak=0; loop_tick=$((loop_tick + 1))
  if [ "$((loop_tick % 16))" -eq 0 ] && [[ "$st_head" == "STATE=RUNNING" ]]; then
    [ "${ESM2_3B_MODE}" != "lora" ] && rsync_retry --exclude '*.tmp*' --exclude '.fold_claims/' "root@${host}:${REMOTE_FROZEN_ROOT}/" "${LOCAL_FROZEN_ROOT}/" >/dev/null 2>&1 || true
    [ "${ESM2_3B_MODE}" != "frozen" ] && rsync_retry --exclude '*.tmp*' --exclude '.claims/' "root@${host}:${REMOTE_LORA_ROOT}/" "${LOCAL_LORA_ROOT}/" >/dev/null 2>&1 || true
  fi
  if [[ "$st_head" == "STATE=DONE" ]]; then break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_3b_v44_remote.log" "${PRIMARY_OUT_ROOT}/esm2_3b_v44_remote.log" || true
    [ "${ESM2_3B_MODE}" != "lora" ] && rsync_retry --exclude '.fold_claims/' "root@${host}:${REMOTE_FROZEN_ROOT}/" "${LOCAL_FROZEN_ROOT}/" || true
    [ "${ESM2_3B_MODE}" != "frozen" ] && rsync_retry --exclude '.claims/' "root@${host}:${REMOTE_LORA_ROOT}/" "${LOCAL_LORA_ROOT}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_3b_v44_remote.log" "${PRIMARY_OUT_ROOT}/esm2_3b_v44_remote.log" || true
IFS=',' read -ra _EXP_FR_FOLDS <<< "${ESM2_3B_FROZEN_FOLDS}"
IFS=',' read -ra _EXP_FR_GEN <<< "${ESM2_3B_FROZEN_GEN_PROTOCOLS}"
IFS=',' read -ra _EXP_LO_FOLDS <<< "${ESM2_3B_LORA_FOLDS}"
IFS=',' read -ra _EXP_LO_GEN <<< "${ESM2_3B_LORA_GEN_PROTOCOLS}"
IFS=',' read -ra _EXP_RANKS <<< "${ESM2_3B_LORA_RANKS}"
_GEN_RANKS_EFF="${ESM2_3B_LORA_GEN_RANKS:-${ESM2_3B_LORA_RANKS}}"
IFS=',' read -ra _EXP_GEN_RANKS <<< "${_GEN_RANKS_EFF}"
if [ "${ESM2_3B_MODE}" = "both" ] || [ "${ESM2_3B_MODE}" = "frozen" ]; then
  rsync_retry --exclude '.fold_claims/' "root@${host}:${REMOTE_FROZEN_ROOT}/" "${LOCAL_FROZEN_ROOT}/" || pull_ok=0
  for req in "${LOCAL_FROZEN_ROOT}/factorial_report.txt" "${LOCAL_FROZEN_ROOT}/factorial_summary.json" "${LOCAL_FROZEN_ROOT}/oof_predictions_head_2x2.tsv"; do
    [ -s "$req" ] || { echo "[esm2-3b-v44] ERROR: missing frozen summary $req" >&2; pull_ok=0; }
  done
  for fi in "${_EXP_FR_FOLDS[@]}"; do
    fi="${fi// /}"
    [ -z "$fi" ] && continue
    shopt -s nullglob
    _f_main=("${LOCAL_FROZEN_ROOT}/main/fold${fi}__"*.pt)
    _f_ckpts=("${LOCAL_FROZEN_ROOT}/checkpoints/fold${fi}__"*"_ckpt.pt")
    shopt -u nullglob
    if [ "${#_f_main[@]}" -eq 0 ] || [ ! -s "${_f_main[0]}" ]; then
      echo "[esm2-3b-v44] ERROR: missing frozen main artifact for fold ${fi}" >&2
      pull_ok=0
    fi
    if [ "${#_f_ckpts[@]}" -eq 0 ] || [ ! -s "${_f_ckpts[0]}" ]; then
      echo "[esm2-3b-v44] ERROR: missing frozen checkpoint for fold ${fi}" >&2
      pull_ok=0
    fi
  done
  for gp in "${_EXP_FR_GEN[@]}"; do
    gp="${gp// /}"
    [ -z "$gp" ] && continue
    shopt -s nullglob
    _f_gen=("${LOCAL_FROZEN_ROOT}/gen/${gp}__"*.pt)
    shopt -u nullglob
    if [ "${#_f_gen[@]}" -eq 0 ] || [ ! -s "${_f_gen[0]}" ]; then
      echo "[esm2-3b-v44] ERROR: missing frozen gen artifact for ${gp}" >&2
      pull_ok=0
    fi
  done
fi
if [ "${ESM2_3B_MODE}" = "both" ] || [ "${ESM2_3B_MODE}" = "lora" ]; then
  rsync_retry --exclude '.claims/' "root@${host}:${REMOTE_LORA_ROOT}/" "${LOCAL_LORA_ROOT}/" || pull_ok=0
  for req in "${LOCAL_LORA_ROOT}/sweep_report.txt" "${LOCAL_LORA_ROOT}/sweep_summary.json" "${LOCAL_LORA_ROOT}/oof_predictions_esm2_3b_lora_v44.tsv"; do
    [ -s "$req" ] || { echo "[esm2-3b-v44] ERROR: missing LoRA summary $req" >&2; pull_ok=0; }
  done
  for fi in "${_EXP_LO_FOLDS[@]}"; do
    fi="${fi// /}"
    [ -z "$fi" ] && continue
    for _lp_m in "${LOCAL_LORA_ROOT}/lp/main_fold${fi}.pt" "${LOCAL_LORA_ROOT}/lp_inits/main_fold${fi}.pt"; do
      if [ ! -s "${_lp_m}" ]; then
        echo "[esm2-3b-v44] ERROR: missing LoRA LP main artifact ${_lp_m}" >&2
        pull_ok=0
      fi
    done
    for rk in "${_EXP_RANKS[@]}"; do
      rk="${rk// /}"
      [ -z "$rk" ] && continue
      _l_pt="${LOCAL_LORA_ROOT}/lora/main_r${rk}_fold${fi}.pt"
      _l_ckpt="${LOCAL_LORA_ROOT}/checkpoints/main_r${rk}_fold${fi}_ckpt.pt"
      if [ ! -s "${_l_pt}" ]; then
        echo "[esm2-3b-v44] ERROR: missing LoRA result ${_l_pt}" >&2
        pull_ok=0
      fi
      if [ ! -s "${_l_ckpt}" ]; then
        echo "[esm2-3b-v44] ERROR: missing LoRA checkpoint ${_l_ckpt}" >&2
        pull_ok=0
      fi
    done
  done
  for gp in "${_EXP_LO_GEN[@]}"; do
    gp="${gp// /}"
    [ -z "$gp" ] && continue
    for _lp_p in "${LOCAL_LORA_ROOT}/lp/gen_${gp}_fold0.pt" "${LOCAL_LORA_ROOT}/lp_inits/gen_${gp}_fold0.pt"; do
      if [ ! -s "${_lp_p}" ]; then
        echo "[esm2-3b-v44] ERROR: missing LoRA LP gen artifact ${_lp_p}" >&2
        pull_ok=0
      fi
    done
    for rk in "${_EXP_GEN_RANKS[@]}"; do
      rk="${rk// /}"
      [ -z "$rk" ] && continue
      _l_gen="${LOCAL_LORA_ROOT}/lora/gen_r${rk}_${gp}_fold0.pt"
      if [ ! -s "${_l_gen}" ]; then
        echo "[esm2-3b-v44] ERROR: missing LoRA gen result ${_l_gen}" >&2
        pull_ok=0
      fi
    done
  done
fi
[ "$pull_ok" -eq 1 ] || { PRESERVE_ON_PULL_FAIL=1; exit 1; }

echo "[esm2-3b-v44] Pulled ESM-2 3B artifacts verified."
if [ "${ESM2_3B_MODE}" = "both" ] || [ "${ESM2_3B_MODE}" = "lora" ] || [ -s "${LOCAL_LORA_ROOT}/sweep_summary.json" ]; then
  echo "[esm2-3b-v44] Running local Phase-3 aggregation (5-Way SOTA vs 6-Way & 7-Way cross-paradigm blends)..."
  "${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/train_esm2_3b_v44_lora.py" \
    --phase aggregate \
    --v4-split-dir "${V4_SPLIT_DIR}" \
    --out-dir "${LOCAL_LORA_ROOT}" \
    --esm2-3b-frozen-dir "${LOCAL_FROZEN_ROOT}" \
    --model-id "${ESM2_3B_MODEL_ID}" \
    --folds "${ESM2_3B_LORA_FOLDS}" \
    --gen-protocols "${ESM2_3B_LORA_GEN_PROTOCOLS}" \
    --lora-ranks "${ESM2_3B_LORA_RANKS}" \
    --skip-split-gate || { echo "[esm2-3b-v44] ERROR: local post-pull aggregate failed (pulled artifacts intact; tearing down instance)." >&2; exit 1; }
fi
echo "[esm2-3b-v44] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
