#!/usr/bin/env bash
# vast/esm2_v44_layer_ablation_run.sh — Isolated Vast.ai runner for the ESM-2 650M v4.4
# 8-Layer Greedy Depth Search (32 PCs/layer) & Calculated-Stats Ablation.
# Uses its own unique label (`plm-esm2-v44-layer-ablation`) so it can run safely alongside
# `plm-esm2-v44-sweep` (Phase-2 LoRA) with zero interference!
#
# Run directly:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_layer_ablation_run.sh
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_v44_layer_ablation_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/esm2_v44_layer_ablation_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

FILTERED_ARGS=("$@")
EXTRA_TRAIN_ARGS="${FILTERED_ARGS[*]:-}"

mkdir -p "${LOCAL_OUT_ROOT}"

for _req in \
  "${PROJECT_DIR}/round2/train_esm2_v44_layer_ablation.py" \
  "${PROJECT_DIR}/round2/train_esm2_v44_sweep.py" \
  "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" \
  "${V4_SPLIT_DIR}/v4_sequences.tsv" \
  "${V4_SPLIT_DIR}/v4_matched_pairs.tsv" \
  "${V4_SPLIT_DIR}/v4_viral_exclusions.tsv" \
  "${V4_SPLIT_DIR}/v4_split_metadata.json" \
  "${V4_SPLIT_DIR}/v4_split_loader.py"; do
  if [ ! -s "$_req" ]; then
    echo "[esm2-v44-ablation] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done

echo "[esm2-v44-ablation] Running fail-closed local pre_gpu_split_gate.py on ${V4_SPLIT_DIR}..."
if ! "${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" --split-dir "${V4_SPLIT_DIR}"; then
  echo "[esm2-v44-ablation] ERROR: pre_gpu_split_gate.py FAILED; aborting before renting GPU!" >&2
  exit 2
fi

RUNNER_STATUS_FILE="${LOCAL_OUT_ROOT}/vast_ablation_runner.status"
RUNNER_PID_FILE="${LOCAL_OUT_ROOT}/vast_ablation_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[esm2-v44-ablation] pid=$$ extra_args='${EXTRA_TRAIN_ARGS}' out=${LOCAL_OUT_ROOT}"

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
MAIN_PID="$$"
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[esm2-v44-ablation] CRITICAL: Remote completed but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m grace." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./esm2_v44_layer_ablation_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${LOCAL_OUT_ROOT}/vast_ablation_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[esm2-v44-ablation] cleanup: tearing down Vast.ai instance (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./esm2_v44_layer_ablation_teardown.sh || echo "[esm2-v44-ablation] WARNING: teardown reported an issue" >&2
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
  echo "[esm2-v44-ablation-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown & exiting runner." >&2
  bash ./esm2_v44_layer_ablation_teardown.sh || true
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
) &
WD_PID=$!
echo "[esm2-v44-ablation] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

query="rentable=true num_gpus>=${VAST_NUM_GPUS:-1} gpu_ram>=${VAST_MIN_GPU_RAM:-75} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873}"
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[esm2-v44-ablation] searching offers (attempt ${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[esm2-v44-ablation] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" WANT_GPUS="${VAST_NUM_GPUS:-1}" MIN_VRAM="${VAST_MIN_GPU_RAM:-75}" GPU_FILTER="${VAST_GPU_NAME_FILTER:-H100}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
want_gpus = int(os.environ.get("WANT_GPUS", "1"))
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
fast_arch = ("H200", "H100", "A100")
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
    topo_bonus = 1.25 if ngpu == want_gpus else 1.0
    arch_bonus = 1.50 if ("H100" in gname or "H200" in gname) else (1.10 if any(fa in gname for fa in fast_arch) else 1.0)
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
    echo "[esm2-v44-ablation] no matching >=${VAST_NUM_GPUS}x${VAST_MIN_GPU_RAM}GB GPU offer (>=${VAST_MIN_CPU_RAM}GB RAM) under \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[esm2-v44-ablation] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  echo "[esm2-v44-ablation] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

  onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-esm2-ablation dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
    echo "[esm2-v44-ablation] create on offer $offer_id failed; skipping offer." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
    continue
  fi
  echo "[esm2-v44-ablation] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  echo "[esm2-v44-ablation] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
        echo "[esm2-v44-ablation] connected via direct SSH root@${host}:${port}"
        break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
         ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1
        echo "[esm2-v44-ablation] connected via proxy SSH root@${host}:${port}"
        break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    echo "[esm2-v44-ablation] probing live S3 download speed for ESM-2 650M..."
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
    echo "[esm2-v44-ablation] Throughput probe on offer ${offer_id}: ${probe_ok}"
    if [[ "$probe_ok" == PROBE_OK* ]]; then
      break
    fi
    echo "[esm2-v44-ablation] instance $INSTANCE_ID failed throughput gate (${probe_ok}); destroying and retrying..." >&2
    ssh_ready=0
  else
    echo "[esm2-v44-ablation] instance $INSTANCE_ID failed SSH readiness; destroying and retrying..." >&2
  fi
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[esm2-v44-ablation] exhausted all 4 provisioning attempts"; exit 1; }

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[esm2-v44-ablation] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

echo "[esm2-v44-ablation] staging lean v4.4 split (~56 MB) + round2/*.py + any resume artifacts..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_OUT_ROOT}" || exit 1
rsync_retry --include '*.py' --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
rsync_retry \
  --include 'v4_sequences.tsv' --include 'v4_matched_pairs.tsv' --include 'v4_viral_exclusions.tsv' \
  --include 'v4_split_metadata.json' --include 'v4_split_loader.py' --exclude '*' \
  "${V4_SPLIT_DIR}/" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || exit 1

for sub in greedy main loao; do
  if [ -d "${LOCAL_OUT_ROOT}/${sub}" ] && [ -n "$(ls -A "${LOCAL_OUT_ROOT}/${sub}" 2>/dev/null)" ]; then
    echo "[esm2-v44-ablation]   staging existing ${sub}/ for resume..."
    rsync_retry "${LOCAL_OUT_ROOT}/${sub}/" "root@${host}:${REMOTE_OUT_ROOT}/${sub}/" || exit 1
  fi
done
if [ -f "${LOCAL_OUT_ROOT}/greedy_selection.json" ]; then
  rsync_retry "${LOCAL_OUT_ROOT}/greedy_selection.json" "root@${host}:${REMOTE_OUT_ROOT}/greedy_selection.json" || exit 1
fi
rsync_retry "./esm2_v44_layer_ablation_remote.sh" "root@${host}:${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.sh" || exit 1

if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
  printf '%s\n' "${FILTERED_ARGS[@]}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.ablation_extra_args" || exit 1
else
  $SSH "root@${host}" ": > ${REMOTE_ROOT}/.ablation_extra_args" || exit 1
fi

echo "[esm2-v44-ablation] launching detached esm2_v44_layer_ablation_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
$SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.sh </dev/null >${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/ablation_remote.pid" || exit 1

ssh_fail_streak=0
loop_tick=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen_ablation/ablation.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen_ablation/ablation.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen_ablation/ablation.failed)";
    elif [ -f /root/plm_gen_ablation/ablation_remote.pid ] && ! kill -0 "$(cat /root/plm_gen_ablation/ablation_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 3 /root/plm_gen_ablation/esm2_v44_layer_ablation_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[esm2-v44-ablation $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[esm2-v44-ablation] ERROR: 25 consecutive SSH failures; aborting and tearing down." >&2
      exit 1
    fi
    sleep 45
    continue
  fi
  ssh_fail_streak=0

  loop_tick=$((loop_tick + 1))
  if [ "$((loop_tick % 16))" -eq 0 ] && [[ "$st_head" == "STATE=RUNNING" ]]; then
    rsync_retry "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" >/dev/null 2>&1 || true
  fi

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[esm2-v44-ablation] Remote ablation completed! Pulling all final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[esm2-v44-ablation] ERROR: Remote ablation failed ($st_head). Pulling logs & partial artifacts..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_layer_ablation_remote.log" || true
    rsync_retry "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/esm2_v44_layer_ablation_remote.log" "${LOCAL_OUT_ROOT}/esm2_v44_layer_ablation_remote.log" || true
rsync_retry "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || pull_ok=0

for req_file in \
  "${LOCAL_OUT_ROOT}/ablation_report.txt" \
  "${LOCAL_OUT_ROOT}/ablation_summary.json" \
  "${LOCAL_OUT_ROOT}/oof_predictions_layer_ablation.tsv"; do
  if [ ! -s "$req_file" ]; then
    echo "[esm2-v44-ablation] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[esm2-v44-ablation] Pulled layer-ablation artifacts verified:"
ls -lh "${LOCAL_OUT_ROOT}/ablation_report.txt" "${LOCAL_OUT_ROOT}/ablation_summary.json" "${LOCAL_OUT_ROOT}/oof_predictions_layer_ablation.tsv"
echo "[esm2-v44-ablation] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
