#!/usr/bin/env bash
# vast/lockbox_v44_regimes_run.sh — Isolated Vast.ai runner for Option-3 Lockbox generation + full evaluation.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./lockbox_v44_regimes_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/lockbox_v44_regimes_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

if [ ! -f "${LOCAL_LOCKBOX_DIR}/preregistered_spec.json" ]; then
  echo "[lockbox-run] ERROR: ${LOCAL_LOCKBOX_DIR}/preregistered_spec.json missing; run build_lockbox_v44_regimes_inputs.py first." >&2
  exit 2
fi

RUNNER_STATUS_FILE="${LOCAL_LOCKBOX_DIR}/vast_lockbox_runner.status"
echo "$$" > "${LOCAL_LOCKBOX_DIR}/vast_lockbox_runner.pid"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""; WD_PID=""; MAIN_PID="$$"; host=""; port=""; RSH=""
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  echo "[lockbox-run] cleanup: tearing down instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc}..." >&2
  if [ "$exit_rc" -ne 0 ] && [ -n "${host:-}" ] && [ -n "${port:-}" ] && [ -n "${RSH:-}" ]; then
    echo "[lockbox-run] cleanup: best-effort final rsync before teardown..." >&2
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_LOCKBOX_DIR}/lockbox_remote.log" >/dev/null 2>&1 || true
    rsync -az -e "$RSH" --exclude 'pdbs/' --exclude '*.tar.gz' "root@${host}:${REMOTE_LOCKBOX_DIR}/" "${LOCAL_LOCKBOX_DIR}/" >/dev/null 2>&1 || true
  fi
  [ -n "${INSTANCE_ID:-}" ] && vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  bash ./lockbox_v44_regimes_teardown.sh || true
  [ "$exit_rc" -eq 0 ] && echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}" || echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[lockbox-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — signaling main runner." >&2
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
  sleep 120
  bash ./lockbox_v44_regimes_teardown.sh || true
) &
WD_PID=$!

query="rentable=true num_gpus>=${VAST_NUM_GPUS} gpu_ram>=${VAST_MIN_GPU_RAM} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873,56435404,56435409}"
ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[lockbox-run] searching offers (${prov_try}/4): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || exit 1
  read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" WANT_GPUS="${VAST_NUM_GPUS}" MIN_VRAM="${VAST_MIN_GPU_RAM}" MAX_DPH="${VAST_MAX_DPH}" GPU_FILTER="${VAST_GPU_NAME_FILTER}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
want_gpus = int(os.environ.get("WANT_GPUS", "1"))
min_vram = float(os.environ.get("MIN_VRAM", "75"))
max_dph = float(os.environ.get("MAX_DPH", "3.20"))
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP","Quadro","RTX 8000","Q RTX","V100","P100","P40","T4","Titan","2080","GTX","4080","4070","4060","5090","5080","5070","B200","B100","B300","GB200","GH200","PRO 6000","PRO_6000","PRO 5000","Blackwell")
slow_geo = (", CN",", HK",", TW",", VN","China","Hong Kong")
pref, fb = [], []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip: continue
    gname, geo = str(o.get("gpu_name","")), str(o.get("geolocation",""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo): continue
    cc = o.get("compute_cap")
    if cc is not None:
        try:
            ccf = float(cc); ccv = int(round(ccf*100)) if ccf < 20 else int(round(ccf))
            if not (800 <= ccv <= 900): continue
        except Exception: pass
    ng = int(o.get("num_gpus", 0) or 0)
    if ng != want_gpus: continue
    gv = float(o.get("gpu_ram", 0) or 0)
    if gv > 1024: gv /= 1024.0
    if gv < min_vram: continue
    dph = float(o.get("dph_total", o.get("dph_base", 999)) or 999)
    if dph > max_dph: continue
    gname_s = gname.replace(" ", "_")
    geo_s = geo.replace(" ", "_")
    rec = (dph, oid, f"{ng}x{gname_s}_{gv:.0f}GB@{geo_s}")
    if gpu_filter and gpu_filter in gname.lower(): pref.append(rec)
    else: fb.append(rec)
cands = sorted(pref) if pref else sorted(fb)
if not cands: sys.exit(1)
dph, oid, desc = cands[0]
print(f"{oid} {dph:.3f} {desc}")
') || { echo "[lockbox-run] no matching offer found" >&2; exit 1; }

  echo "[lockbox-run] renting offer=${offer_id} (\$${offer_dph}/hr, ${offer_desc})..."
  create_out="$(vastai_json create instance "$offer_id" --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" --ssh --direct --label "$VAST_LABEL" --onstart-cmd "env | grep -E '^(CUDA|NVIDIA|PATH)=' >/dev/null || true")" || { SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"; continue; }
  INSTANCE_ID="$(printf '%s' "$create_out" | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["new_contract"])')"
  echo "[lockbox-run] created instance=${INSTANCE_ID}; waiting up to ${VAST_SSH_WAIT_MIN}m for SSH..."

  deadline=$(( $(date +%s) + VAST_SSH_WAIT_MIN * 60 ))
  host=""; port=""
  while [ "$(date +%s)" -lt "$deadline" ]; do
    info="$(vastai_json show instance "$INSTANCE_ID" 2>/dev/null || true)"
    read -r st h p < <(printf '%s' "$info" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: print("err - -"); sys.exit(0)
st = d.get("actual_status") or d.get("cur_state") or "unknown"
h = d.get("public_ipaddr") or d.get("ssh_host") or "-"
ports = d.get("ports") or {}
p = "-"
if "22/tcp" in ports and ports["22/tcp"]:
    p = str(ports["22/tcp"][0].get("HostPort", "-"))
elif d.get("ssh_port"):
    p = str(d["ssh_port"])
print(st, h, p)
' 2>/dev/null || echo "err - -")
    if [ "$st" = "running" ] && [ "$h" != "-" ] && [ "$p" != "-" ]; then
      RSH="ssh -i ${SSH_KEY} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -p ${p}"
      if $RSH "root@${h}" "nvidia-smi -L" >/dev/null 2>&1; then
        host="$h"; port="$p"; ssh_ready=1; break
      fi
    fi
    sleep 15
  done
  [ "$ssh_ready" -eq 1 ] && break
  echo "[lockbox-run] instance ${INSTANCE_ID} failed SSH readiness; destroying and retrying..."
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done

if [ "$ssh_ready" -ne 1 ]; then
  echo "[lockbox-run] ERROR: failed to provision SSH-ready instance after 4 attempts." >&2
  exit 1
fi
echo "[lockbox-run] SSH READY: root@${host}:${port} (instance=${INSTANCE_ID})"

$RSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_ROOT}/round2/.natural_build ${REMOTE_ROOT}/round2/repos_cache ${REMOTE_LOCKBOX_DIR} ${REMOTE_ROOT}/releases"

echo "[lockbox-run] staging scripts, lockbox inputs, and 4 model releases (LOCKBOX_EVAL_ONLY=${LOCKBOX_EVAL_ONLY:-0})..."
rsync -az -e "$RSH" \
  "${PROJECT_DIR}/round2/common.py" \
  "${PROJECT_DIR}/round2/construct_normalizer.py" \
  "${PROJECT_DIR}/round2/gen_lockbox_v44_regimes.py" \
  "${PROJECT_DIR}/round2/eval_lockbox_v44_regimes.py" \
  "root@${host}:${REMOTE_ROOT}/round2/"

rsync -az -e "$RSH" --exclude 'pdbs/' --exclude 'lockbox_remote.log*' --exclude 'vast_lockbox_*' \
  "${LOCAL_LOCKBOX_DIR}/" "root@${host}:${REMOTE_LOCKBOX_DIR}/"

if [ "${LOCKBOX_EVAL_ONLY:-0}" != "1" ]; then
  rsync -az -e "$RSH" "${V4_SPLIT_DIR}/v4_sequences.tsv" "root@${host}:${REMOTE_ROOT}/round2/v4_split/"
  rsync -az -e "$RSH" \
    "${PROJECT_DIR}/round2/.natural_build/viral_ref_sprot_clean.fasta" \
    "${PROJECT_DIR}/round2/.natural_build/viral_ref_large_nr90.fasta" \
    "root@${host}:${REMOTE_ROOT}/round2/.natural_build/"
  rsync -az -e "$RSH" --exclude '.git/' "${PROJECT_DIR}/round2/repos_cache/dplm" "root@${host}:${REMOTE_ROOT}/round2/repos_cache/"
fi

# Stage the 4 released model dirs (scripts + checkpoints only; skip eval/ TSVs to save transfer time)
for rel in proteinlens-esm2-3b-v44 proteinlens-esmc-600m-v44 proteinlens-progen3-3b-v44 proteinlens-esm2-650m-v44; do
  rsync -az -e "$RSH" --exclude 'eval/' --exclude 'lora_all*_other_ranks/' \
    "${PROJECT_DIR}/releases/${rel}" "root@${host}:${REMOTE_ROOT}/releases/"
done

rsync -az -e "$RSH" "${PROJECT_DIR}/vast/lockbox_v44_regimes_remote.sh" "root@${host}:${REMOTE_ROOT}/"

echo "[lockbox-run] launching detached remote job at $(date -u +%FT%TZ)..."
$RSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/lockbox_v44_regimes_remote.sh && setsid -f env LOCKBOX_TARGET_N=${LOCKBOX_TARGET_N} LOCKBOX_CELLS=${LOCKBOX_CELLS} LOCKBOX_EVAL_ONLY=${LOCKBOX_EVAL_ONLY:-0} bash ${REMOTE_ROOT}/lockbox_v44_regimes_remote.sh > ${REMOTE_ROOT}/remote.log 2>&1 < /dev/null"

ssh_fail_streak=0
tick=0
while true; do
  sleep 45
  tick=$((tick + 1))
  st="$($RSH "root@${host}" "if [ -f ${REMOTE_ROOT}/job.done ]; then echo DONE; elif [ -f ${REMOTE_ROOT}/job.failed ]; then echo FAILED:\$(cat ${REMOTE_ROOT}/job.failed); else echo RUNNING; fi; tail -n 2 ${REMOTE_ROOT}/remote.log 2>/dev/null | tr '\n' ' '" 2>/dev/null || echo "SSH_ERR")"
  if [[ "$st" == SSH_ERR* ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    echo "[lockbox-run $(date -u +%H:%M:%SZ)] STATE=SSH_RETRY (${ssh_fail_streak}/25)"
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[lockbox-run] ERROR: lost SSH permanently" >&2
      exit 1
    fi
    continue
  fi
  ssh_fail_streak=0
  first_line="$(printf '%s\n' "$st" | head -n 1)"
  tail_line="$(printf '%s\n' "$st" | tail -n +2 | tr -s ' ' | cut -c1-200)"
  echo "[lockbox-run $(date -u +%H:%M:%SZ)] STATE=${first_line} | ${tail_line}"

  # Periodic rsync every ~4.5 min
  if [ $((tick % 6)) -eq 0 ]; then
    rsync -az -e "$RSH" --exclude 'pdbs/' --exclude '*.tar.gz' "root@${host}:${REMOTE_LOCKBOX_DIR}/" "${LOCAL_LOCKBOX_DIR}/" >/dev/null 2>&1 || true
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_LOCKBOX_DIR}/lockbox_remote.log" >/dev/null 2>&1 || true
  fi

  if [ "$first_line" = "DONE" ]; then
    break
  elif [[ "$first_line" == FAILED* ]]; then
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_LOCKBOX_DIR}/lockbox_remote.log" >/dev/null 2>&1 || true
    echo "[lockbox-run] REMOTE FAILED (${first_line}); check ${LOCAL_LOCKBOX_DIR}/lockbox_remote.log" >&2
    exit 1
  fi
done

echo "[lockbox-run] pulling final lockbox artifacts..."
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_LOCKBOX_DIR}/lockbox_remote.log"
rsync -az -e "$RSH" --exclude 'pdbs/' --exclude '*.tar.gz' "root@${host}:${REMOTE_LOCKBOX_DIR}/" "${LOCAL_LOCKBOX_DIR}/"

echo "[lockbox-run] COMPLETE! Report -> ${LOCAL_LOCKBOX_DIR}/lockbox_report.txt"
