#!/usr/bin/env bash
# vast/lockbox_v44_unseen_run.sh — Isolated Vast.ai runner for Option-1 Unseen-Generator Lockbox.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./lockbox_v44_unseen_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/lockbox_v44_unseen_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

if [ ! -f "${LOCAL_UNSEEN_DIR}/preregistered_spec.json" ]; then
  echo "[unseen-run] ERROR: ${LOCAL_UNSEEN_DIR}/preregistered_spec.json missing; run build_lockbox_v44_unseen_inputs.py first." >&2
  exit 2
fi

RUNNER_STATUS_FILE="${LOCAL_UNSEEN_DIR}/vast_unseen_runner.status"
echo "$$" > "${LOCAL_UNSEEN_DIR}/vast_unseen_runner.pid"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""; WD_PID=""; MAIN_PID="$$"; host=""; port=""; RSH=""
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  echo "[unseen-run] cleanup: tearing down instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc}..." >&2
  if [ "$exit_rc" -ne 0 ] && [ -n "${host:-}" ] && [ -n "${port:-}" ] && [ -n "${RSH:-}" ]; then
    echo "[unseen-run] cleanup: best-effort final rsync before teardown..." >&2
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_UNSEEN_DIR}/unseen_remote.log" >/dev/null 2>&1 || true
    rsync -az -e "$RSH" --exclude '*.tar.gz' "root@${host}:${REMOTE_UNSEEN_DIR}/" "${LOCAL_UNSEEN_DIR}/" >/dev/null 2>&1 || true
  fi
  [ -n "${INSTANCE_ID:-}" ] && vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  bash ./lockbox_v44_unseen_teardown.sh || true
  [ "$exit_rc" -eq 0 ] && echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}" || echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[unseen-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — signaling main runner." >&2
  kill -TERM "${MAIN_PID}" 2>/dev/null || true
  sleep 120
  bash ./lockbox_v44_unseen_teardown.sh || true
) &
WD_PID=$!

query="rentable=true num_gpus>=${VAST_NUM_GPUS} gpu_ram>=${VAST_MIN_GPU_RAM} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873,56435404,56435409}"
ssh_ready=0
for prov_try in 1 2 3 4; do
  echo "[unseen-run] searching offers (${prov_try}/4): $query"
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
') || { echo "[unseen-run] no matching offer found" >&2; exit 1; }

  echo "[unseen-run] renting offer=${offer_id} (\$${offer_dph}/hr, ${offer_desc})..."
  create_out="$(vastai_json create instance "$offer_id" --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" --ssh --direct --label "$VAST_LABEL" --onstart-cmd "env | grep -E '^(CUDA|NVIDIA|PATH)=' >/dev/null || true")" || { SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"; continue; }
  INSTANCE_ID="$(printf '%s' "$create_out" | python3 -I -c 'import sys,json; print(json.load(sys.stdin)["new_contract"])')"
  echo "[unseen-run] created instance=${INSTANCE_ID}; waiting up to ${VAST_SSH_WAIT_MIN}m for SSH..."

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
  echo "[unseen-run] instance ${INSTANCE_ID} failed SSH readiness; destroying and retrying..."
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done

if [ "$ssh_ready" -ne 1 ]; then
  echo "[unseen-run] ERROR: failed to provision SSH-ready instance after 4 attempts." >&2
  exit 1
fi
echo "[unseen-run] SSH READY: root@${host}:${port} (instance=${INSTANCE_ID})"

$RSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_ROOT}/round2/.natural_build ${REMOTE_REGIMES_DIR} ${REMOTE_UNSEEN_DIR} ${REMOTE_ROOT}/releases" || { echo "[unseen-run] ERROR: remote mkdir failed" >&2; exit 1; }

echo "[unseen-run] staging scripts, Option-1 inputs, AFDB templates, v4.4 ref, viral refs, and 3 SOTA model releases..."
rsync -az -e "$RSH" \
  "${PROJECT_DIR}/round2/common.py" \
  "${PROJECT_DIR}/round2/construct_normalizer.py" \
  "${PROJECT_DIR}/round2/eval_lockbox_v44_regimes.py" \
  "${PROJECT_DIR}/round2/gen_lockbox_v44_unseen_gen.py" \
  "${PROJECT_DIR}/round2/eval_lockbox_v44_unseen_gen.py" \
  "root@${host}:${REMOTE_ROOT}/round2/" || { echo "[unseen-run] ERROR: rsync round2 scripts failed" >&2; exit 1; }

rsync -az -e "$RSH" --exclude 'unseen_remote.log*' --exclude 'vast_unseen_*' \
  "${LOCAL_UNSEEN_DIR}/" "root@${host}:${REMOTE_UNSEEN_DIR}/" || { echo "[unseen-run] ERROR: rsync Option-1 inputs failed" >&2; exit 1; }

rsync -az -e "$RSH" \
  "${LOCAL_REGIMES_DIR}/afdb_templates_inrange.json" \
  "${LOCAL_REGIMES_DIR}/lockbox_afdb_pdbs.tar.gz" \
  "${LOCAL_REGIMES_DIR}/lockbox_ql_pmf_inrange.json" \
  "root@${host}:${REMOTE_REGIMES_DIR}/" || { echo "[unseen-run] ERROR: rsync AFDB templates failed" >&2; exit 1; }

rsync -az -e "$RSH" "${V4_SPLIT_DIR}/v4_sequences.tsv" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || { echo "[unseen-run] ERROR: rsync v4_sequences.tsv failed" >&2; exit 1; }
rsync -az -e "$RSH" \
  "${PROJECT_DIR}/round2/.natural_build/viral_ref_sprot_clean.fasta" \
  "${PROJECT_DIR}/round2/.natural_build/viral_ref_large_nr90.fasta" \
  "root@${host}:${REMOTE_ROOT}/round2/.natural_build/" || { echo "[unseen-run] ERROR: rsync viral refs failed" >&2; exit 1; }

for rel in proteinlens-esm2-3b-v44 proteinlens-esmc-600m-v44 proteinlens-progen3-3b-v44; do
  rsync -az -e "$RSH" --exclude 'eval/' --exclude 'lora_all*_other_ranks/' \
    "${PROJECT_DIR}/releases/${rel}" "root@${host}:${REMOTE_ROOT}/releases/" || { echo "[unseen-run] ERROR: rsync release ${rel} failed" >&2; exit 1; }
done

rsync -az -e "$RSH" "${PROJECT_DIR}/vast/lockbox_v44_unseen_remote.sh" "root@${host}:${REMOTE_ROOT}/" || { echo "[unseen-run] ERROR: rsync remote script failed" >&2; exit 1; }

echo "[unseen-run] launching detached remote job at $(date -u +%FT%TZ)..."
$RSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/lockbox_v44_unseen_remote.sh && setsid -f env LOCKBOX_TARGET_N=${LOCKBOX_TARGET_N} LOCKBOX_CELLS=${LOCKBOX_CELLS} bash ${REMOTE_ROOT}/lockbox_v44_unseen_remote.sh > ${REMOTE_ROOT}/remote.log 2>&1 < /dev/null" || { echo "[unseen-run] ERROR: detached remote launch failed" >&2; exit 1; }

ssh_fail_streak=0
tick=0
while true; do
  sleep 45
  tick=$((tick + 1))
  st="$($RSH "root@${host}" "if [ -f ${REMOTE_ROOT}/job.done ]; then echo DONE; elif [ -f ${REMOTE_ROOT}/job.failed ]; then echo FAILED:\$(cat ${REMOTE_ROOT}/job.failed); else echo RUNNING; fi; tail -n 2 ${REMOTE_ROOT}/remote.log 2>/dev/null | tr '\n' ' '" 2>/dev/null || echo "SSH_ERR")"
  if [[ "$st" == SSH_ERR* ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    echo "[unseen-run $(date -u +%H:%M:%SZ)] STATE=SSH_RETRY (${ssh_fail_streak}/25)"
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[unseen-run] ERROR: lost SSH permanently" >&2
      exit 1
    fi
    continue
  fi
  ssh_fail_streak=0
  first_line="$(printf '%s\n' "$st" | head -n 1)"
  tail_line="$(printf '%s\n' "$st" | tail -n +2 | tr -s ' ' | cut -c1-200)"
  echo "[unseen-run $(date -u +%H:%M:%SZ)] STATE=${first_line} | ${tail_line}"

  if [ $((tick % 6)) -eq 0 ]; then
    rsync -az -e "$RSH" --exclude '*.tar.gz' "root@${host}:${REMOTE_UNSEEN_DIR}/" "${LOCAL_UNSEEN_DIR}/" >/dev/null 2>&1 || true
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_UNSEEN_DIR}/unseen_remote.log" >/dev/null 2>&1 || true
  fi

  if [ "$first_line" = "DONE" ]; then
    break
  elif [[ "$first_line" == FAILED* ]]; then
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_UNSEEN_DIR}/unseen_remote.log" >/dev/null 2>&1 || true
    echo "[unseen-run] REMOTE FAILED (${first_line}); check ${LOCAL_UNSEEN_DIR}/unseen_remote.log" >&2
    exit 1
  fi
done

echo "[unseen-run] pulling final Option-1 lockbox artifacts..."
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/remote.log" "${LOCAL_UNSEEN_DIR}/unseen_remote.log" || { echo "[unseen-run] ERROR: final rsync of remote.log failed" >&2; exit 1; }
rsync -az -e "$RSH" --exclude '*.tar.gz' "root@${host}:${REMOTE_UNSEEN_DIR}/" "${LOCAL_UNSEEN_DIR}/" || { echo "[unseen-run] ERROR: final rsync of lockbox outputs failed" >&2; exit 1; }

echo "[unseen-run] COMPLETE! Report -> ${LOCAL_UNSEEN_DIR}/unseen_gen_report.txt"
