#!/usr/bin/env bash
# vast/wave4_run.sh — one-shot Wave 4 orchestrator on Vast.ai:
#   provision (>=40GB Ampere/Ada/Hopper) -> push code/inputs/caches -> setup + generate + eval -> pull back -> destroy
# Must be invoked as:
#   with-secret vastai_api_key -- bash vast/wave4_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./wave4_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/wave4_run.sh" >&2
  exit 2
fi

cleanup() {
  echo "[wave4-run] cleanup: tearing down plm-wave4 instances..." >&2
  bash ./wave4_teardown.sh || echo "[wave4-run] WARNING: teardown had an issue — verify with: with-secret vastai_api_key -- vastai show instances" >&2
  [ -n "${WD_PID:-}" ] && kill "$WD_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Independent watchdog matching VAST_DEADLINE_MIN
(
  sleep "$(( VAST_DEADLINE_MIN * 60 ))"
  echo "[wave4-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./wave4_teardown.sh
) &
WD_PID=$!
echo "[wave4-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

# Search offers: >=40GB VRAM, CUDA>=12.1, exclude CMP mining cards and Turing Quadro/RTX 8000
query="rentable=true num_gpus=1 gpu_ram>=${VAST_MIN_GPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[wave4-run] offer search failed"; exit 1; }

read -r offer_id offer_dph offer_gpu < <(printf '%s' "$offers" | python3 -I -c '
import sys, json
try:
    d = json.load(sys.stdin)
except Exception:
    d = []
bad = ("CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40")
good = [o for o in d if not any(b in str(o.get("gpu_name", "")) for b in bad)]
if good:
    o = min(good, key=lambda x: x.get("dph_total", 1e9))
    print(o.get("id"), o.get("dph_total"), str(o.get("gpu_name", "?")).replace(" ", "_"))
')

if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
  echo "[wave4-run] no matching Ampere+ >=40GB offer under \$${VAST_MAX_DPH}/hr" >&2
  exit 1
fi
if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
  echo "[wave4-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
  exit 1
fi
echo "[wave4-run] picked offer $offer_id : ${offer_gpu} @ \$${offer_dph}/hr"

onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-wave4 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
  echo "[wave4-run] create did NOT return a contract id. Aborting." >&2
  exit 1
fi
echo "[wave4-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

# Wait for sshd
echo "[wave4-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
host=""; port=""; ssh_ready=0
for _i in $(seq 1 $(( VAST_SSH_WAIT_MIN * 6 )) ); do
  info="$(vastai_json show instance "$INSTANCE_ID")" || true
  mapfile -t triplet < <(printf '%s' "$info" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = {}
if isinstance(d, list): d = d[0] if d else {}
print(d.get("actual_status") or "")
print(d.get("ssh_host") or "")
print(d.get("ssh_port") or "")
')
  st="${triplet[0]:-}"; host="${triplet[1]:-}"; port="${triplet[2]:-}"
  if [ "$st" = "running" ] && [ -n "$host" ] && [ -n "$port" ]; then
    if ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o BatchMode=yes "root@${host}" "true" 2>/dev/null; then
      ssh_ready=1
      break
    fi
  fi
  sleep 10
done
[ "$ssh_ready" -eq 1 ] || { echo "[wave4-run] instance never became ssh-ready"; exit 1; }
echo "[wave4-run] ssh ready at root@${host}:${port}"

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new"

echo "[wave4-run] pushing code, inputs_cache, repos_cache/dplm, and baseline .emb_cache..."
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2 ${REMOTE_ROOT}/inputs_round2 ${REMOTE_ROOT}/repos ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_pilot ${REMOTE_ROOT}/sequences_wave4"
rsync -az -e "$RSH" --exclude '.emb_cache' --exclude '__pycache__' --exclude 'repos_cache' --exclude 'inputs_cache' --exclude 'sequences_pilot' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/"
rsync -az -e "$RSH" "${PROJECT_DIR}/round2/inputs_cache/" "root@${host}:${REMOTE_ROOT}/inputs_round2/"
if [ -d "${PROJECT_DIR}/round2/repos_cache/dplm" ]; then
  rsync -az -e "$RSH" --exclude '__pycache__' "${PROJECT_DIR}/round2/repos_cache/dplm/" "root@${host}:${REMOTE_ROOT}/repos/dplm/"
fi
rsync -az -e "$RSH" "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/"
rsync -az -e "$RSH" "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/sequences_pilot/"
rsync -az -e "$RSH" "./wave4_remote.sh" "root@${host}:${REMOTE_ROOT}/wave4_remote.sh"

echo "[wave4-run] executing remote setup + Wave 4 generation + evaluation (N=${WAVE4_N})..."
remote_rc=0
$SSH "root@${host}" "bash ${REMOTE_ROOT}/wave4_remote.sh ${WAVE4_N}" || remote_rc=$?
echo "[wave4-run] remote script exited with code $remote_rc"

echo "[wave4-run] pulling sequences_wave4 (fastas, logs, .emb_cache, reports) back to ${PROJECT_DIR}/sequences_wave4/..."
mkdir -p "${PROJECT_DIR}/sequences_wave4"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave4/" "${PROJECT_DIR}/sequences_wave4/" || true

echo "[wave4-run] pulled files summary:"
ls -lh "${PROJECT_DIR}/sequences_wave4/" 2>/dev/null || true

exit "$remote_rc"
