#!/usr/bin/env bash
# vast/poc_pertoken_run.sh — One-shot Vast.ai GPU runner for Step 2 Per-Token PoC:
#   1. Rents cheapest >=16GB GPU <= $0.50/hr (labelled plm-round3, with watchdog + EXIT teardown trap)
#   2. Pushes round2 scripts + FASTAs + existing .emb_cache (.npz) for the 27 clean cells & 3,000 naturals
#   3. Stages ESM-2 650M weights on the GPU instance and runs `python3 -u round2/poc_step2_gpu_pertoken.py`
#   4. Pulls back `round2/poc_step2_gpu_report.txt` and `round2/poc_step2_pertoken_summary.npz`
#   5. Immediately destroys the Vast.ai instance on exit.
#
# Run via:
#   with-secret vastai_api_key -- bash vast/poc_pertoken_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/poc_pertoken_run.sh" >&2
  exit 2
fi

INSTANCE_ID=""
cleanup() {
  echo "[poc-gpu] cleanup: tearing down plm-round3 instance (${INSTANCE_ID:-none})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./teardown.sh || echo "[poc-gpu] teardown reported a problem — verify with: with-secret vastai_api_key -- vastai show instances" >&2
  [ -n "${WD_PID:-}" ] && kill "$WD_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

bash ./watchdog.sh & WD_PID=$!
echo "[poc-gpu] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min)"

echo "[poc-gpu] searching offers: dph<=${VAST_MAX_DPH}, gpu_ram>=${VAST_MIN_GPU_RAM}, cuda>=12.1, reliability>=${VAST_MIN_RELIABILITY}"
query="rentable=true num_gpus=1 gpu_ram>=${VAST_MIN_GPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[poc-gpu] offer search failed"; exit 1; }

read -r offer_id offer_dph offer_gpu < <(printf '%s' "$offers" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP", "Quadro", "RTX 2080", "RTX_2080", "GTX", "Tesla V100", "V100", "P100", "P40", "T4")
good = [o for o in d if not any(b in str(o.get("gpu_name", "")) for b in bad)]
pool = good if good else d
if pool:
    o = min(pool, key=lambda x: x.get("dph_total", 1e9))
    print(o.get("id"), o.get("dph_total"), str(o.get("gpu_name", "?")).replace(" ", "_"))
')

if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
  echo "[poc-gpu] no offer matched the bar." >&2
  exit 1
fi
if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
  echo "[poc-gpu] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
  exit 1
fi
echo "[poc-gpu] picked offer $offer_id : ${offer_gpu} @ \$${offer_dph}/hr"

onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-round3 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
[ -n "$INSTANCE_ID" ] || { echo "[poc-gpu] create did NOT return a contract id. Aborting." >&2; exit 1; }
echo "[poc-gpu] created instance $INSTANCE_ID (label=${VAST_LABEL})"

echo "[poc-gpu] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
[ "$ssh_ready" -eq 1 ] || { echo "[poc-gpu] instance never became ssh-ready"; exit 1; }
echo "[poc-gpu] ssh ready at root@${host}:${port}"

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new"

echo "[poc-gpu] pushing round2 scripts + FASTAs + .emb_cache to root@${host}:${REMOTE_ROOT}"
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered"

rsync -az -e "$RSH" \
  --include '*.py' \
  --include 'natural_strata_combined.fasta' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/"

rsync -az -e "$RSH" "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/"
rsync -az -e "$RSH" "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/"
rsync -az -e "$RSH" "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/"
rsync -az -e "$RSH" "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/"

echo "[poc-gpu] staging ESM-2 weights & running poc_step2_gpu_pertoken.py on GPU..."
$SSH "root@${host}" "cd ${REMOTE_ROOT} && bash -s" <<'REMOTE_EOF'
set -euo pipefail
cd /root/plm_gen
pip -q install --no-input fair-esm scikit-learn numpy || pip install --no-input --break-system-packages fair-esm scikit-learn numpy

python3 - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
}
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print("[remote]   cached:", name); continue
    print("[remote]   downloading:", name)
    with urllib.request.urlopen(url, context=ctx, timeout=180) as r, open(dst, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b)
    print("[remote]   saved %d bytes -> %s" % (os.path.getsize(dst), dst))
PY

python3 -u round2/poc_step2_gpu_pertoken.py
REMOTE_EOF

echo "[poc-gpu] pulling back poc_step2_gpu_report.txt and poc_step2_pertoken_summary.npz..."
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/round2/poc_step2_gpu_report.txt" "${PROJECT_DIR}/round2/"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/round2/poc_step2_pertoken_summary.npz" "${PROJECT_DIR}/round2/" || true

echo "[poc-gpu] GPU PoC complete; cleanup trap will now destroy the instance."
