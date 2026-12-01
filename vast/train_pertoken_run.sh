#!/usr/bin/env bash
# vast/train_pertoken_run.sh — SSH-resilient Vast.ai GPU runner for Single-Stage Unstripped PerTokenDetector (v1/v2/v2.1):
#   1. Rents best value >=24GB GPU (>=48GB host RAM) <= $0.50/hr (labelled plm-round3, with watchdog + EXIT teardown trap)
#   2. Pushes round2 scripts (incl. construct_normalizer.py) + natural_strata_*.fasta (incl. 12k) + clean synthetic sequence dirs (incl. sequences_wave5_filtered/)
#   3. Stages ESM-2 650M weights on the GPU instance and runs `python3 -u round2/train_pertoken_detector.py "$@"` via nohup
#   4. Pulls back `round2/train_pertoken_detector_v2_1_report.txt` and `round2/checkpoints/pertoken_detector_v2_1.pt`
#   5. Immediately destroys the Vast.ai instance on exit.
#
# Run via:
#   with-secret vastai_api_key -- bash vast/train_pertoken_run.sh
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh
# 12k naturals + 31 Wave-5 cells + 15-arch LOAO takes ~65-80 min; give 180 min headroom before dead-man cutoff
VAST_DEADLINE_MIN="${VAST_TRAIN_DEADLINE_MIN:-180}"

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/train_pertoken_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

EXTRA_ARGS="$*"
CUSTOM_CKPT_OUT=""
CUSTOM_FOLD_CKPT_OUT=""
CUSTOM_OOF_OUT=""
CUSTOM_REPORT_OUT=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --checkpoint-out)
      CUSTOM_CKPT_OUT="${2:-}"
      shift 2 || shift
      ;;
    --checkpoint-out=*)
      CUSTOM_CKPT_OUT="${1#--checkpoint-out=}"
      shift
      ;;
    --fold-checkpoints-out)
      CUSTOM_FOLD_CKPT_OUT="${2:-}"
      shift 2 || shift
      ;;
    --fold-checkpoints-out=*)
      CUSTOM_FOLD_CKPT_OUT="${1#--fold-checkpoints-out=}"
      shift
      ;;
    --oof-out)
      CUSTOM_OOF_OUT="${2:-}"
      shift 2 || shift
      ;;
    --oof-out=*)
      CUSTOM_OOF_OUT="${1#--oof-out=}"
      shift
      ;;
    --report-out)
      CUSTOM_REPORT_OUT="${2:-}"
      shift 2 || shift
      ;;
    --report-out=*)
      CUSTOM_REPORT_OUT="${1#--report-out=}"
      shift
      ;;
    *)
      shift
      ;;
  esac
done

for _p_opt in "${CUSTOM_CKPT_OUT}" "${CUSTOM_FOLD_CKPT_OUT}" "${CUSTOM_OOF_OUT}" "${CUSTOM_REPORT_OUT}"; do
  if [[ -n "$_p_opt" && "$_p_opt" == /* && "$_p_opt" != "${PROJECT_DIR}/"* ]]; then
    echo "[train-gpu] ERROR: custom output path '$_p_opt' must be relative to PROJECT_DIR (${PROJECT_DIR})" >&2
    exit 2
  fi
done

RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_v2_1_runner.status"
RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_v2_1_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"

INSTANCE_ID=""
WD_PID=""
cleanup() {
  local exit_rc=$?
  echo "[train-gpu] cleanup: tearing down plm-round3 instance (${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./teardown.sh || echo "[train-gpu] teardown reported a problem — verify with: with-secret vastai_api_key -- vastai show instances" >&2
  [ -n "${WD_PID:-}" ] && kill "$WD_PID" 2>/dev/null || true
  if [ "$exit_rc" -eq 0 ]; then
    echo "DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  else
    echo "FAILED:${exit_rc} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
  fi
}
trap cleanup EXIT INT TERM

bash ./watchdog.sh & WD_PID=$!
echo "[train-gpu] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min)"

MIN_VRAM="24"
MIN_CPU_RAM="48"
query="rentable=true num_gpus=1 gpu_ram>=${MIN_VRAM} cpu_ram>=${MIN_CPU_RAM} cuda_max_good>=12.1 reliability>0.97 dph<=${VAST_MAX_DPH} inet_down>=800 disk_space>=${VAST_DISK_GB}"

SKIP_OFFERS=""
host=""; port=""; ssh_ready=0
for prov_try in 1 2 3; do
  echo "[train-gpu] searching offers (attempt ${prov_try}/3): $query"
  offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[train-gpu] offer search failed"; exit 1; }

  read -r offer_id offer_dph offer_gpu < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
try: d = json.load(sys.stdin)
except Exception: d = []
bad = ("CMP", "Quadro", "Q RTX", "RTX 2080", "RTX_2080", "GTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan")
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
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 40.0)
    inet = float(o.get("inet_down") or 800.0)
    inet_b = 1.25 if inet >= 2000 else 1.0
    score = (dlperf * inet_b) / max(dph, 0.08)
    cands.append((score, o))
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    o = cands[0][1]
    print(o.get("id"), o.get("dph_total"), str(o.get("gpu_name", "?")).replace(" ", "_"))
')

  if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
    echo "[train-gpu] no offer matched the bar." >&2
    exit 1
  fi
  if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
    echo "[train-gpu] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
    exit 1
  fi
  echo "[train-gpu] picked offer $offer_id : ${offer_gpu} @ \$${offer_dph}/hr"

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
  if [ -z "$INSTANCE_ID" ]; then
    echo "[train-gpu] create on offer $offer_id did NOT return a contract id; skipping..." >&2
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
    continue
  fi
  echo "[train-gpu] created instance $INSTANCE_ID (label=${VAST_LABEL})"

  echo "[train-gpu] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
        echo "[train-gpu] connected via direct SSH root@${host}:${port}"
        break
      fi
      if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
         ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
        host="$proxy_host"; port="$proxy_port"; ssh_ready=1
        echo "[train-gpu] connected via proxy SSH root@${host}:${port}"
        break
      fi
    fi
    sleep 10
  done

  if [ "$ssh_ready" -eq 1 ]; then
    break
  fi
  echo "[train-gpu] instance $INSTANCE_ID failed SSH readiness; destroying and retrying next offer..." >&2
  vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  INSTANCE_ID=""
  SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
done
[ "$ssh_ready" -eq 1 ] || { echo "[train-gpu] exhausted 3 provisioning attempts"; exit 1; }

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

echo "[train-gpu] pushing round2 scripts + natural_strata_*.fasta (incl. 12k) + clean synthetic FASTAs (incl. Wave 5) to root@${host}:${port}"
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered"

rsync -az -e "$RSH" \
  --include '*.py' \
  --include 'natural_strata_*.fasta' \
  --exclude '*' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/"

rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/"
rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/"
if [ -d "${PROJECT_DIR}/sequences_wave5_filtered" ]; then
  rsync -az -e "$RSH" --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/"
fi

$SSH "root@${host}" "cat > ${REMOTE_ROOT}/run_train_v2.sh" <<'REMOTE_EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /root/plm_gen
rm -f /root/plm_gen/train.done /root/plm_gen/train.failed
trap 'rc=$?; echo "$rc" > /root/plm_gen/train.failed; exit "$rc"' ERR

pip -q install --no-input fair-esm scikit-learn scipy numpy || pip install --no-input --break-system-packages fair-esm scikit-learn scipy numpy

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

# shellcheck disable=SC2086
python3 -u round2/train_pertoken_detector.py ${EXTRA_ARGS:-}
echo "0" > /root/plm_gen/train.done
REMOTE_EOF

echo "[train-gpu] launching detached run_train_v2.sh (${EXTRA_ARGS}) on GPU..."
$SSH "root@${host}" "chmod +x ${REMOTE_ROOT}/run_train_v2.sh && EXTRA_ARGS='${EXTRA_ARGS}' setsid bash ${REMOTE_ROOT}/run_train_v2.sh </dev/null >${REMOTE_ROOT}/train.log 2>&1 &"

while true; do
  sleep 45
  st_out="$($SSH "root@${host}" '
    if [ -f /root/plm_gen/train.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/train.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/train.failed)";
    else echo "STATE=RUNNING"; fi
    tail -n 3 /root/plm_gen/train.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$st_out" | head -n 1)"
  echo "[train-gpu $(date -u +%H:%M:%SZ)] $(printf '%s' "$st_out" | tr '\n' ' ' | cut -c1-220)"
  if [[ "$st_head" == "STATE=DONE" ]]; then
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[train-gpu] ERROR: remote training failed ($st_head)" >&2
    $SSH "root@${host}" "tail -n 60 /root/plm_gen/train.log" >&2 || true
    exit 1
  fi
done

echo "[train-gpu] pulling back report(s), OOF TSV(s), and production + fold checkpoint(s)..."
mkdir -p "${PROJECT_DIR}/round2/checkpoints"
rsync -az -e "$RSH" --include 'train_pertoken_detector*report*.txt' --include 'oof_predictions*.tsv' --exclude '*' "root@${host}:${REMOTE_ROOT}/round2/" "${PROJECT_DIR}/round2/"
rsync -az -e "$RSH" --include '*.pt' --exclude '*' "root@${host}:${REMOTE_ROOT}/round2/checkpoints/" "${PROJECT_DIR}/round2/checkpoints/"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/train.log" "${PROJECT_DIR}/round2/train_pertoken_v2_1_gpu.log" || true

for _cust_path in "${CUSTOM_REPORT_OUT}" "${CUSTOM_CKPT_OUT}" "${CUSTOM_FOLD_CKPT_OUT}" "${CUSTOM_OOF_OUT}"; do
  if [ -n "${_cust_path:-}" ]; then
    rel_p="${_cust_path#${PROJECT_DIR}/}"
    mkdir -p "$(dirname "${PROJECT_DIR}/${rel_p}")"
    rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/${rel_p}" "${PROJECT_DIR}/${rel_p}" || true
  fi
done

echo "[train-gpu] training complete; cleanup trap will now destroy the instance."
