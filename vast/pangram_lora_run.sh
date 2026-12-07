#!/usr/bin/env bash
# vast/pangram_lora_run.sh — End-to-end Vast.ai runner for the 2-GPU Pangram Attention-Only LoRA Shootout:
#   - GPU 0: ESM-2 650M (Attention-only LoRA q,k,v,o r=16, 0 FFN + 3.8k UniversalPangramReadout on H_last)
#   - GPU 1: Tranception_Large (Attention-only LoRA c_attn[q,k,v]+c_proj[o] r=16, 0 FFN + 3.8k UniversalPangramReadout on H_last)
#   - Writes strictly to round2/pangram_lora_v3/ (never overwrites v2.7 or v3 artifacts!)
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/pangram_lora_run.sh
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./pangram_lora_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/pangram_lora_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
SPLIT_VERSION="v3"
V4_SPLIT_DIR="${PROJECT_DIR}/round2/v4_split"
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
    --split-version)
      SPLIT_VERSION="${2:?--split-version requires v3 or v4}"
      FILTERED_ARGS+=("$1" "$2")
      shift 2
      ;;
    --split-version=*)
      SPLIT_VERSION="${1#*=}"
      FILTERED_ARGS+=("$1")
      shift
      ;;
    --v4-split-dir)
      V4_SPLIT_DIR="${2:?--v4-split-dir requires path}"
      FILTERED_ARGS+=("$1" "$2")
      shift 2
      ;;
    --v4-split-dir=*)
      V4_SPLIT_DIR="${1#*=}"
      FILTERED_ARGS+=("$1")
      shift
      ;;
    *)
      FILTERED_ARGS+=("$1")
      shift
      ;;
  esac
done
EXTRA_TRAIN_ARGS="${FILTERED_ARGS[*]:-}"

mkdir -p "${LOCAL_OUT_ROOT}"

# Pre-renting local file integrity check (zero viral/pilot lockbox files touched!)
LOCAL_WAVE6_DIR="${PROJECT_DIR}/sequences_wave6_filtered"
LOCAL_WAVE7_DIR="${PROJECT_DIR}/sequences_wave7_filtered"
LOCAL_WAVE71_DIR="${PROJECT_DIR}/sequences_wave71_filtered"
for _wdir in "$LOCAL_WAVE6_DIR" "$LOCAL_WAVE7_DIR" "$LOCAL_WAVE71_DIR"; do
  if [ ! -f "${_wdir}/_ALL_DONE" ]; then
    echo "[pangram-run] ERROR: Missing completed wave directory ${_wdir}/_ALL_DONE; aborting before renting GPU." >&2
    exit 2
  fi
done

for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/natural_matched_family_v3_w71.fasta" \
  "${PROJECT_DIR}/round2/matched_family_pairs_v3_w71.tsv" \
  "${PROJECT_DIR}/round2/w7_protmamba_ql_keep_manifest.tsv" \
  "${PROJECT_DIR}/round2/w71_zymctrl_ql_keep_manifest.tsv" \
  "${PROJECT_DIR}/round2/aux_v26_strict_exclusions.tsv" \
  "${PROJECT_DIR}/round2/w55_holdout_clean_manifest.tsv" \
  "${PROJECT_DIR}/round2/w55_train_leak_exclusions_v3.tsv" \
  "${PROJECT_DIR}/round2/v3_run5_backup/oof_predictions_v3.tsv" \
  "${PROJECT_DIR}/round2/v3_run5_backup/wave55_stress_predictions_v3.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/pangram_lora_detector.py" \
  "${PROJECT_DIR}/round2/train_pangram_lora_shootout.py" \
  "${PROJECT_DIR}/round2/test_pangram_lora.py"; do
  if [ ! -s "$_req" ]; then
    echo "[pangram-run] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done

# Hard Fail-Closed Pre-GPU Split & Provenance Gate when running on v4 split (blocks Vast rental at $0.00)
if [ "${SPLIT_VERSION}" = "v4" ]; then
  if [ ! -f "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" ] || [ ! -f "${V4_SPLIT_DIR}/v4_split_metadata.json" ]; then
    echo "[pangram-run] ERROR: Missing pre_gpu_split_gate.py or ${V4_SPLIT_DIR}/v4_split_metadata.json for --split-version v4; aborting before renting GPU!" >&2
    exit 2
  fi
  echo "[pangram-run] Running fail-closed pre_gpu_split_gate.py on ${V4_SPLIT_DIR} before renting GPU..."
  if ! "${PROJECT_DIR}/.venv/bin/python" -u "${PROJECT_DIR}/round2/pre_gpu_split_gate.py" --split-dir "${V4_SPLIT_DIR}"; then
    echo "[pangram-run] ERROR: pre_gpu_split_gate.py FAILED; aborting before renting GPU!" >&2
    exit 2
  fi
fi

RUNNER_LOG_FILE="${LOCAL_OUT_ROOT}/vast_pangram_lora_runner.log"
RUNNER_STATUS_FILE="${LOCAL_OUT_ROOT}/vast_pangram_lora_runner.status"
RUNNER_PID_FILE="${LOCAL_OUT_ROOT}/vast_pangram_lora_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[pangram-run] pid=$$ extra_args='${EXTRA_TRAIN_ARGS}' logging to ${RUNNER_LOG_FILE}"

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[pangram-run] CRITICAL: Remote completed shootout but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./pangram_lora_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${LOCAL_OUT_ROOT}/vast_pangram_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[pangram-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./pangram_lora_teardown.sh || echo "[pangram-run] WARNING: pangram_lora_teardown reported an issue" >&2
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
  echo "[pangram-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./pangram_lora_teardown.sh
) &
WD_PID=$!
echo "[pangram-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[pangram-run] attached to instance $INSTANCE_ID at root@${host}:${port} at $(date -u +%FT%TZ)"
else
  query="rentable=true num_gpus>=2 gpu_ram>=${VAST_MIN_GPU_RAM:-38} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

  SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,54822822,48658873}"
  host=""; port=""; ssh_ready=0
  for prov_try in 1 2 3 4; do
    echo "[pangram-run] searching offers (attempt ${prov_try}/4): $query"
    offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[pangram-run] offer search failed"; exit 1; }

    read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" GPU_FILTER="${VAST_GPU_NAME_FILTER:-}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("L40", "6000 Ada", "6000_Ada", "A100", "H100")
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
    if not (ngpu >= 2 and gram_gb >= 38.0):
        continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 500.0)
    topo_bonus = 1.15 if ngpu == 2 else 1.0
    arch_bonus = 1.25 if any(fa in gname for fa in fast_arch) else 1.0
    inet_bonus = 1.10 if inet >= 1000 else 1.0
    score = (dlperf * topo_bonus * arch_bonus * inet_bonus) / max(dph, 0.25)
    if gpu_filter and gpu_filter in gname.lower() and ngpu == 2:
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
      echo "[pangram-run] no matching >=2x38GB GPU offer under \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
      echo "[pangram-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    echo "[pangram-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

    onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-pangram-lora dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
      echo "[pangram-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
      SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
      continue
    fi
    echo "[pangram-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

    echo "[pangram-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
          echo "[pangram-run] connected via direct SSH root@${host}:${port}"
          break
        fi
        if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
           ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
          host="$proxy_host"; port="$proxy_port"; ssh_ready=1
          echo "[pangram-run] connected via proxy SSH root@${host}:${port}"
          break
        fi
      fi
      sleep 10
    done

    if [ "$ssh_ready" -eq 1 ]; then
      echo "[pangram-run] probing live S3 & HuggingFace download speed from root@${host}:${port}..."
      probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=12 -o BatchMode=yes "root@${host}" '
        export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
        python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
urls = [
    "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",
    "https://huggingface.co/OATML-Markslab/Tranception_Large/resolve/main/pytorch_model.bin",
]
speeds = []
for u in urls:
    req = urllib.request.Request(u, headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, context=ctx, timeout=12) as r:
        got = len(r.read())
    dt = max(0.05, time.time() - t0)
    speeds.append((got, (got / 1e6) / dt))
ok = all(g >= 16000000 and s >= 3.0 for g, s in speeds)
print(f"PROBE_OK s3={speeds[0][1]:.1f}MB/s hf={speeds[1][1]:.1f}MB/s" if ok else f"PROBE_SLOW {speeds}")
PY
      ' 2>/dev/null || echo "PROBE_ERR")"
      echo "[pangram-run] Throughput probe on offer ${offer_id}: ${probe_ok}"
      if [[ "$probe_ok" == PROBE_OK* ]]; then
        break
      fi
      echo "[pangram-run] instance $INSTANCE_ID failed live throughput gate (${probe_ok}); destroying and picking next offer..." >&2
      ssh_ready=0
    else
      echo "[pangram-run] instance $INSTANCE_ID failed SSH readiness; destroying and retrying next offer..." >&2
    fi
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
    INSTANCE_ID=""
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
  done
  [ "$ssh_ready" -eq 1 ] || { echo "[pangram-run] exhausted all 4 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[pangram-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

stage_pangram_inputs() {
  echo "[pangram-run] staging round2 scripts, v4/v3 manifests, reference TSVs, and FASTAs..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/v4_split ${REMOTE_ROOT}/round2/v3_run5_backup ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_OUT_ROOT} ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6_filtered ${REMOTE_ROOT}/sequences_wave7_filtered ${REMOTE_ROOT}/sequences_wave71_filtered ${REMOTE_ROOT}/sequences_wave72_filtered" || return 1

  local local_aux_sz rem_aux_sz
  local_aux_sz="$(wc -c < "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | tr -d ' ')"
  rem_aux_sz="$($SSH "root@${host}" "{ wc -c < ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta; } 2>/dev/null || echo 0" | tr -d ' \r\n')"
  if [ "${rem_aux_sz:-0}" != "$local_aux_sz" ]; then
    gzip -c "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | \
      $SSH "root@${host}" "gunzip -c > ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp && mv -f ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta" || return 1
  fi

  rsync_retry \
    --include '*.py' \
    --include 'natural_strata_12k.fasta' \
    --include 'w55_holdout_clean_manifest.tsv' \
    --include 'w55_train_leak_exclusions_v3.tsv' \
    --include 'w7_protmamba_ql_keep_manifest.tsv' \
    --include 'w71_zymctrl_ql_keep_manifest.tsv' \
    --include 'aux_v26_strict_exclusions.tsv' \
    --include 'matched_family_pairs_v3_w71.tsv' \
    --include 'natural_matched_family_v3_w71.fasta' \
    --include 'oof_predictions_v2_7.tsv' \
    --include 'wave55_stress_predictions_v2_7.tsv' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || return 1

  rsync_retry \
    --include 'oof_predictions_v3.tsv' \
    --include 'wave55_stress_predictions_v3.tsv' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/v3_run5_backup/" "root@${host}:${REMOTE_ROOT}/round2/v3_run5_backup/" || return 1

  rsync_retry \
    --include 'pg2_fulldist.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || return 1

  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" || return 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/" || return 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/" || return 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" || return 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave55_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" || return 1

  tar -C "$LOCAL_WAVE6_DIR" -czf - . | $SSH "root@${host}" "tar -C ${REMOTE_ROOT}/sequences_wave6_filtered -xzf -" || return 1
  tar -C "$LOCAL_WAVE7_DIR" -czf - . | $SSH "root@${host}" "tar -C ${REMOTE_ROOT}/sequences_wave7_filtered -xzf -" || return 1
  tar -C "$LOCAL_WAVE71_DIR" -czf - . | $SSH "root@${host}" "tar -C ${REMOTE_ROOT}/sequences_wave71_filtered -xzf -" || return 1

  if [ -d "${V4_SPLIT_DIR}" ]; then
    rsync_retry \
      --include 'v4_sequences.tsv' \
      --include 'v4_matched_pairs.tsv' \
      --include 'v4_viral_exclusions.tsv' \
      --include 'v4_split_metadata.json' \
      --include 'v4_split_loader.py' \
      --exclude '*' \
      "${V4_SPLIT_DIR}/" "root@${host}:${REMOTE_ROOT}/round2/v4_split/" || return 1
  fi
  if [ -f "${PROJECT_DIR}/sequences_wave72_filtered/w72_matched_pairs.tsv" ]; then
    rsync_retry \
      --include 'w72_matched_pairs.tsv' \
      --exclude '*' \
      "${PROJECT_DIR}/sequences_wave72_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave72_filtered/" || return 1
  fi

  rsync_retry "./pangram_lora_remote.sh" "root@${host}:${REMOTE_ROOT}/pangram_lora_remote.sh" || return 1
  return 0
}

if [ "$ATTACH_MODE" -eq 0 ]; then
  stage_pangram_inputs || exit 1
  printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.pangram_extra_args" || exit 1
  echo "[pangram-run] launching detached pangram_lora_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
  $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/pangram_lora_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/pangram_lora_remote.sh </dev/null >${REMOTE_ROOT}/pangram_lora_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/pangram_lora_remote.pid" || exit 1
else
  attach_state="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/pangram_lora.done ]; then echo "DONE";
    elif [ -f /root/plm_gen/pangram_lora_remote.pid ] && kill -0 "$(cat /root/plm_gen/pangram_lora_remote.pid)" 2>/dev/null; then echo "RUNNING";
    else echo "IDLE"; fi
  ' | tr -d ' \r\n')"
  echo "[pangram-run] --attach remote state=${attach_state}"
  if [ "$attach_state" = "IDLE" ]; then
    stage_pangram_inputs || exit 1
    printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.pangram_extra_args" || exit 1
    $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/pangram_lora_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/pangram_lora_remote.sh </dev/null >${REMOTE_ROOT}/pangram_lora_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/pangram_lora_remote.pid" || exit 1
  fi
fi

ssh_fail_streak=0
while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/pangram_lora.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/pangram_lora.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/pangram_lora.failed)";
    elif [ -f /root/plm_gen/pangram_lora_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/pangram_lora_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 4 /root/plm_gen/pangram_lora_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[pangram-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[pangram-run] ERROR: 25 consecutive SSH failures; aborting and tearing down." >&2
      exit 1
    fi
    sleep 45
    continue
  fi
  ssh_fail_streak=0

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[pangram-run] Remote Pangram Attention-LoRA shootout completed! Pulling final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[pangram-run] ERROR: Remote shootout failed ($st_head). Pulling logs before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/pangram_lora_remote.log" "${LOCAL_OUT_ROOT}/pangram_lora_remote.log" || true
    rsync_retry "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/pangram_lora_remote.log" "${LOCAL_OUT_ROOT}/pangram_lora_remote.log" || true
rsync_retry "root@${host}:${REMOTE_OUT_ROOT}/" "${LOCAL_OUT_ROOT}/" || pull_ok=0

for req_file in \
  "${LOCAL_OUT_ROOT}/shootout_report.txt" \
  "${LOCAL_OUT_ROOT}/shootout_summary.json" \
  "${LOCAL_OUT_ROOT}/oof_predictions_pangram_f0.tsv" \
  "${LOCAL_OUT_ROOT}/wave55_predictions_pangram_f0.tsv" \
  "${LOCAL_OUT_ROOT}/esm2_650m/results_fold0.pt" \
  "${LOCAL_OUT_ROOT}/tranception_large/results_fold0.pt"; do
  if [ ! -s "$req_file" ]; then
    echo "[pangram-run] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[pangram-run] Pulled Pangram Attention-LoRA shootout artifacts verified:"
ls -lh \
  "${LOCAL_OUT_ROOT}/shootout_report.txt" \
  "${LOCAL_OUT_ROOT}/shootout_summary.json" \
  "${LOCAL_OUT_ROOT}/oof_predictions_pangram_f0.tsv" \
  "${LOCAL_OUT_ROOT}/wave55_predictions_pangram_f0.tsv" \
  "${LOCAL_OUT_ROOT}/esm2_650m/results_fold0.pt" \
  "${LOCAL_OUT_ROOT}/tranception_large/results_fold0.pt"
echo "[pangram-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
