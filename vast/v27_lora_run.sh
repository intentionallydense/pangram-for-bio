#!/usr/bin/env bash
# vast/v27_lora_run.sh — End-to-end Vast.ai runner for PerTokenDetector v2.7:
#   - Clean 152d (L24+L33) / 186d (L12+L24+L33) vector head (0 x_global) + OOB-anchored tau_nat
#   - Deduplicated <25%-ID OOB validation + smooth cb_pAUC@2% selection + all-epoch WiSE-FT
#   - Rebalanced hard-cell caps + bidirectional W5.5 hold-out hygiene + 3-seed Stage-A ensemble
#   - Syncs v2.4, v2.5, AND v2.6 reference TSVs + clean W5.5 manifests for side-by-side comparison
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_lora_run.sh
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_lora_run.sh --stage-a-pilot
set -uo pipefail
cd "$(dirname "$0")"
source ./v27_lora_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/v27_lora_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
ALL_FOLDS_FLAG=0
STAGE_A_PILOT_FLAG=0
STAGE_A_MF_FLAG=0
ALLOW_NO_WAVE6=0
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
    --allow-no-wave6)
      ALLOW_NO_WAVE6=1
      shift
      ;;
    --stage-a-pilot)
      STAGE_A_PILOT_FLAG=1
      VAST_DEADLINE_MIN="150"
      shift
      ;;
    --stage-a-matched-family)
      STAGE_A_MF_FLAG=1
      VAST_DEADLINE_MIN="150"
      shift
      ;;
    --all-folds)
      ALL_FOLDS_FLAG=1
      VAST_DEADLINE_MIN="480"
      shift
      ;;
    *)
      FILTERED_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "$STAGE_A_MF_FLAG" -eq 1 ]; then
  EXTRA_TRAIN_ARGS="--stage-a-only --use-l12 --legacy-scalar-mode logit2 --matched-family-pairs-tsv ${REMOTE_ROOT}/round2/matched_family_pairs_v27.tsv --matched-family-nat-fasta ${REMOTE_ROOT}/round2/natural_matched_family_v27.fasta --matched-family-drop-colliding-syn --folds 0,1 --skip-final-prod"
  if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
    EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS} ${FILTERED_ARGS[*]}"
  fi
elif [ "$STAGE_A_PILOT_FLAG" -eq 1 ]; then
  EXTRA_TRAIN_ARGS="--stage-a-only --ablate-l12 --folds 0,1 --skip-final-prod"
  if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
    EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS} ${FILTERED_ARGS[*]}"
  fi
elif [ "$ALL_FOLDS_FLAG" -eq 1 ]; then
  EXTRA_TRAIN_ARGS="--use-l12 --lora-r 16 --lora-start-layer 12 --proj-adapter-r 8 --proj-adapter-lr 1.2e-4 --skip-loao"
  if [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
    EXTRA_TRAIN_ARGS="${EXTRA_TRAIN_ARGS} ${FILTERED_ARGS[*]}"
  fi
elif [ "${#FILTERED_ARGS[@]}" -gt 0 ]; then
  EXTRA_TRAIN_ARGS="${FILTERED_ARGS[*]}"
else
  EXTRA_TRAIN_ARGS="${VAST_DEFAULT_TRAIN_ARGS}"
fi

EXPECTED_W6_CELLS=(
  w6_dplm_650m_base
  w6_evo_640m_qlfix
  w6_evo_38m_base
  w6_progen2_xlarge_base
  w6_dplm_150m_base
  w6_poet2_homolog
  w6_dayhoff_3b_homolog
  w6_protmamba_qlfix
  w6_poet2_struct
  w6_poet2_fulldist
  w6_EvoDiff
  w6_pg2_fulldist_clean
  w6_dayhoff_170m_fulldist
)

LOCAL_WAVE6_DIR=""
if [ -f "${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/sequences_wave6_filtered"
elif [ -f "${PROJECT_DIR}/round2/sequences_wave6_filtered/_ALL_DONE" ]; then
  LOCAL_WAVE6_DIR="${PROJECT_DIR}/round2/sequences_wave6_filtered"
fi

if [ -n "$LOCAL_WAVE6_DIR" ]; then
  for _w6c in "${EXPECTED_W6_CELLS[@]}"; do
    _w6f="${LOCAL_WAVE6_DIR}/${_w6c}.fasta"
    _w6n="$(grep -c '^>' "$_w6f" 2>/dev/null || true)"
    if [ ! -s "$_w6f" ] || [ "${_w6n:-0}" -lt 50 ]; then
      echo "[v27-run] ERROR: Incomplete Wave-6 FASTA $_w6f (${_w6n:-0} seqs < 50); aborting before renting GPU." >&2
      exit 2
    fi
  done
elif [ "$ALLOW_NO_WAVE6" -ne 1 ]; then
  echo "[v27-run] ERROR: Missing completed Wave-6 directory (${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE)." >&2
  exit 2
fi

for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_pool.fasta" \
  "${PROJECT_DIR}/round2/sequences_pilot/pg2_fulldist.fasta" \
  "${PROJECT_DIR}/round2/w55_holdout_clean_manifest.tsv" \
  "${PROJECT_DIR}/round2/w55_train_leak_exclusions.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_4.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_4.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_5.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_5.tsv" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_6.tsv" \
  "${PROJECT_DIR}/round2/detector_head_v2_7.py" \
  "${PROJECT_DIR}/round2/l12_cache_v2_7.py" \
  "${PROJECT_DIR}/round2/build_clean_w55_holdout_manifest.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_6.py" \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_7.py" \
  "${PROJECT_DIR}/round2/test_v27_detector_head.py" \
  "${PROJECT_DIR}/round2/test_v27_lora_pipeline.py"; do
  if [ ! -s "$_req" ]; then
    echo "[v27-run] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done
for _wfa in "${PROJECT_DIR}/sequences_wave55_filtered/"w55_*.fasta; do
  if [ ! -s "$_wfa" ]; then
    echo "[v27-run] ERROR: Missing Wave-5.5 filtered FASTAs in ${PROJECT_DIR}/sequences_wave55_filtered/; aborting." >&2
    exit 2
  fi
done

RUNNER_LOG_FILE="${PROJECT_DIR}/round2/vast_v27_runner.log"
RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_v27_runner.status"
RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_v27_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[v27-run] pid=$$ mode_args='${EXTRA_TRAIN_ARGS}' wave6='${LOCAL_WAVE6_DIR:-none}' logging to ${RUNNER_LOG_FILE}"
[ "$ATTACH_MODE" -eq 0 ] && : > "${RUNNER_LOG_FILE}"
exec >> "${RUNNER_LOG_FILE}" 2>&1

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[v27-run] CRITICAL: Remote completed v2.7 but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./v27_lora_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${PROJECT_DIR}/round2/vast_v27_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[v27-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./v27_lora_teardown.sh || echo "[v27-run] WARNING: v27_lora_teardown reported an issue" >&2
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
  echo "[v27-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./v27_lora_teardown.sh
) &
WD_PID=$!
echo "[v27-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL}, args='${EXTRA_TRAIN_ARGS}')"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[v27-run] attached to instance $INSTANCE_ID at root@${host}:${port} at $(date -u +%FT%TZ)"
else
  query="rentable=true num_gpus>=2 gpu_ram>=${VAST_MIN_GPU_RAM:-38} cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

  SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102}"
  host=""; port=""; ssh_ready=0
  for prov_try in 1 2 3 4; do
    echo "[v27-run] searching offers (attempt ${prov_try}/4): $query"
    offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[v27-run] offer search failed"; exit 1; }

    read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" ALL_FOLDS_FLAG="$ALL_FOLDS_FLAG" GPU_FILTER="${VAST_GPU_NAME_FILTER:-}" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
all_folds = os.environ.get("ALL_FOLDS_FLAG") == "1"
gpu_filter = os.environ.get("GPU_FILTER", "").strip().lower()
try: d = json.load(sys.stdin)
except Exception: d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("4090", "L40", "6000 Ada", "6000_Ada", "5880", "A100", "H100")
cands_pref = []
cands_fallback = []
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
    if "4090" in gname and gram_gb > 30.0:
        continue
    if not (ngpu >= 2 and gram_gb >= 23.5):
        continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    inet = float(o.get("inet_down") or 500.0)
    topo_bonus = (1.35 if ngpu >= 4 else 1.0) if all_folds else (1.10 if ngpu == 2 else 1.0)
    vram_bonus = 1.10 if gram_gb >= 38.0 else 1.0
    arch_bonus = 1.25 if any(fa in gname for fa in fast_arch) else 1.0
    inet_bonus = 1.10 if inet >= 1000 else 1.0
    score = (dlperf * topo_bonus * vram_bonus * arch_bonus * inet_bonus) / max(dph, 0.25)
    if gpu_filter and gpu_filter in gname.lower() and (all_folds or ngpu == 2):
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
      echo "[v27-run] no matching >=2x24GB GPU offer under \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
      echo "[v27-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    echo "[v27-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

    onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-v27-lora dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
      echo "[v27-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
      SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
      continue
    fi
    echo "[v27-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

    echo "[v27-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
          echo "[v27-run] connected via direct SSH root@${host}:${port}"
          break
        fi
        if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
           ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
          host="$proxy_host"; port="$proxy_port"; ssh_ready=1
          echo "[v27-run] connected via proxy SSH root@${host}:${port}"
          break
        fi
      fi
      sleep 10
    done

    if [ "$ssh_ready" -eq 1 ]; then
      echo "[v27-run] probing live S3 download speed from root@${host}:${port}..."
      probe_ok="$(ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o BatchMode=yes "root@${host}" '
        export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
        python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
req = urllib.request.Request(
    "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt",
    headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"},
)
t0 = time.time()
with urllib.request.urlopen(req, context=ctx, timeout=10) as r:
    got = len(r.read())
dt = max(0.05, time.time() - t0)
mb_s = (got / 1e6) / dt
print(f"PROBE_OK {mb_s:.1f}MB/s" if (got >= 16000000 and mb_s >= 3.0) else f"PROBE_SLOW {mb_s:.2f}MB/s")
PY
      ' 2>/dev/null || echo "PROBE_ERR")"
      echo "[v27-run] S3 probe result on offer ${offer_id}: ${probe_ok}"
      if [[ "$probe_ok" == PROBE_OK* ]]; then
        break
      fi
      echo "[v27-run] instance $INSTANCE_ID (offer $offer_id) failed live S3 throughput gate (${probe_ok}); destroying and picking next offer..." >&2
      ssh_ready=0
    else
      echo "[v27-run] instance $INSTANCE_ID (offer $offer_id) failed SSH readiness; destroying and retrying next offer..." >&2
    fi
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
    INSTANCE_ID=""
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
  done
  [ "$ssh_ready" -eq 1 ] || { echo "[v27-run] exhausted all 4 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[v27-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

stage_v27_delta_inputs() {
  local local_aux_sz
  local_aux_sz="$(wc -c < "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | tr -d ' ')"
  echo "[v27-run] staging gzipped natural_aux_hardmine_v26.fasta (${local_aux_sz} bytes raw) + v2.4/v2.5/v2.6 ref TSVs + W5.5 clean manifests..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/sequences_wave6_filtered" || return 1

  local rem_aux_sz
  rem_aux_sz="$($SSH "root@${host}" "{ wc -c < ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta; } 2>/dev/null || echo 0" | tr -d ' \r\n')"
  if [ "${rem_aux_sz:-0}" != "$local_aux_sz" ]; then
    gzip -c "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" | \
      $SSH "root@${host}" "gunzip -c > ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp && mv -f ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta.tmp ${REMOTE_ROOT}/round2/natural_aux_hardmine_v26.fasta" || return 1
  else
    echo "[v27-run] remote natural_aux_hardmine_v26.fasta already matches size (${rem_aux_sz} bytes)"
  fi

  rsync_retry \
    --include 'w55_holdout_clean_manifest.tsv' \
    --include 'w55_train_leak_exclusions.tsv' \
    --include 'aux_v26_strict_exclusions.tsv' \
    --include 'matched_family_pairs_v27.tsv' \
    --include 'natural_matched_family_v27.fasta' \
    --include 'oof_predictions_v2_4.tsv' \
    --include 'wave55_stress_predictions_v2_4.tsv' \
    --include 'oof_predictions_v2_5.tsv' \
    --include 'wave55_stress_predictions_v2_5.tsv' \
    --include 'oof_predictions_v2_6.tsv' \
    --include 'wave55_stress_predictions_v2_6.tsv' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || return 1

  if [ -n "$LOCAL_WAVE6_DIR" ]; then
    echo "[v27-run] compressing & uploading Wave-6 FASTAs from ${LOCAL_WAVE6_DIR}..."
    tar -C "$LOCAL_WAVE6_DIR" -czf - . | \
      $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/sequences_wave6_filtered && tar -C ${REMOTE_ROOT}/sequences_wave6_filtered -xzf -" || return 1
  fi
  return 0
}

if [ "$ATTACH_MODE" -eq 0 ]; then
  echo "[v27-run] pushing round2 scripts, sequence FASTAs, and v2.7 delta inputs..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/checkpoints ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6_filtered" || exit 1

  rsync_retry \
    --include '*.py' \
    --include 'natural_strata_12k.fasta' \
    --include 'natural_aux_hardmine_pool.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1

  stage_v27_delta_inputs || exit 1

  rsync_retry \
    --include 'pg2_fulldist.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || exit 1

  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_round2/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" || exit 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave3/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/" || exit 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave4_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave4_filtered/" || exit 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave5_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave5_filtered/" || exit 1
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/sequences_wave55_filtered/" "root@${host}:${REMOTE_ROOT}/sequences_wave55_filtered/" || exit 1
  rsync_retry "./v27_lora_remote.sh" "root@${host}:${REMOTE_ROOT}/v27_lora_remote.sh" || exit 1

  printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.extra_train_args" || exit 1
  echo "[v27-run] launching detached v27_lora_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
  $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/v27_lora_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/v27_lora_remote.sh </dev/null >${REMOTE_ROOT}/v27_lora_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/v27_lora_remote.pid" || exit 1
else
  stage_v27_delta_inputs || exit 1
  attach_state="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/v27_all.done ]; then echo "DONE";
    elif [ -f /root/plm_gen/v27_lora_remote.pid ] && kill -0 "$(cat /root/plm_gen/v27_lora_remote.pid)" 2>/dev/null; then echo "RUNNING";
    else echo "IDLE"; fi
  ' | tr -d ' \r\n')"
  echo "[v27-run] --attach remote state=${attach_state}"
  if [ "$attach_state" = "IDLE" ]; then
    echo "[v27-run] attached instance is IDLE; syncing v2.7 scripts and launching v27_lora_remote.sh..."
    rsync_retry --include '*.py' --exclude '*' "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1
    rsync_retry "./v27_lora_remote.sh" "root@${host}:${REMOTE_ROOT}/v27_lora_remote.sh" || exit 1
    printf '%s\n' "${EXTRA_TRAIN_ARGS}" | $SSH "root@${host}" "cat > ${REMOTE_ROOT}/.extra_train_args" || exit 1
    $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/v27_lora_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/v27_lora_remote.sh </dev/null >${REMOTE_ROOT}/v27_lora_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/v27_lora_remote.pid" || exit 1
  fi
fi

ssh_fail_streak=0
mkdir -p "${PROJECT_DIR}/round2/checkpoints"

while true; do
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/v27_all.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/v27_all.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/v27_all.failed)";
    elif [ -f /root/plm_gen/v27_lora_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/v27_lora_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    tail -n 4 /root/plm_gen/v27_lora_remote.log 2>/dev/null || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[v27-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 25 ]; then
      echo "[v27-run] ERROR: 25 consecutive SSH failures; aborting and tearing down." >&2
      exit 1
    fi
    sleep 45
    continue
  fi
  ssh_fail_streak=0

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[v27-run] Remote v2.7 pipeline completed! Pulling final artifacts..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[v27-run] ERROR: Remote v2.7 pipeline failed ($st_head). Pulling logs before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/v27_lora_remote.log" "${PROJECT_DIR}/round2/train_lora_v2_7_gpu.log" || true
    exit 1
  fi
  sleep 45
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/v27_lora_remote.log" "${PROJECT_DIR}/round2/train_lora_v2_7_gpu.log" || true
rsync_retry \
  --include 'train_lora_detector_v2_7_report.txt' \
  --include 'oof_predictions_v2_7.tsv' \
  --include 'wave55_stress_predictions_v2_7.tsv' \
  --exclude '*' \
  "root@${host}:${REMOTE_ROOT}/round2/" "${PROJECT_DIR}/round2/" || pull_ok=0
rsync_retry \
  --include 'pertoken_detector_v2_7*.pt' \
  --exclude '*' \
  "root@${host}:${REMOTE_ROOT}/round2/checkpoints/" "${PROJECT_DIR}/round2/checkpoints/" || pull_ok=0

for req_file in \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_7_report.txt" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2_7.pt" \
  "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2_7_folds.pt"; do
  if [ ! -s "$req_file" ]; then
    echo "[v27-run] ERROR: Missing or empty required artifact after pull: $req_file" >&2
    pull_ok=0
  fi
done
if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[v27-run] Pulled v2.7 artifacts verified:"
ls -lh \
  "${PROJECT_DIR}/round2/train_lora_detector_v2_7_report.txt" \
  "${PROJECT_DIR}/round2/oof_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/wave55_stress_predictions_v2_7.tsv" \
  "${PROJECT_DIR}/round2/checkpoints/pertoken_detector_v2_7"*.pt
echo "[v27-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
