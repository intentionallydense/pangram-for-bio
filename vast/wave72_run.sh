#!/usr/bin/env bash
# vast/wave72_run.sh — End-to-end Vast.ai runner for Wave 7.2 Targeted Generation
# (Post2021_Temporal + Excised_Domains matched mirrors, ZymCTRL short-tail top-up,
# and DPLM-2 unconditional diversity backfill across 13 cells / 24 shards).
#
# Run directly (requires explicit user approval for with-secret vastai_api_key):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave72_run.sh
# Low-stakes 1-GPU canary pass (all 13 cells in isolated canary dirs):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave72_run.sh --canary
# Re-attach to an in-flight instance:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave72_run.sh --attach INSTANCE_ID HOST PORT
set -uo pipefail
cd "$(dirname "$0")"
source ./wave72_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave72_run.sh [--canary]" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

CANARY_MODE="${W72_CANARY:-0}"
RUN_LIMIT=0
EXPLICIT_LIMIT=0
ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --canary)
      CANARY_MODE=1
      shift
      ;;
    --limit)
      RUN_LIMIT="${2:?--limit requires an integer}"
      EXPLICIT_LIMIT=1
      shift 2
      ;;
    --attach)
      ATTACH_MODE=1
      ATTACH_INSTANCE_ID="${2:?--attach requires INSTANCE_ID HOST PORT}"
      ATTACH_HOST="${3:?--attach requires INSTANCE_ID HOST PORT}"
      ATTACH_PORT="${4:?--attach requires INSTANCE_ID HOST PORT}"
      shift 4
      ;;
    *)
      echo "[wave72-run] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$CANARY_MODE" -eq 1 ]; then
  [ "$EXPLICIT_LIMIT" -eq 1 ] || RUN_LIMIT="${W72_CANARY_LIMIT:-12}"
  VAST_MAX_DPH="${VAST_CANARY_MAX_DPH:-0.65}"
  VAST_MIN_CPU_RAM="32"
  VAST_DEADLINE_MIN="${VAST_CANARY_DEADLINE_MIN:-120}"
  LOCAL_RAW_DIR="${PROJECT_DIR}/sequences_wave72_canary"
  LOCAL_FILT_DIR="${PROJECT_DIR}/sequences_wave72_canary_filtered"
  REMOTE_RAW_DIR="${REMOTE_ROOT}/sequences_wave72_canary"
  REMOTE_FILT_DIR="${REMOTE_ROOT}/sequences_wave72_canary_filtered"
  RUNNER_LOG_FILE="${PROJECT_DIR}/round2/vast_w72_canary_runner.log"
  RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_w72_canary_runner.status"
  RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_w72_canary_runner.pid"
  LOCAL_GPU_LOG="${PROJECT_DIR}/round2/wave72_canary_gpu.log"
else
  [ "$EXPLICIT_LIMIT" -eq 1 ] || RUN_LIMIT="${W72_LIMIT:-0}"
  LOCAL_RAW_DIR="${PROJECT_DIR}/sequences_wave72"
  LOCAL_FILT_DIR="${PROJECT_DIR}/sequences_wave72_filtered"
  REMOTE_RAW_DIR="${REMOTE_ROOT}/sequences_wave72"
  REMOTE_FILT_DIR="${REMOTE_ROOT}/sequences_wave72_filtered"
  RUNNER_LOG_FILE="${PROJECT_DIR}/round2/vast_w72_runner.log"
  RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_w72_runner.status"
  RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_w72_runner.pid"
  LOCAL_GPU_LOG="${PROJECT_DIR}/round2/wave72_gpu.log"
fi

# Pre-flight local input validation BEFORE renting a GPU
for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/.natural_build/viral_ref_sprot_clean.fasta" \
  "${PROJECT_DIR}/round2/inputs_cache/manifest.json" \
  "${PROJECT_DIR}/round2/inputs_cache/protmamba_pytorch_model.bin" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/afdb_ready_w71.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/esmfold_candidates_w71.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/w72_afdb_pdbs.tar.gz" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/w72_target_nats.fasta" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/w72_v4_active_comps.fasta.gz" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/zymctrl_base_ecs_w72.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/zymctrl_fulldist_ecs_w72.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave72/v42_nat_ql_pmf.json" \
  "${PROJECT_DIR}/round2/esmfold_and_allocate_w71.py" \
  "${PROJECT_DIR}/round2/gen_matched_nat_w7.py" \
  "${PROJECT_DIR}/round2/gen_ar_models.py" \
  "${PROJECT_DIR}/round2/gen_diffusion_models.py" \
  "${PROJECT_DIR}/round2/run_wave72_all.sh" \
  "${PROJECT_DIR}/round2/identity_filter.py" \
  "${PROJECT_DIR}/round2/filter_identity.py"; do
  if [ ! -e "$_req" ]; then
    echo "[wave72-run] ERROR: Missing required local file $_req (run build_wave72_inputs.py first); aborting." >&2
    exit 2
  fi
done

echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[wave72-run] pid=$$ canary=${CANARY_MODE} limit=${RUN_LIMIT} attach=${ATTACH_MODE} logging to ${RUNNER_LOG_FILE}"
[ "$ATTACH_MODE" -eq 0 ] && : > "${RUNNER_LOG_FILE}"
exec >> "${RUNNER_LOG_FILE}" 2>&1

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[wave72-run] CRITICAL: Remote completed Wave 7.2, but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m manual pull grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./wave72_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${PROJECT_DIR}/round2/vast_w72_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[wave72-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./wave72_teardown.sh || echo "[wave72-run] WARNING: wave72_teardown reported an issue" >&2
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
  echo "[wave72-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./wave72_teardown.sh
) &
WD_PID=$!
echo "[wave72-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[wave72-run] re-attached to running instance $INSTANCE_ID at root@${host}:${port}"
else
  if [ "$CANARY_MODE" -eq 1 ]; then
    gpu_filter="num_gpus<=2"
  else
    gpu_filter="${VAST_PROD_GPU_QUERY:-num_gpus=4 gpu_name=RTX_4090}"
  fi
  query="rentable=true ${gpu_filter} gpu_ram>=23.5 cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

  SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102,63605503,63605501,62275637,36865577,62537741,64021968,63731113}"
  host=""; port=""; ssh_ready=0
  for prov_try in 1 2 3 4 5 6 7 8; do
    echo "[wave72-run] searching offers (attempt ${prov_try}/8): $query"
    offers="$(vastai_json search offers "$query" -o 'dph' --limit 200)" || { echo "[wave72-run] offer search failed"; exit 1; }

    read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" CANARY_MODE="$CANARY_MODE" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
canary = os.environ.get("CANARY_MODE", "0") == "1"
try: d = json.load(sys.stdin)
except Exception: d = []
bad = (
    "CMP", "Quadro", "RTX 8000", "Q RTX", "Tesla V100", "V100", "P100", "P40", "T4", "Titan",
    "RTX 2080", "RTX_2080", "GTX", "4080", "4070", "4060",
    "5090", "5080", "5070", "B200", "B100", "B300", "GB200", "PRO 6000", "PRO_6000", "PRO 5000", "PRO_5000", "Blackwell",
    "H100", "H200",
)
slow_geo = (", CN", ", HK", ", TW", ", VN", "China", "Hong Kong")
fast_arch = ("4090", "L40", "6000 Ada", "6000_Ada", "5880", "A100")
cands_4090, cands_pref, cands_alt = [], [], []
for o in d:
    oid = str(o.get("id") or "")
    if not oid or oid in skip: continue
    gname = str(o.get("gpu_name", ""))
    geo = str(o.get("geolocation", ""))
    if any(b in gname for b in bad) or any(sg in geo for sg in slow_geo): continue
    cc_raw = o.get("compute_cap")
    if cc_raw is not None:
        try:
            cc_f = float(cc_raw)
            cc_val = int(round(cc_f * 100)) if cc_f < 20 else int(round(cc_f))
            if not (800 <= cc_val <= 890): continue
        except Exception: pass
    ngpu = int(o.get("num_gpus") or 1)
    gram_mb = float(o.get("gpu_ram") or 0.0)
    gram_gb = gram_mb / 1024.0 if gram_mb > 200 else gram_mb
    if "4090" in gname and gram_gb > 30.0: continue
    if gram_gb < 23.5: continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    mem_bw = float(o.get("gpu_mem_bw") or 900.0)
    inet = float(o.get("inet_down") or 500.0)
    eff_workers = min(8, ngpu * (2 if gram_gb >= 44.0 else 1))
    arch_bonus = 1.25 if any(fa in gname for fa in fast_arch) else 1.0
    inet_bonus = 1.15 if inet >= 900 else 1.0
    geo_bonus = 1.35 if any(na in geo for na in (", US", ", CA", "United States", "Canada")) else 1.0
    if canary:
        bw_perf = (min(2, ngpu) * mem_bw / 10.0) * 0.6 + dlperf * 0.4
        score = (bw_perf * arch_bonus * inet_bonus * geo_bonus) / max(dph, 0.15)
        (cands_pref if ngpu <= 2 else cands_alt).append((score, o))
    else:
        if eff_workers < 3: continue
        w_bonus = 1.35 if ngpu >= 4 else 1.0
        bw_perf = (ngpu * mem_bw / 10.0) * 0.7 + dlperf * 0.3
        score = (bw_perf * w_bonus * arch_bonus * inet_bonus * geo_bonus) / max(dph, 0.20)
        if ngpu == 4 and "4090" in gname: cands_4090.append((score, o))
        elif ngpu >= 4 and mem_bw >= 550.0: cands_pref.append((score, o))
        else: cands_alt.append((score, o))
cands = cands_4090 or cands_pref or cands_alt
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')

    if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
      echo "[wave72-run] no matching Ampere/Ada GPU offer under \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
      echo "[wave72-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    echo "[wave72-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

    onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-wave72 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
      echo "[wave72-run] create on offer $offer_id failed; skipping offer." >&2
      SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
      continue
    fi
    echo "[wave72-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

    echo "[wave72-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
print(pub_ip); print(dir_port); print(d.get("ssh_host") or ""); print(d.get("ssh_port") or "")
')
      st="${conn[0]:-}"
      pub_ip="${conn[1]:-}"; dir_port="${conn[2]:-}"
      proxy_host="${conn[3]:-}"; proxy_port="${conn[4]:-}"
      if [ "$st" = "running" ]; then
        if [ -n "$pub_ip" ] && [ -n "$dir_port" ] && \
           timeout --signal=KILL 12 ssh -i "$SSH_KEY" -p "$dir_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 -o ServerAliveInterval=4 -o ServerAliveCountMax=2 -o BatchMode=yes "root@${pub_ip}" "true" 2>/dev/null; then
          host="$pub_ip"; port="$dir_port"; ssh_ready=1
          echo "[wave72-run] connected via direct SSH root@${host}:${port}"
          break
        fi
        if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
           timeout --signal=KILL 12 ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o ServerAliveInterval=4 -o ServerAliveCountMax=2 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
          host="$proxy_host"; port="$proxy_port"; ssh_ready=1
          echo "[wave72-run] connected via proxy SSH root@${host}:${port}"
          break
        fi
      fi
      sleep 10
    done

    if [ "$ssh_ready" -eq 1 ]; then
      echo "[wave72-run] probing live download speed (fair-esm + HuggingFace CDN) from root@${host}:${port}..."
      probe_ok="$(timeout --signal=KILL 40 ssh -i "$SSH_KEY" -p "$port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o BatchMode=yes "root@${host}" '
        export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
        python3 - << "PY"
import ssl, time, urllib.request
ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
probes = [
    ("fbae", "https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt", 4.0),
    ("hf", "https://huggingface.co/facebook/esmfold_v1/resolve/main/pytorch_model.bin", 15.0),
]
parts = []
ok = True
for name, url, min_mb_s in probes:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-16777215", "User-Agent": "curl/8.5.0"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=12) as r:
            got = len(r.read())
        dt = max(0.05, time.time() - t0)
        mb_s = (got / 1e6) / dt
        parts.append(f"{name}={mb_s:.1f}MB/s")
        if got < 16000000 or mb_s < min_mb_s:
            ok = False
    except Exception as exc:
        parts.append(f"{name}=ERR({type(exc).__name__})")
        ok = False
print(("PROBE_OK " if ok else "PROBE_SLOW ") + " ".join(parts))
PY
      ' 2>/dev/null || echo "PROBE_ERR")"
      echo "[wave72-run] download probe result on offer ${offer_id}: ${probe_ok}"
      if [[ "$probe_ok" == PROBE_OK* ]]; then
        break
      fi
      ssh_ready=0
    fi
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
    INSTANCE_ID=""
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
  done
  [ "$ssh_ready" -eq 1 ] || { echo "[wave72-run] exhausted all 6 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    sleep 8
  done
  return 1
}

if [ "$ATTACH_MODE" -eq 0 ]; then
  echo "[wave72-run] pushing round2 scripts, natural/viral refs, inputs_cache/wave72/, and Waves 1-7.1 FASTAs..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/.natural_build ${REMOTE_ROOT}/inputs_round2/wave72 ${REMOTE_ROOT}/repos ${REMOTE_ROOT}/sequences ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6_filtered ${REMOTE_ROOT}/sequences_wave7_filtered ${REMOTE_ROOT}/sequences_wave71_filtered ${REMOTE_RAW_DIR} ${REMOTE_FILT_DIR}" || exit 1

  rsync_retry \
    --include '*.py' \
    --include '*.sh' \
    --include 'natural_strata_12k.fasta' \
    --include 'natural_aux_hardmine_v26.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1

  rsync_retry \
    "${PROJECT_DIR}/round2/.natural_build/viral_ref_sprot_clean.fasta" \
    "root@${host}:${REMOTE_ROOT}/round2/.natural_build/viral_ref_sprot_clean.fasta" || exit 1

  rsync_retry \
    --include 'manifest.json' \
    --include 'protmamba_pytorch_model.bin' \
    --include 'sprot_all_with_viral_ref.fasta' \
    --include 'sprot_nonviral_50_500.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/inputs_cache/" "root@${host}:${REMOTE_ROOT}/inputs_round2/" || exit 1

  rsync_retry \
    --exclude 'pdbs/' \
    --exclude '.afdb_*' \
    "${PROJECT_DIR}/round2/inputs_cache/wave72/" "root@${host}:${REMOTE_ROOT}/inputs_round2/wave72/" || exit 1

  if [ -d "${PROJECT_DIR}/round2/repos_cache/dplm" ]; then
    rsync_retry --exclude '__pycache__' --exclude '.git' \
      "${PROJECT_DIR}/round2/repos_cache/dplm/" "root@${host}:${REMOTE_ROOT}/repos/dplm/" || exit 1
  fi

  for _seq_dir in sequences sequences_round2 sequences_wave3 sequences_wave4_filtered sequences_wave5_filtered sequences_wave55_filtered sequences_wave6_filtered sequences_wave7_filtered sequences_wave71_filtered; do
    if [ -d "${PROJECT_DIR}/${_seq_dir}" ]; then
      rsync_retry --exclude '.emb_cache/' --include '*.fasta' --exclude '*' \
        "${PROJECT_DIR}/${_seq_dir}/" "root@${host}:${REMOTE_ROOT}/${_seq_dir}/" || exit 1
    fi
  done

  if [ "$CANARY_MODE" -eq 0 ] && [ -d "${LOCAL_RAW_DIR}" ] && [ -n "$(ls -A "${LOCAL_RAW_DIR}" 2>/dev/null || true)" ]; then
    rsync_retry --exclude '.combined_nat_ref.fa' --exclude '.queue/' --exclude '.stage_near_nat90/' \
      "${LOCAL_RAW_DIR}/" "root@${host}:${REMOTE_RAW_DIR}/" || exit 1
  fi

  rsync_retry "./wave72_remote.sh" "root@${host}:${REMOTE_ROOT}/wave72_remote.sh" || exit 1

  echo "[wave72-run] launching detached wave72_remote.sh (canary=${CANARY_MODE}, limit=${RUN_LIMIT}) on root@${host}:${port} at $(date -u +%FT%TZ)..."
  $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/wave72_remote.sh || exit 1; nohup setsid env W72_CANARY=${CANARY_MODE} W72_LIMIT=${RUN_LIMIT} bash ${REMOTE_ROOT}/wave72_remote.sh </dev/null >${REMOTE_ROOT}/wave72_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/wave72_remote.pid" || exit 1
fi

ssh_fail_streak=0
mkdir -p "${LOCAL_RAW_DIR}" "${LOCAL_FILT_DIR}"

while true; do
  if [ "$CANARY_MODE" -eq 1 ]; then sleep 30; else sleep 90; fi
  status_line="$(timeout --signal=KILL 45 $SSH -n "root@${host}" "
    if [ -f /root/plm_gen/wave72.done ]; then echo 'STATE=DONE';
    elif [ -f /root/plm_gen/wave72.failed ]; then echo \"STATE=FAILED:\$(cat /root/plm_gen/wave72.failed)\";
    elif [ -f /root/plm_gen/wave72_remote.pid ] && ! kill -0 \"\$(cat /root/plm_gen/wave72_remote.pid)\" 2>/dev/null; then echo 'STATE=FAILED:REMOTE_PID_DEAD';
    else echo 'STATE=RUNNING'; fi
    n_ef=\$(ls -1 /root/plm_gen/inputs_round2/wave72/pdbs_esmfold/*.pdb 2>/dev/null | wc -l)
    n_ck=\$(cat ${REMOTE_RAW_DIR}/*.ckpt.tsv 2>/dev/null | awk '!/^aux_id/{c++} END{print c+0}')
    n_fa=\$(grep -h '^>' ${REMOTE_RAW_DIR}/w72_*.fasta 2>/dev/null | wc -l)
    echo \"ESMFOLD_PDBS=\$n_ef CKPT_SEQS=\$n_ck RAW_FA_SEQS=\$n_fa\"
    tail -n 3 /root/plm_gen/wave72_remote.log 2>/dev/null || true
    tail -n 1 ${REMOTE_RAW_DIR}/logs/_worker_*.log 2>/dev/null | grep -v '^==>' | tail -n 3 || true
  " 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[wave72-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-260)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    [ "$ssh_fail_streak" -ge 20 ] && { echo "[wave72-run] ERROR: 20 consecutive SSH failures" >&2; exit 1; }
    continue
  fi
  ssh_fail_streak=0

  rsync -az --exclude '.combined_nat_ref.fa' --exclude '.queue/' --exclude '.stage_near_nat90/' -e "$RSH" \
    "root@${host}:${REMOTE_RAW_DIR}/" "${LOCAL_RAW_DIR}/" 2>/dev/null || true

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[wave72-run] Remote Wave 7.2 pipeline completed! Pulling final filtered FASTAs, pairs TSV & logs..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[wave72-run] ERROR: Remote Wave 7.2 failed ($st_head). Pulling logs & checkpoints..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/wave72_remote.log" "${LOCAL_GPU_LOG}" || true
    rsync_retry --exclude '.combined_nat_ref.fa' --exclude '.queue/' --exclude '.stage_near_nat90/' \
      "root@${host}:${REMOTE_RAW_DIR}/" "${LOCAL_RAW_DIR}/" || true
    rsync_retry "root@${host}:${REMOTE_FILT_DIR}/" "${LOCAL_FILT_DIR}/" || true
    exit 1
  fi
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/wave72_remote.log" "${LOCAL_GPU_LOG}" || true
rsync_retry --delete --exclude '.combined_nat_ref.fa' --exclude '.queue/' --exclude '.stage_near_nat90/' \
  "root@${host}:${REMOTE_RAW_DIR}/" "${LOCAL_RAW_DIR}/" || pull_ok=0
rsync_retry --delete \
  "root@${host}:${REMOTE_FILT_DIR}/" "${LOCAL_FILT_DIR}/" || pull_ok=0

if [ "$CANARY_MODE" -eq 0 ]; then
  rsync -az -e "$RSH" \
    --include '.esmfold_qc_cache_w72.json' \
    --include 'w71_struct_allocation_summary.txt' \
    --include 'struct_*_w71_*.json' \
    --exclude '*' \
    "root@${host}:${REMOTE_ROOT}/inputs_round2/wave72/" "${LOCAL_FILT_DIR}/" 2>/dev/null || true
fi

if [ ! -f "${LOCAL_FILT_DIR}/_ALL_DONE" ] || [ ! -s "${LOCAL_FILT_DIR}/w72_matched_pairs.tsv" ]; then
  pull_ok=0
fi

if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[wave72-run] Pulled Wave 7.2 filtered artifacts verified:"
cat "${LOCAL_FILT_DIR}/wave72_filter_summary.txt" || true
ls -lh "${LOCAL_FILT_DIR}/"w72_*.fasta "${LOCAL_FILT_DIR}/w72_matched_pairs.tsv"
echo "[wave72-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
