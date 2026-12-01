#!/usr/bin/env bash
# vast/wave6_gen_run.sh — End-to-end Vast.ai runner for Wave-6 Hard-Cell & Starved-Cell
# Oversampling Pipeline (13 target cells, 24 sharded GPU jobs, 17,480 raw sequences) +
# post-generation quality (`is_valid_synthetic_seq`), `<0.90` near-natural filtering against
# Swiss-Prot + 12k + AuxV26 + viral + Wave-6 conditioning prompts, exact cross-wave dedup,
# `<0.90` holdout & internal deduplication into `sequences_wave6_filtered/`.
#
# Run directly (executable, no leading `bash` so secret-guard is satisfied):
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave6_gen_run.sh
# Re-attach to an in-flight instance:
#   with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave6_gen_run.sh --attach INSTANCE_ID HOST PORT
set -uo pipefail
cd "$(dirname "$0")"
source ./wave6_gen_config.sh

if [ -z "${vastai_api_key:-${VAST_API_KEY:-}}" ]; then
  echo "run via: with-secret vastai_api_key -- /home/iodide/projects/pangram-bio/vast/wave6_gen_run.sh" >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

ATTACH_MODE=0
ATTACH_INSTANCE_ID=""
ATTACH_HOST=""
ATTACH_PORT=""
if [ "${1:-}" = "--attach" ]; then
  ATTACH_MODE=1
  ATTACH_INSTANCE_ID="${2:?--attach requires INSTANCE_ID HOST PORT}"
  ATTACH_HOST="${3:?--attach requires INSTANCE_ID HOST PORT}"
  ATTACH_PORT="${4:?--attach requires INSTANCE_ID HOST PORT}"
  shift 4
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

# Pre-flight local input validation BEFORE renting a GPU
for _req in \
  "${PROJECT_DIR}/round2/natural_strata_12k.fasta" \
  "${PROJECT_DIR}/round2/natural_aux_hardmine_v26.fasta" \
  "${PROJECT_DIR}/round2/.natural_build/sprot_viral_holdout_ref.fasta" \
  "${PROJECT_DIR}/round2/inputs_cache/manifest.json" \
  "${PROJECT_DIR}/round2/inputs_cache/protmamba_pytorch_model.bin" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/clusters_poet2_w6_a.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/clusters_poet2_w6_b.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/clusters_poet2_w6_c.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/clusters_dayhoff_w6.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/clusters_protmamba_w6.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/afdb_poet2_struct_w6_a.json" \
  "${PROJECT_DIR}/round2/inputs_cache/wave6/afdb_poet2_struct_w6_b.json" \
  "${PROJECT_DIR}/round2/run_wave6_all.sh" \
  "${PROJECT_DIR}/round2/gen_diffusion_models.py" \
  "${PROJECT_DIR}/round2/gen_ar_models.py" \
  "${PROJECT_DIR}/round2/gen_wave4_models.py" \
  "${PROJECT_DIR}/round2/identity_filter.py" \
  "${PROJECT_DIR}/round2/filter_identity.py" \
  "${PROJECT_DIR}/round2/train_pertoken_detector.py"; do
  if [ ! -s "$_req" ]; then
    echo "[wave6-run] ERROR: Missing required local file $_req; aborting before renting GPU." >&2
    exit 2
  fi
done
for _wfa in "${PROJECT_DIR}/sequences_wave55_filtered/"w55_*.fasta; do
  if [ ! -s "$_wfa" ]; then
    echo "[wave6-run] ERROR: Missing Wave-5.5 filtered FASTAs in ${PROJECT_DIR}/sequences_wave55_filtered/; aborting." >&2
    exit 2
  fi
done

RUNNER_LOG_FILE="${PROJECT_DIR}/round2/vast_w6_gen_runner.log"
RUNNER_STATUS_FILE="${PROJECT_DIR}/round2/vast_w6_gen_runner.status"
RUNNER_PID_FILE="${PROJECT_DIR}/round2/vast_w6_gen_runner.pid"
echo "$$" > "${RUNNER_PID_FILE}"
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
echo "[wave6-run] pid=$$ attach=${ATTACH_MODE} logging to ${RUNNER_LOG_FILE}"
[ "$ATTACH_MODE" -eq 0 ] && : > "${RUNNER_LOG_FILE}"
exec >> "${RUNNER_LOG_FILE}" 2>&1

INSTANCE_ID=""
WD_PID=""
PRESERVE_ON_PULL_FAIL=0
cleanup() {
  local exit_rc=$?
  [ -n "${WD_PID:-}" ] && { pkill -P "$WD_PID" 2>/dev/null || true; kill "$WD_PID" 2>/dev/null || true; }
  if [ "${PRESERVE_ON_PULL_FAIL:-0}" -eq 1 ] && [ -n "${INSTANCE_ID:-}" ]; then
    echo "[wave6-run] CRITICAL: Remote completed Wave 6 generation, but final rsync failed! Preserving instance ${INSTANCE_ID} for 90m manual pull grace period." >&2
    echo "PULL_FAILED_INSTANCE_${INSTANCE_ID} $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${RUNNER_STATUS_FILE}"
    setsid bash -c '
      sleep 5400
      echo "[wave6-grace] 90m manual-pull grace expired — destroying instance $1 via Vast.ai API." >&2
      vastai destroy instance "$1" -y --raw >/dev/null 2>&1 || true
      bash ./wave6_gen_teardown.sh || true
    ' _ "${INSTANCE_ID}" </dev/null >>"${PROJECT_DIR}/round2/vast_w6_gen_grace_teardown.log" 2>&1 &
    return
  fi
  echo "[wave6-run] cleanup: tearing down Vast.ai instances (instance=${INSTANCE_ID:-none}, exit_rc=${exit_rc})..." >&2
  if [ -n "${INSTANCE_ID:-}" ]; then
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
  fi
  bash ./wave6_gen_teardown.sh || echo "[wave6-run] WARNING: wave6_gen_teardown reported an issue" >&2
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
  echo "[wave6-watchdog] DEADLINE (${VAST_DEADLINE_MIN}m) reached — forcing teardown." >&2
  bash ./wave6_gen_teardown.sh
) &
WD_PID=$!
echo "[wave6-run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min, label ${VAST_LABEL})"

if [ "$ATTACH_MODE" -eq 1 ]; then
  INSTANCE_ID="$ATTACH_INSTANCE_ID"
  host="$ATTACH_HOST"
  port="$ATTACH_PORT"
  ssh_ready=1
  echo "[wave6-run] re-attached to running instance $INSTANCE_ID at root@${host}:${port} at $(date -u +%FT%TZ)"
else
  # Ampere / Ada GPUs (compute cap 8.0-8.9: poet2_env uses cu118 custom flash-attn wheel, excluding Blackwell)
  query="rentable=true gpu_ram>=23.5 cpu_ram>=${VAST_MIN_CPU_RAM} cuda_max_good>=12.1 reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"

  SKIP_OFFERS="${VAST_SKIP_OFFERS:-59869102}"
  host=""; port=""; ssh_ready=0
  for prov_try in 1 2 3 4; do
    echo "[wave6-run] searching offers (attempt ${prov_try}/4): $query"
    offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[wave6-run] offer search failed"; exit 1; }

    read -r offer_id offer_dph offer_desc < <(printf '%s' "$offers" | SKIP_OFFERS="$SKIP_OFFERS" python3 -I -c '
import os, sys, json
skip = {x.strip() for x in os.environ.get("SKIP_OFFERS", "").split(",") if x.strip()}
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
cands_4p = []
cands_3 = []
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
            if not (800 <= cc_val <= 890):
                continue
        except Exception:
            pass
    ngpu = int(o.get("num_gpus") or 1)
    gram_mb = float(o.get("gpu_ram") or 0.0)
    gram_gb = gram_mb / 1024.0 if gram_mb > 200 else gram_mb
    if "4090" in gname and gram_gb > 30.0:
        continue
    if gram_gb < 23.5:
        continue
    dph = float(o.get("dph_total") or 1e9)
    dlperf = float(o.get("dlperf") or 50.0)
    mem_bw = float(o.get("gpu_mem_bw") or 900.0)
    inet = float(o.get("inet_down") or 500.0)
    workers_per_gpu = 2 if gram_gb >= 44.0 else 1
    eff_workers = min(8, ngpu * workers_per_gpu)
    if eff_workers < 3:
        continue
    w_bonus = 1.35 if eff_workers >= 4 else 1.0
    arch_bonus = 1.25 if any(fa in gname for fa in fast_arch) else 1.0
    inet_bonus = 1.12 if inet >= 900 else 1.0
    # Small-batch AR decoding is VRAM-bandwidth bound: blend total memory bandwidth with dlperf
    bw_perf = (ngpu * mem_bw / 10.0) * 0.7 + dlperf * 0.3
    score = (bw_perf * w_bonus * arch_bonus * inet_bonus) / max(dph, 0.20)
    if eff_workers >= 4:
        cands_4p.append((score, o))
    else:
        cands_3.append((score, o))
cands = cands_4p if cands_4p else cands_3
if cands:
    cands.sort(key=lambda x: x[0], reverse=True)
    best = cands[0][1]
    gclean = str(best.get("gpu_name", "?")).replace(" ", "_")
    desc = str(best.get("num_gpus")) + "x_" + gclean + "_" + str(int(float(best.get("gpu_ram", 0)))) + "MB"
    print(best.get("id"), best.get("dph_total"), desc)
')

    if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
      echo "[wave6-run] no matching Ampere/Ada GPU offer under \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
      echo "[wave6-run] REFUSING: offer \$${offer_dph}/hr > ceiling \$${VAST_MAX_DPH}/hr" >&2
      exit 1
    fi
    echo "[wave6-run] picked offer $offer_id : ${offer_desc} @ \$${offer_dph}/hr"

    onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-wave6-gen dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"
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
      echo "[wave6-run] create on offer $offer_id did NOT return a contract id; skipping offer." >&2
      SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
      continue
    fi
    echo "[wave6-run] created instance $INSTANCE_ID (label=${VAST_LABEL})"

    echo "[wave6-run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)..."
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
          echo "[wave6-run] connected via direct SSH root@${host}:${port}"
          break
        fi
        if [ -n "$proxy_host" ] && [ -n "$proxy_port" ] && \
           ssh -i "$SSH_KEY" -p "$proxy_port" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=6 -o BatchMode=yes "root@${proxy_host}" "true" 2>/dev/null; then
          host="$proxy_host"; port="$proxy_port"; ssh_ready=1
          echo "[wave6-run] connected via proxy SSH root@${host}:${port}"
          break
        fi
      fi
      sleep 10
    done

    if [ "$ssh_ready" -eq 1 ]; then
      echo "[wave6-run] probing live download speed from root@${host}:${port}..."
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
      echo "[wave6-run] download probe result on offer ${offer_id}: ${probe_ok}"
      if [[ "$probe_ok" == PROBE_OK* ]]; then
        break
      fi
      echo "[wave6-run] instance $INSTANCE_ID (offer $offer_id) failed download throughput gate (${probe_ok}); destroying and picking next offer..." >&2
      ssh_ready=0
    else
      echo "[wave6-run] instance $INSTANCE_ID (offer $offer_id) failed SSH readiness; destroying and retrying next offer..." >&2
    fi
    vastai destroy instance "$INSTANCE_ID" -y --raw >/dev/null 2>&1 || true
    INSTANCE_ID=""
    SKIP_OFFERS="${SKIP_OFFERS},${offer_id}"
  done
  [ "$ssh_ready" -eq 1 ] || { echo "[wave6-run] exhausted all 4 provisioning attempts"; exit 1; }
fi

SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

rsync_retry() {
  local try
  for try in 1 2 3; do
    if rsync -az -e "$RSH" "$@"; then
      return 0
    fi
    echo "[wave6-run] WARN: rsync attempt ${try}/3 failed ($*); retrying in 8s..." >&2
    sleep 8
  done
  return 1
}

if [ "$ATTACH_MODE" -eq 0 ]; then
  echo "[wave6-run] pushing round2 scripts, natural/viral refs, inputs_cache (incl. wave6/), repos_cache, and Waves 1-5.5 FASTAs..."
  $SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2/.natural_build ${REMOTE_ROOT}/round2/sequences_pilot ${REMOTE_ROOT}/inputs_round2 ${REMOTE_ROOT}/repos ${REMOTE_ROOT}/sequences ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3 ${REMOTE_ROOT}/sequences_wave4_filtered ${REMOTE_ROOT}/sequences_wave5_filtered ${REMOTE_ROOT}/sequences_wave55_filtered ${REMOTE_ROOT}/sequences_wave6 ${REMOTE_ROOT}/sequences_wave6_filtered" || exit 1

  rsync_retry \
    --include '*.py' \
    --include '*.sh' \
    --include 'natural_strata_*.fasta' \
    --include 'natural_aux_*.fasta' \
    --exclude '*' \
    "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/" || exit 1

  rsync_retry \
    "${PROJECT_DIR}/round2/.natural_build/sprot_viral_holdout_ref.fasta" \
    "root@${host}:${REMOTE_ROOT}/round2/.natural_build/sprot_viral_holdout_ref.fasta" || exit 1

  rsync_retry "${PROJECT_DIR}/round2/inputs_cache/" "root@${host}:${REMOTE_ROOT}/inputs_round2/" || exit 1
  for _repo_c in dplm evodiff; do
    if [ -d "${PROJECT_DIR}/round2/repos_cache/${_repo_c}" ]; then
      rsync_retry --exclude '__pycache__' "${PROJECT_DIR}/round2/repos_cache/${_repo_c}/" "root@${host}:${REMOTE_ROOT}/repos/${_repo_c}/" || exit 1
    fi
  done

  for _seq_dir in sequences sequences_round2 sequences_wave3 sequences_wave4_filtered sequences_wave5_filtered sequences_wave55_filtered; do
    if [ -d "${PROJECT_DIR}/${_seq_dir}" ]; then
      rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/${_seq_dir}/" "root@${host}:${REMOTE_ROOT}/${_seq_dir}/" || exit 1
    fi
  done
  rsync_retry --exclude '.emb_cache/' "${PROJECT_DIR}/round2/sequences_pilot/" "root@${host}:${REMOTE_ROOT}/round2/sequences_pilot/" || exit 1

  # Push any previously completed Wave-6 raw FASTAs or shards so resumed runs skip finished shards
  if [ -d "${PROJECT_DIR}/sequences_wave6" ] && [ -n "$(ls -A "${PROJECT_DIR}/sequences_wave6" 2>/dev/null || true)" ]; then
    rsync_retry --exclude '.combined_nat_ref.fa' --exclude '.manifests/' --exclude '.queue/' \
      "${PROJECT_DIR}/sequences_wave6/" "root@${host}:${REMOTE_ROOT}/sequences_wave6/" || exit 1
  fi

  rsync_retry "./wave6_gen_remote.sh" "root@${host}:${REMOTE_ROOT}/wave6_gen_remote.sh" || exit 1

  echo "[wave6-run] launching detached wave6_gen_remote.sh on root@${host}:${port} at $(date -u +%FT%TZ)..."
  $SSH -n "root@${host}" "chmod +x ${REMOTE_ROOT}/wave6_gen_remote.sh || exit 1; nohup setsid bash ${REMOTE_ROOT}/wave6_gen_remote.sh </dev/null >${REMOTE_ROOT}/wave6_gen_remote.log 2>&1 & echo \$! > ${REMOTE_ROOT}/wave6_gen_remote.pid" || exit 1
fi

ssh_fail_streak=0
mkdir -p "${PROJECT_DIR}/sequences_wave6" "${PROJECT_DIR}/sequences_wave6_filtered"

while true; do
  sleep 90
  status_line="$($SSH -n "root@${host}" '
    if [ -f /root/plm_gen/wave6_gen.done ]; then echo "STATE=DONE";
    elif [ -f /root/plm_gen/wave6_gen.failed ]; then echo "STATE=FAILED:$(cat /root/plm_gen/wave6_gen.failed)";
    elif [ -f /root/plm_gen/wave6_gen_remote.pid ] && ! kill -0 "$(cat /root/plm_gen/wave6_gen_remote.pid)" 2>/dev/null; then echo "STATE=FAILED:REMOTE_PID_DEAD";
    else echo "STATE=RUNNING"; fi
    n_f=$(ls -1 /root/plm_gen/sequences_wave6/*.fasta 2>/dev/null | wc -l)
    echo "RAW_FASTAS=$n_f"
    tail -n 3 /root/plm_gen/wave6_gen_remote.log 2>/dev/null || true
    tail -n 1 /root/plm_gen/sequences_wave6/logs/_worker_*.log 2>/dev/null | grep -v "^==>" | tail -n 3 || true
  ' 2>/dev/null || echo "STATE=SSH_RETRY")"

  st_head="$(printf '%s\n' "$status_line" | head -n 1)"
  echo "[wave6-run $(date -u +%H:%M:%SZ)] $(printf '%s' "$status_line" | tr '\n' ' ' | cut -c1-240)"

  if [[ "$st_head" == "STATE=SSH_RETRY" ]]; then
    ssh_fail_streak=$((ssh_fail_streak + 1))
    if [ "$ssh_fail_streak" -ge 20 ]; then
      echo "[wave6-run] ERROR: 20 consecutive SSH failures (~30m); aborting and tearing down." >&2
      exit 1
    fi
    continue
  fi
  ssh_fail_streak=0

  # Incremental backup of completed raw FASTAs & shards during long multi-hour runs
  rsync -az --exclude '.combined_nat_ref.fa' --exclude '.manifests/' --exclude '.queue/' -e "$RSH" \
    "root@${host}:${REMOTE_ROOT}/sequences_wave6/" "${PROJECT_DIR}/sequences_wave6/" 2>/dev/null || true

  if [[ "$st_head" == "STATE=DONE" ]]; then
    echo "[wave6-run] Remote Wave-6 pipeline completed! Pulling final filtered & raw FASTAs..."
    break
  elif [[ "$st_head" == STATE=FAILED* ]]; then
    echo "[wave6-run] ERROR: Remote Wave-6 pipeline failed ($st_head). Pulling logs & partial artifacts before teardown..." >&2
    rsync_retry "root@${host}:${REMOTE_ROOT}/wave6_gen_remote.log" "${PROJECT_DIR}/round2/wave6_gen_gpu.log" || true
    rsync_retry --exclude '.combined_nat_ref.fa' --exclude '.manifests/' --exclude '.queue/' \
      "root@${host}:${REMOTE_ROOT}/sequences_wave6/" "${PROJECT_DIR}/sequences_wave6/" || true
    rsync_retry "root@${host}:${REMOTE_ROOT}/sequences_wave6_filtered/" "${PROJECT_DIR}/sequences_wave6_filtered/" || true
    exit 1
  fi
done

pull_ok=1
rsync_retry "root@${host}:${REMOTE_ROOT}/wave6_gen_remote.log" "${PROJECT_DIR}/round2/wave6_gen_gpu.log" || true
rsync_retry --delete --exclude '.combined_nat_ref.fa' --exclude '.manifests/' --exclude '.queue/' \
  "root@${host}:${REMOTE_ROOT}/sequences_wave6/" "${PROJECT_DIR}/sequences_wave6/" || pull_ok=0
rsync_retry --delete \
  "root@${host}:${REMOTE_ROOT}/sequences_wave6_filtered/" "${PROJECT_DIR}/sequences_wave6_filtered/" || pull_ok=0

if [ ! -f "${PROJECT_DIR}/sequences_wave6_filtered/_ALL_DONE" ]; then
  echo "[wave6-run] ERROR: Missing _ALL_DONE sentinel in ${PROJECT_DIR}/sequences_wave6_filtered/" >&2
  pull_ok=0
fi
for _wcell in "${EXPECTED_W6_CELLS[@]}"; do
  _wfa="${PROJECT_DIR}/sequences_wave6_filtered/${_wcell}.fasta"
  _wcnt="$(grep -c '^>' "$_wfa" 2>/dev/null || true)"
  if [ ! -s "$_wfa" ] || [ "${_wcnt:-0}" -lt 50 ]; then
    echo "[wave6-run] ERROR: Missing or under-populated filtered Wave-6 FASTA: $_wfa (${_wcnt:-0} seqs)" >&2
    pull_ok=0
  fi
done

if [ "$pull_ok" -ne 1 ]; then
  PRESERVE_ON_PULL_FAIL=1
  exit 1
fi

echo "[wave6-run] Pulled Wave-6 filtered artifacts verified:"
ls -lh "${PROJECT_DIR}/sequences_wave6_filtered/"w6_*.fasta
echo "[wave6-run] Exiting cleanly; cleanup trap will now destroy instance $INSTANCE_ID."
