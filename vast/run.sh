#!/usr/bin/env bash
# vast/run.sh — one-shot orchestrator. Rent -> embed -> pull -> destroy, with a
# teardown trap and an independent watchdog so nothing is left billing.
#
# RUN IT (spends money) ONLY as:
#     with-secret vastai_api_key -- bash vast/run.sh
# which injects VAST_API_KEY for this process tree (one approval covers the run;
# the watchdog inherits it). Do NOT add `set -x` — it would echo the key's env.
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

if [ -z "${VAST_API_KEY:-}" ]; then
  echo "run via: with-secret vastai_api_key -- bash vast/run.sh" >&2; exit 2
fi

INSTANCE_ID=""
cleanup() {
  echo "[run] cleanup: tearing down." >&2
  bash ./teardown.sh || echo "[run] teardown reported a problem — verify with: with-secret vastai_api_key -- vastai show instances" >&2
  [ -n "${WD_PID:-}" ] && kill "$WD_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# independent dead-man
bash ./watchdog.sh & WD_PID=$!
echo "[run] watchdog pid $WD_PID (deadline ${VAST_DEADLINE_MIN} min)"

INSTANCE_ID="$(bash ./provision.sh)" || { echo "[run] provision failed"; exit 1; }
echo "[run] instance $INSTANCE_ID"

# wait for sshd + get host/port
echo "[run] waiting for ssh (up to ${VAST_SSH_WAIT_MIN} min)"
host=""; port=""
for i in $(seq 1 $(( VAST_SSH_WAIT_MIN * 6 )) ); do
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
  [ "$st" = "running" ] && [ -n "$host" ] && [ -n "$port" ] && break
  sleep 10
done
[ -n "$host" ] && [ -n "$port" ] || { echo "[run] instance never became ssh-ready"; exit 1; }

bash ./pull.sh "$host" "$port"

echo "[run] GPU work complete; cleanup trap will destroy the instance."
# trap EXIT -> teardown
