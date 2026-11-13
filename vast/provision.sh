#!/usr/bin/env bash
# vast/provision.sh — rent the cheapest card that clears the bar, label it, and
# arm an on-instance dead-man poweroff. Prints the instance id on stdout (last line).
# Needs VAST_API_KEY in env. Spends money: only run via run.sh after review.
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

echo "[provision] searching offers: dph<=${VAST_MAX_DPH}, gpu_ram>=${VAST_MIN_GPU_RAM}, reliability>=${VAST_MIN_RELIABILITY}" >&2
query="rentable=true num_gpus=1 gpu_ram>=${VAST_MIN_GPU_RAM} reliability>${VAST_MIN_RELIABILITY} dph<=${VAST_MAX_DPH} inet_down>=${VAST_MIN_INET_DOWN} disk_space>=${VAST_DISK_GB}"
offers="$(vastai_json search offers "$query" -o 'dph')" || { echo "[provision] offer search failed"; exit 1; }

# cheapest offer
read -r offer_id offer_dph offer_gpu < <(printf '%s' "$offers" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = []
if d:
    o = min(d, key=lambda x: x.get("dph_total", 1e9))
    print(o.get("id"), o.get("dph_total"), str(o.get("gpu_name", "?")).replace(" ", "_"))
')

if [ -z "${offer_id:-}" ] || [ "$offer_id" = "null" ]; then
  echo "[provision] no offer matched the bar. Loosen config.sh or retry later." >&2
  exit 1
fi
# belt-and-suspenders price guard (never trust a single filter)
if awk "BEGIN{exit !($offer_dph > $VAST_MAX_DPH)}"; then
  echo "[provision] REFUSING: cheapest offer \$${offer_dph}/hr exceeds ceiling \$${VAST_MAX_DPH}" >&2
  exit 1
fi
echo "[provision] picked offer $offer_id : ${offer_gpu} @ \$${offer_dph}/hr" >&2

# On-instance dead-man: power the box off after the deadline no matter what, so a
# crashed orchestrator or a dead local session can never burn GPU hours unbounded.
# (Poweroff stops GPU billing; final destroy is done by teardown.sh / watchdog.)
onstart="shutdown -P +${VAST_DEADLINE_MIN} 'plm-round3 dead-man' || (sleep $((VAST_DEADLINE_MIN*60)); poweroff) &"

created="$(vastai create instance "$offer_id" \
  --image "$VAST_IMAGE" --disk "$VAST_DISK_GB" \
  --ssh --direct --label "$VAST_LABEL" \
  --onstart-cmd "$onstart" --raw 2>&1)" || true

# create returns new_contract = the instance id. Never echo the raw blob (it carries
# instance_api_key); extract only the id.
inst_id="$(printf '%s' "$created" | python3 -I -c '
import sys, json
try: d = json.load(sys.stdin)
except Exception: d = {}
print(d.get("new_contract") or "")
')"
if [ -z "$inst_id" ]; then
  echo "[provision] create did NOT return a contract id. Aborting (check auth/offer)." >&2
  # don't print $created — may contain instance_api_key
  exit 1
fi
echo "[provision] created instance $inst_id (labelled ${VAST_LABEL})" >&2
printf '%s\n' "$inst_id"
