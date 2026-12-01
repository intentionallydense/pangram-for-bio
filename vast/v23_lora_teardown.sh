#!/usr/bin/env bash
# vast/v23_lora_teardown.sh — idempotently destroy all instances labelled plm-v23-lora.
set -uo pipefail
cd "$(dirname "$0")"
source ./v23_lora_config.sh

export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

echo "[v23-teardown] looking for instances labelled '${VAST_LABEL}'..."
instances="$(vastai_json show instances)" || { echo "[v23-teardown] FAILED to list instances — check auth"; exit 1; }

ids="$(printf '%s' "$instances" | python3 -I -c '
import sys, json
L = sys.argv[1]
try: d = json.load(sys.stdin)
except Exception: d = []
print("\n".join(str(x.get("id")) for x in d if x.get("label") == L))
' "$VAST_LABEL")"

if [ -z "$ids" ]; then
  echo "[v23-teardown] none found. nothing to do."
  exit 0
fi

for id in $ids; do
  echo "[v23-teardown] destroying instance $id ..."
  out="$(vastai destroy instance "$id" -y --raw 2>&1)" || true
  printf '%s\n' "$out" | grep -qiE 'success|destroy' && echo "[v23-teardown]   ok" \
    || { echo "[v23-teardown]   WARNING: unclear result for $id:"; printf '%s\n' "$out"; }
done

sleep 3
left="$(vastai_json show instances | python3 -I -c '
import sys, json
L = sys.argv[1]
try: d = json.load(sys.stdin)
except Exception: d = []
print(sum(1 for x in d if x.get("label") == L))
' "$VAST_LABEL")"
if [ "${left:-0}" = "0" ]; then
  echo "[v23-teardown] verified: no '${VAST_LABEL}' instances remain."
else
  echo "[v23-teardown] WARNING: ${left} '${VAST_LABEL}' instance(s) still listed — re-run teardown."
  exit 1
fi
