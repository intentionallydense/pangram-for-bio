#!/usr/bin/env bash
# vast/teardown.sh — destroy every instance carrying our label. Idempotent.
# Safe to run any number of times, from any session, or by sylvestris by hand:
#   with-secret vastai_api_key -- bash vast/teardown.sh
# Needs VAST_API_KEY in env (the with-secret wrapper provides it).
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

echo "[teardown] looking for instances labelled '${VAST_LABEL}'..."
instances="$(vastai_json show instances)" || { echo "[teardown] FAILED to list instances — check auth"; exit 1; }

ids="$(printf '%s' "$instances" | python3 -I -c '
import sys, json
L = sys.argv[1]
try: d = json.load(sys.stdin)
except Exception: d = []
print("\n".join(str(x.get("id")) for x in d if x.get("label") == L))
' "$VAST_LABEL")"

if [ -z "$ids" ]; then
  echo "[teardown] none found. nothing to do."
  exit 0
fi

for id in $ids; do
  echo "[teardown] destroying instance $id ..."
  out="$(vastai destroy instance "$id" -y --raw 2>&1)" || true
  printf '%s\n' "$out" | grep -qiE 'success|destroy' && echo "[teardown]   ok" \
    || { echo "[teardown]   WARNING: unclear result for $id:"; printf '%s\n' "$out"; }
done

# verify
sleep 3
left="$(vastai_json show instances | python3 -I -c '
import sys, json
L = sys.argv[1]
try: d = json.load(sys.stdin)
except Exception: d = []
print(sum(1 for x in d if x.get("label") == L))
' "$VAST_LABEL")"
if [ "${left:-0}" = "0" ]; then
  echo "[teardown] verified: no '${VAST_LABEL}' instances remain."
else
  echo "[teardown] WARNING: ${left} '${VAST_LABEL}' instance(s) still listed — re-run teardown."
  exit 1
fi
