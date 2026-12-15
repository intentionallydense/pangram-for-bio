#!/usr/bin/env bash
# vast/lockbox_v44_regimes_teardown.sh — destroy any Vast instances labelled 'plm-lockbox-v44-regimes'.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./lockbox_v44_regimes_config.sh

export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"
if [ -z "${VAST_API_KEY:-}" ]; then
  echo "[lockbox-teardown] ERROR: VAST_API_KEY/vastai_api_key unset" >&2
  exit 2
fi

echo "[lockbox-teardown] looking for instances labelled '${VAST_LABEL}'..."
ids="$(vastai_json show instances | LABEL="${VAST_LABEL}" python3 -I -c '
import os, sys, json
lbl = os.environ["LABEL"]
for inst in json.load(sys.stdin):
    if inst.get("label") == lbl:
        print(inst["id"])
' 2>/dev/null || true)"

if [ -z "$ids" ]; then
  echo "[lockbox-teardown] none found. nothing to do."
  exit 0
fi

for iid in $ids; do
  echo "[lockbox-teardown] destroying instance ${iid}..."
  vastai destroy instance "$iid" -y --raw >/dev/null 2>&1 || true
done
echo "[lockbox-teardown] done."
