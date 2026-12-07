#!/usr/bin/env bash
# vast/esm2_v44_layer_ablation_teardown.sh — destroy ONLY instances labelled `plm-esm2-v44-layer-ablation`.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_v44_layer_ablation_config.sh

if [ -z "${VAST_API_KEY:-${vastai_api_key:-}}" ]; then
  echo "[esm2-v44-ablation-teardown] ERROR: VAST_API_KEY / vastai_api_key not set." >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

echo "[esm2-v44-ablation-teardown] looking for instances labelled '${VAST_LABEL}'..."
raw="$(vastai show instances --raw 2>/dev/null || echo '[]')"
ids="$(printf '%s' "$raw" | LABEL="$VAST_LABEL" python3 -I -c '
import json, os, sys
lbl = os.environ["LABEL"]
try: d = json.load(sys.stdin)
except Exception: d = []
for it in (d if isinstance(d, list) else []):
    if it.get("label") == lbl and it.get("id"):
        print(it["id"])
')"

if [ -z "$ids" ]; then
  echo "[esm2-v44-ablation-teardown] none found. nothing to do."
  exit 0
fi

for iid in $ids; do
  echo "[esm2-v44-ablation-teardown] destroying instance $iid ..."
  vastai destroy instance "$iid" -y --raw >/dev/null 2>&1 || true
done
sleep 3
rem="$(vastai show instances --raw 2>/dev/null | LABEL="$VAST_LABEL" python3 -I -c '
import json, os, sys
lbl = os.environ["LABEL"]
try: d = json.load(sys.stdin)
except Exception: d = []
print(sum(1 for it in (d if isinstance(d, list) else []) if it.get("label") == lbl))
' 2>/dev/null || echo 0)"
if [ "$rem" = "0" ]; then
  echo "[esm2-v44-ablation-teardown] verified: no '${VAST_LABEL}' instances remain."
else
  echo "[esm2-v44-ablation-teardown] WARNING: ${rem} '${VAST_LABEL}' instance(s) still listed." >&2
  exit 1
fi
