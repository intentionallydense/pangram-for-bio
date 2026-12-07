#!/usr/bin/env bash
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./esm2_v44_lora_all33_config.sh

if [ -z "${VAST_API_KEY:-${vastai_api_key:-}}" ]; then
  echo "[esm2-v44-lora33-teardown] ERROR: VAST_API_KEY not set." >&2
  exit 2
fi
export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"

echo "[esm2-v44-lora33-teardown] looking for instances labelled '${VAST_LABEL}'..."
raw="$(vastai show instances --raw 2>/dev/null || echo '[]')"
ids="$(printf '%s' "$raw" | LABEL="$VAST_LABEL" python3 -I -c '
import json, os, sys
lbl = os.environ["LABEL"]
try: d = json.load(sys.stdin)
except Exception: d = []
for it in (d if isinstance(d, list) else []):
    if it.get("label") == lbl and it.get("id"): print(it["id"])
')"
if [ -z "$ids" ]; then
  echo "[esm2-v44-lora33-teardown] none found. nothing to do."
  exit 0
fi
for iid in $ids; do
  echo "[esm2-v44-lora33-teardown] destroying instance $iid ..."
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
[ "$rem" = "0" ] && echo "[esm2-v44-lora33-teardown] verified: no '${VAST_LABEL}' instances remain." || { echo "[esm2-v44-lora33-teardown] WARNING: ${rem} remain." >&2; exit 1; }
