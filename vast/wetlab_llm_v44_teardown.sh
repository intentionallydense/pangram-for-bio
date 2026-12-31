#!/usr/bin/env bash
# vast/wetlab_llm_v44_teardown.sh — destroys any Vast.ai instance labelled plm-wetlab-llm-v44.
set -uo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"
cd "$(dirname "$0")"
source ./wetlab_llm_v44_config.sh

export VAST_API_KEY="${VAST_API_KEY:-${vastai_api_key:-}}"
if [ -z "${VAST_API_KEY:-}" ]; then
  echo "[wetlab-teardown] VAST_API_KEY missing; cannot query Vast." >&2
  exit 0
fi

echo "[wetlab-teardown] looking for instances labelled '${VAST_LABEL}'..."
ids="$(vastai show instances --raw 2>/dev/null | LABEL="${VAST_LABEL}" python3 -I -c '
import os, sys, json
lbl = os.environ["LABEL"]
try: d = json.load(sys.stdin)
except Exception: d = []
for row in (d if isinstance(d, list) else []):
    if row.get("label") == lbl and row.get("id"):
        print(row["id"])
' 2>/dev/null || true)"

if [ -z "$ids" ]; then
  echo "[wetlab-teardown] none found. nothing to do."
  exit 0
fi
for iid in $ids; do
  echo "[wetlab-teardown] destroying instance ${iid}..."
  vastai destroy instance "$iid" -y --raw >/dev/null 2>&1 || true
done
