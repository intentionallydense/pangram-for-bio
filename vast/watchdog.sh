#!/usr/bin/env bash
# vast/watchdog.sh — independent dead-man. Sleeps until the deadline, then forces
# teardown regardless of what the orchestrator is doing. Backgrounded by run.sh,
# inherits VAST_API_KEY from the same `with-secret` env so it can destroy without
# a fresh prompt even if the orchestrator has died. run.sh kills it on clean exit.
set -uo pipefail
cd "$(dirname "$0")"
source ./config.sh

sleep "$(( VAST_DEADLINE_MIN * 60 ))"
echo "[watchdog] DEADLINE reached — forcing teardown." >&2
bash ./teardown.sh
