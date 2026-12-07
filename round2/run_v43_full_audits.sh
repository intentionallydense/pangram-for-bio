#!/usr/bin/env bash
set -euo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"

ROOT="/home/iodide/projects/pangram-bio"
PY="${ROOT}/.venv/bin/python"
cd "${ROOT}"

echo "=== [1/3] Pre-GPU Split & Adversarial Exchangeability Gate (v4.3) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/pre_gpu_split_gate.py" --split-dir "${ROOT}/round2/v4_split" --adversarial

echo "=== [2/3] Independent Bidirectional MMseqs2 Forensic Audit (audit_v4_split_health.py) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/audit_v4_split_health.py" --split-dir "${ROOT}/round2/v4_split" --threads 8

echo "=== [3/3] Full 5-Module Pre-GPU Classical & Homology Audit (audit_v4_pre_gpu.py) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/audit_v4_pre_gpu.py" --modules all --threads 8

echo "=== V43_FULL_AUDITS_DONE at $(date -u +%FT%TZ) ==="
