#!/usr/bin/env bash
set -euo pipefail
export PATH="/run/wrappers/bin:/home/iodide/.nix-profile/bin:/etc/profiles/per-user/iodide/bin:/nix/var/nix/profiles/default/bin:/run/current-system/sw/bin:${PATH:-}"

ROOT="/home/iodide/projects/pangram-bio"
PY="${ROOT}/.venv/bin/python"
THREADS="${THREADS:-8}"
cd "${ROOT}"

echo "=== [1/5] Full Clean Rebuild of v4.4 Split (Wave 7.2 + 2.A.1 strong 1-sided + K=5 DPLM-2 cap) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/build_v4_unified_split.py" \
  --out-dir "${ROOT}/round2/v4_split" \
  --threads "${THREADS}" \
  --version-tag v4.4 \
  --strong-onesided-id 0.30 \
  --strong-onesided-evalue 1e-15 \
  --cap-cell-comp-k 5 \
  --cap-cells "dplm2_650m_uncond,dplm2_650m_uncond_soft"

echo "=== [2/5] Pre-GPU Split & Adversarial Exchangeability Gate (v4.4) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/pre_gpu_split_gate.py" --split-dir "${ROOT}/round2/v4_split" --adversarial

echo "=== [3/5] Unified v4 Split Invariant & Loader Unit Tests (9/9) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/test_v4_unified_split.py"

echo "=== [4/5] Independent Bidirectional MMseqs2 Forensic Audit (audit_v4_split_health.py) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/audit_v4_split_health.py" --split-dir "${ROOT}/round2/v4_split" --threads "${THREADS}"

echo "=== [5/5] Full 5-Module Pre-GPU Classical & Homology Audit (audit_v4_pre_gpu.py) at $(date -u +%FT%TZ) ==="
"${PY}" -u "${ROOT}/round2/audit_v4_pre_gpu.py" --modules all --threads "${THREADS}"

echo "=== V44_REBUILD_AND_AUDIT_DONE at $(date -u +%FT%TZ) ==="
