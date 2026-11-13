#!/usr/bin/env bash
# vast/pull.sh <ssh_host> <ssh_port> — rsync code up, run the embed, rsync caches
# + report back. SSH/rsync with id_ed25519 (per sylvestris 2026-11-12). No vast key used.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

host="${1:?ssh host}"; port="${2:?ssh port}"
SSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"
RSH="ssh -i ${SSH_KEY} -p ${port} -o StrictHostKeyChecking=accept-new"

echo "[pull] pushing code + inputs to root@${host}:${REMOTE_ROOT}"
$SSH "root@${host}" "mkdir -p ${REMOTE_ROOT}/round2 ${REMOTE_ROOT}/sequences_round2 ${REMOTE_ROOT}/sequences_wave3"
# code (round2 scripts incl. the lazy-load esm2_probe) + input fastas. Exclude heavy caches going up.
rsync -az -e "$RSH" --exclude '.emb_cache' --exclude '__pycache__' --exclude 'repos_cache' --exclude 'inputs_cache' \
  "${PROJECT_DIR}/round2/" "root@${host}:${REMOTE_ROOT}/round2/"
rsync -az -e "$RSH" "${LOCAL_SYNTH_DIR}/" "root@${host}:${REMOTE_ROOT}/sequences_round2/" --exclude '.emb_cache'
rsync -az -e "$RSH" --include '*/' --include '*.fasta' --exclude '*' \
  "${LOCAL_EVAL_DIR}/" "root@${host}:${REMOTE_ROOT}/sequences_wave3/"
rsync -az -e "$RSH" "./remote_embed.sh" "root@${host}:${REMOTE_ROOT}/remote_embed.sh"

echo "[pull] running remote embed (this is the GPU work)"
# No '| tail' here: a pipe would mask remote_embed's exit code and we'd pull nothing
# silently. set -e + this bare call makes a remote failure abort the pull loudly.
$SSH "root@${host}" "cd ${REMOTE_ROOT} && bash remote_embed.sh"

echo "[pull] pulling round2 .emb_cache + report back to tin"
mkdir -p "${LOCAL_SYNTH_DIR}/.emb_cache"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_round2/.emb_cache/" "${LOCAL_SYNTH_DIR}/.emb_cache/"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave3/esm2_transfer_from_round2.txt" "${LOCAL_EVAL_DIR}/" || true

# Pull the instance's FRESH wave3 cache into a SEPARATE dir (never overwrite the
# trusted local wave3 cache) so tin can verify the bypassed-cert weights by
# reproducing a known-good embedding.
echo "[pull] pulling instance wave3 cache to _verify_cache/ for weight authentication"
mkdir -p "$(dirname "$0")/_verify_cache"
rsync -az -e "$RSH" "root@${host}:${REMOTE_ROOT}/sequences_wave3/.emb_cache/" "$(dirname "$0")/_verify_cache/" || true

echo "[pull] done. round2 raw embeddings now local:"
ls "${LOCAL_SYNTH_DIR}/.emb_cache/" | grep raw || echo "  (no raw caches pulled — check remote run)"
