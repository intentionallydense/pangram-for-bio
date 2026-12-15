#!/usr/bin/env bash
# vast/lockbox_v44_regimes_remote.sh — runs detached on the rented GPU instance under /root/plm_lockbox.
# Phase 1: Install mmseqs2 + unified PyTorch 2.5.1 / Python 3.11 environment (ProGen3 + fair-esm + DPLM + ProteinMPNN + ESMC).
# Phase 2: Generate all 16 fresh held-out regime & >500 aa cells + strict MMseqs2 <25%-ID vs v4.4 + viral scrub.
# Phase 3: Evaluate ALL 7 five-fold v4.4 arms + 5-Way SOTA + Old 5-Way (MAX_LEN=512 and MAX_LEN=1022 on >500 aa).
set -euo pipefail
cd /root/plm_lockbox
rm -f /root/plm_lockbox/job.done /root/plm_lockbox/job.failed

on_err() { local rc=$?; echo "[remote-lockbox] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_lockbox/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_lockbox/job.done ] && [ ! -f /root/plm_lockbox/job.failed ] && echo "EXIT:${rc}" > /root/plm_lockbox/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

echo "[remote-lockbox] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-lockbox] installing mmseqs2 static binary..."
  curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

PY_BIN="$(command -v python3)"
TORCH_VER="$("$PY_BIN" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')"
echo "[remote-lockbox] python=${PY_BIN} torch=${TORCH_VER}"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt

echo "[remote-lockbox] installing unified generator + evaluator packages (pinning torch==${TORCH_VER})..."
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "setuptools<81" wheel packaging ninja einops safetensors \
  "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
  scikit-learn scipy pandas biopython click tqdm sentencepiece protobuf \
  fair-esm "biotite>=1.0.0,<2" omegaconf hydra-core lightning torchmetrics

"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  torch-geometric torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html || \
  "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation torch-geometric torch-scatter

"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"

"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

# Patch fair-esm biotite>=1.0 compatibility for ESM-IF1
"$PY_BIN" - <<'PY'
import esm.inverse_folding.util as u, pathlib
p = pathlib.Path(u.__file__)
txt = p.read_text()
if "from biotite.structure import filter_backbone" in txt:
    p.write_text(txt.replace("from biotite.structure import filter_backbone", "from biotite.structure import filter_peptide_backbone as filter_backbone"))
    print("[remote-lockbox] patched esm.inverse_folding.util for biotite>=1.0")
PY

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

if [ ! -d /root/ProteinMPNN ]; then
  git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git /root/ProteinMPNN
fi

# Unpack AFDB monomer PDBs
LOCKBOX_DIR="/root/plm_lockbox/round2/lockbox_v44_regimes"
if [ -f "${LOCKBOX_DIR}/lockbox_afdb_pdbs.tar.gz" ] && [ ! -d "${LOCKBOX_DIR}/pdbs/inrange" ]; then
  echo "[remote-lockbox] extracting lockbox_afdb_pdbs.tar.gz..."
  tar -xzf "${LOCKBOX_DIR}/lockbox_afdb_pdbs.tar.gz" -C "${LOCKBOX_DIR}"
fi

# Build temporary v4.4 active FASTA for post-generation MMseqs2 screening
V4_REF_FA="/tmp/v44_all_active_ref.fasta"
if [ ! -s "${V4_REF_FA}" ]; then
  echo "[remote-lockbox] building ${V4_REF_FA} from v4_sequences.tsv..."
  "$PY_BIN" - <<'PY'
with open("/root/plm_lockbox/round2/v4_split/v4_sequences.tsv") as f, open("/tmp/v44_all_active_ref.fasta", "w") as out:
    hdr = f.readline().strip().split("\t")
    i_id, i_seq = hdr.index("v4_idx"), hdr.index("seq")
    n = 0
    for line in f:
        p = line.rstrip("\r\n").split("\t")
        out.write(f">v4_{p[i_id]}\n{p[i_seq]}\n")
        n += 1
print(f"[remote-lockbox] dumped {n:,} v4.4 sequences")
PY
fi

# Pre-stage fair-esm weights (ESM-2 3B, ESM-2 650M, ESM-IF1) cleanly
echo "[remote-lockbox] staging fair-esm checkpoints..."
"$PY_BIN" - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t36_3B_UR50D.pt": "esm2_t36_3B_UR50D.pt",
    f"{base}/regression/esm2_t36_3B_UR50D-contact-regression.pt": "esm2_t36_3B_UR50D-contact-regression.pt",
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
    f"{base}/models/esm_if1_gvp4_t16_142M_UR50.pt": "esm_if1_gvp4_t16_142M_UR50.pt",
}
ctx = ssl.create_default_context()
for url, name in files.items():
    dst = os.path.join(ckpt, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print(f"  [cached] {name}")
        continue
    print(f"  [downloading] {name}...", flush=True)
    tmp = dst + ".tmp"
    with urllib.request.urlopen(url, context=ctx, timeout=600) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
PY

echo "[remote-lockbox] === PHASE 2: Generating 16 fresh held-out cells + strict MMseqs2 hygiene ==="
"$PY_BIN" -u /root/plm_lockbox/round2/gen_lockbox_v44_regimes.py \
  --lockbox-dir "${LOCKBOX_DIR}" \
  --v4-ref-fasta "${V4_REF_FA}" \
  --viral-sprot /root/plm_lockbox/round2/.natural_build/viral_ref_sprot_clean.fasta \
  --viral-nr90 /root/plm_lockbox/round2/.natural_build/viral_ref_large_nr90.fasta \
  --mpnn-repo /root/ProteinMPNN \
  --dplm-src /root/plm_lockbox/round2/repos_cache/dplm/src \
  --mmseqs-bin mmseqs \
  --cells "${LOCKBOX_CELLS:-all}" \
  --target-n "${LOCKBOX_TARGET_N:-300}" \
  --threads "$(nproc)"

echo "[remote-lockbox] === PHASE 3: Evaluating ALL 7 five-fold v4.4 arms + 5-Way SOTA (512 & 1022) ==="
"$PY_BIN" -u /root/plm_lockbox/round2/eval_lockbox_v44_regimes.py \
  --lockbox-dir "${LOCKBOX_DIR}" \
  --releases-dir /root/plm_lockbox/releases \
  --device cuda:0

touch /root/plm_lockbox/job.done
echo "[remote-lockbox] === ALL PHASES COMPLETE at $(date -u +%FT%TZ) ==="
