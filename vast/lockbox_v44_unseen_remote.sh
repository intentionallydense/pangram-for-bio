#!/usr/bin/env bash
# vast/lockbox_v44_unseen_remote.sh — detached GPU worker under /root/plm_unseen.
# Phase 1: Install mmseqs2, foldseek, PyTorch 2.5.1 unified env + isolated /opt/boltzgen_venv + smoke gate.
# Phase 2: Generate 8 unseen generators (--allow-partial) + dual-view MMseqs2 hygiene (RAW_NONVIRAL & CLEAN_LT25).
# Phase 3: Evaluate 5-Way SOTA (ESM2_3B + ESMC_600M + ProGen3_3B) on BOTH views against precomputed 3,000 naturals.
set -euo pipefail
cd /root/plm_unseen
rm -f /root/plm_unseen/job.done /root/plm_unseen/job.failed

on_err() { local rc=$?; echo "[remote-unseen] ERROR rc=$rc at $(date -u +%FT%TZ)" >&2; echo "$rc" > /root/plm_unseen/job.failed; exit "$rc"; }
on_exit() { local rc=$?; [ ! -f /root/plm_unseen/job.done ] && [ ! -f /root/plm_unseen/job.failed ] && echo "EXIT:${rc}" > /root/plm_unseen/job.failed || true; }
trap on_err ERR
trap on_exit EXIT

export PATH="/opt/conda/bin:/usr/local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-120}"

echo "[remote-unseen] host=$(hostname) date=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev python3-venv >/dev/null

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-unseen] installing mmseqs2 static binary..."
  curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
mmseqs version || true

if ! command -v foldseek >/dev/null 2>&1; then
  echo "[remote-unseen] installing foldseek static binary..."
  curl -fsSL https://mmseqs.com/foldseek/foldseek-linux-avx2.tar.gz -o /tmp/foldseek.tar.gz
  tar -xzf /tmp/foldseek.tar.gz -C /tmp
  install -m 0755 /tmp/foldseek/bin/foldseek /usr/local/bin/foldseek
  rm -rf /tmp/foldseek /tmp/foldseek.tar.gz
fi
foldseek version || true

PY_BIN="$(command -v python3)"
TORCH_VER="$("$PY_BIN" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')"
echo "[remote-unseen] python=${PY_BIN} torch=${TORCH_VER}"
printf 'torch==%s\nnumpy<2\nsetuptools<81\n' "${TORCH_VER}" > /tmp/torch_pin.txt

echo "[remote-unseen] installing unified generator + SOTA evaluator packages (pinning torch==${TORCH_VER}, numpy<2, setuptools<81)..."
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
  "setuptools<81" wheel packaging ninja einops safetensors "numpy<2" \
  "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
  scikit-learn scipy pandas biopython click tqdm sentencepiece protobuf \
  fair-esm "biotite>=1.0.0,<2" peft omegaconf hydra-core "lightning>=2.1" pytorch-lightning torchmetrics \
  ml-collections "pyparsing<=3.1.1" \
  dm-tree rich wandb numba matplotlib python-dotenv typer pyyaml requests

# Build ProDy 2.6.1 against the exact installed numpy<2 & setuptools<81 (no isolated build env ABI drift)
"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "ProDy==2.6.1"

"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"

# Install Frame2seq and ProFam with --no-deps so torch==2.5.1+cu124 stays untouched
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps frame2seq profam

"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

if [ ! -d /root/LigandMPNN ]; then
  git clone --depth 1 https://github.com/dauparas/LigandMPNN.git /root/LigandMPNN
fi
# Patch legacy NumPy<1.24 aliases (np.int/np.object/np.bool) in bundled openfold helpers
"$PY_BIN" - <<'PY'
import re
from pathlib import Path
for rel, (old, new) in [
    ("openfold/np/residue_constants.py", (r"\bnp\.int\b", "int")),
    ("openfold/data/templates.py", (r"\bnp\.object\b", "object")),
    ("openfold/np/relax/utils.py", (r"\bnp\.bool\b", "bool")),
]:
    p = Path("/root/LigandMPNN") / rel
    if p.is_file():
        p.write_text(re.sub(old, new, p.read_text(encoding="utf-8")), encoding="utf-8")
PY
mkdir -p /root/LigandMPNN/model_params
for wf in solublempnn_v_48_020.pt ligandmpnn_v_32_010_25.pt; do
  if [ ! -s "/root/LigandMPNN/model_params/${wf}" ]; then
    echo "[remote-unseen] downloading ${wf}..."
    wget -q "https://files.ipd.uw.edu/pub/ligandmpnn/${wf}" -O "/root/LigandMPNN/model_params/${wf}"
  fi
done

# Unpack AFDB monomer PDBs
REGIMES_DIR="/root/plm_unseen/round2/lockbox_v44_regimes"
UNSEEN_DIR="/root/plm_unseen/round2/lockbox_v44_unseen_gen"
if [ -f "${REGIMES_DIR}/lockbox_afdb_pdbs.tar.gz" ] && [ ! -d "${REGIMES_DIR}/pdbs/inrange" ]; then
  echo "[remote-unseen] extracting lockbox_afdb_pdbs.tar.gz..."
  tar -xzf "${REGIMES_DIR}/lockbox_afdb_pdbs.tar.gz" -C "${REGIMES_DIR}"
fi

# Best-effort isolated venv for BoltzGen (keeps numpy>=2.0 completely separate from main env)
if [ ! -x /opt/boltzgen_venv/bin/boltzgen ]; then
  echo "[remote-unseen] installing BoltzGen into isolated /opt/boltzgen_venv..."
  ("$PY_BIN" -m venv /opt/boltzgen_venv && \
   /opt/boltzgen_venv/bin/pip install -q --no-cache-dir --upgrade pip && \
   /opt/boltzgen_venv/bin/pip install -q --no-cache-dir boltzgen && \
   /opt/boltzgen_venv/bin/boltzgen --help >/dev/null) || \
  echo "[remote-unseen] WARN: BoltzGen isolated venv setup failed; boltzgen_denovo will be skipped gracefully." >&2
fi

echo "[remote-unseen] running Phase 1 smoke-import + real-PDB gate across ALL generators + SOTA evaluators..."
"$PY_BIN" - <<'PY'
import inspect, os, py_compile, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
assert int(np.__version__.split(".")[0]) < 2, f"numpy drifted to {np.__version__}"
import torch, transformers, peft, safetensors, flash_attn, megablocks, esm
import prody, ml_collections, lightning
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, T5Tokenizer
from progen3.generator import ProGen3Generator
from progen3.modeling import ProGen3ForCausalLM
from progen3.batch_preparer import ProGen3BatchPreparer
from frame2seq import Frame2seqRunner
from profam import ProFam

# Verify ProFam.generate signature
sig = inspect.signature(ProFam.generate)
print(f"  [smoke] ProFam.generate signature: {sig}")

# Verify LigandMPNN CLI executes cleanly with ProDy + ml_collections
assert Path("/root/LigandMPNN/run.py").is_file()
py_compile.compile("/root/LigandMPNN/run.py", doraise=True)
subprocess.run([sys.executable, "/root/LigandMPNN/run.py", "--help"], check=True, stdout=subprocess.DEVNULL)
assert Path("/root/LigandMPNN/model_params/solublempnn_v_48_020.pt").stat().st_size > 1_000_000
assert Path("/root/LigandMPNN/model_params/ligandmpnn_v_32_010_25.pt").stat().st_size > 1_000_000

# Pick 1 real staged AFDB PDB to smoke-test Foldseek 3Di extraction + Frame2seq checkpoint loading
sample_pdbs = sorted(Path("/root/plm_unseen/round2/lockbox_v44_regimes/pdbs/inrange").glob("*.pdb"))
assert sample_pdbs, "No staged AFDB PDBs found!"
sample_pdb = sample_pdbs[0]
with tempfile.TemporaryDirectory(prefix="smoke_pdb_") as td:
    td_p = Path(td)
    one_dir = td_p / "one_pdb"
    one_dir.mkdir()
    shutil.copy(sample_pdb, one_dir / sample_pdb.name)
    out_3di = td_p / "one.3di"
    r = subprocess.run(["foldseek", "structureto3didescriptor", "-v", "1", str(one_dir), str(out_3di)], check=False)
    if r.returncode != 0 or not out_3di.is_file() or out_3di.stat().st_size == 0:
        subprocess.run(["foldseek", "structureto3didescriptor", "-v", "1", str(one_dir / sample_pdb.name), str(out_3di)], check=True)
    assert out_3di.stat().st_size > 20, "Foldseek 3Di smoke output empty!"
    print(f"  [smoke] Foldseek 3Di OK on {sample_pdb.name}")

    orig_cwd = os.getcwd()
    os.chdir(td)
    try:
        f2s = Frame2seqRunner()
        f2s.design(str(sample_pdb), chain_id="A", temperature=0.5, num_samples=1, verbose=False)
        fas = sorted(td_p.rglob("*.fasta"))
        assert fas and fas[0].stat().st_size > 20, f"Frame2seq produced no FASTA in {td}"
        print(f"  [smoke] Frame2seq 1-sample design OK ({fas[0].relative_to(td_p)})")
        del f2s
    except Exception as exc:
        print(f"  [smoke] WARN Frame2seq smoke failed (will be handled by --allow-partial): {exc}", file=sys.stderr)
    finally:
        os.chdir(orig_cwd)

sys.path.insert(0, "/root/plm_unseen/round2")
import eval_lockbox_v44_regimes as ev
import eval_lockbox_v44_unseen_gen as ev_u
import gen_lockbox_v44_unseen_gen as gen_u
rel_root = Path("/root/plm_unseen/releases")
for tag, sub, script, cls in (
    ("esm2_3b", "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B"),
    ("esmc_600m", "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC"),
    ("progen3_3b", "proteinlens-progen3-3b-v44", "infer_proteinlens_progen3.py", "ProteinLensProGen3"),
):
    mod = ev._load_module(f"smoke_{tag}", rel_root / sub / script)
    assert hasattr(mod, cls), f"{script} missing {cls}"

print("[remote-unseen] Phase 1 smoke-import gate PASSED (all core generators + 3 SOTA backbones ready)")
PY

# Pre-stage ESM-2 3B fair-esm checkpoint cleanly
echo "[remote-unseen] staging ESM-2 3B checkpoint..."
"$PY_BIN" - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t36_3B_UR50D.pt": "esm2_t36_3B_UR50D.pt",
    f"{base}/regression/esm2_t36_3B_UR50D-contact-regression.pt": "esm2_t36_3B_UR50D-contact-regression.pt",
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

echo "[remote-unseen] === PHASE 2: Generating 8 unseen generators + dual-view MMseqs2 hygiene ==="
"$PY_BIN" -u /root/plm_unseen/round2/gen_lockbox_v44_unseen_gen.py \
  --unseen-dir "${UNSEEN_DIR}" \
  --regimes-dir "${REGIMES_DIR}" \
  --v4-tsv /root/plm_unseen/round2/v4_split/v4_sequences.tsv \
  --viral-sprot /root/plm_unseen/round2/.natural_build/viral_ref_sprot_clean.fasta \
  --viral-nr90 /root/plm_unseen/round2/.natural_build/viral_ref_large_nr90.fasta \
  --lmpnn-repo /root/LigandMPNN \
  --foldseek-bin foldseek \
  --mmseqs-bin mmseqs \
  --boltzgen-bin /opt/boltzgen_venv/bin/boltzgen \
  --cells "${LOCKBOX_CELLS:-all}" \
  --target-n "${LOCKBOX_TARGET_N:-300}" \
  --threads "$(nproc)" \
  --allow-partial

echo "[remote-unseen] === PHASE 3: Evaluating 5-Way SOTA on RAW_NONVIRAL & CLEAN_LT25 ==="
"$PY_BIN" -u /root/plm_unseen/round2/eval_lockbox_v44_unseen_gen.py \
  --unseen-dir "${UNSEEN_DIR}" \
  --releases-dir /root/plm_unseen/releases \
  --device cuda:0

touch /root/plm_unseen/job.done
echo "[remote-unseen] === ALL PHASES COMPLETE at $(date -u +%FT%TZ) ==="
