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

EVAL_ONLY="${LOCKBOX_EVAL_ONLY:-0}"
echo "[remote-lockbox] host=$(hostname) date=$(date -u +%FT%TZ) eval_only=${EVAL_ONLY}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
free -h || true
df -h / /dev/shm || true

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git wget curl ca-certificates build-essential python3-dev >/dev/null

if [ "${EVAL_ONLY}" != "1" ] && ! command -v mmseqs >/dev/null 2>&1; then
  echo "[remote-lockbox] installing mmseqs2 static binary..."
  curl -fsSL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o /tmp/mmseqs.tar.gz
  tar -xzf /tmp/mmseqs.tar.gz -C /tmp
  install -m 0755 /tmp/mmseqs/bin/mmseqs /usr/local/bin/mmseqs
  rm -rf /tmp/mmseqs /tmp/mmseqs.tar.gz
fi
[ "${EVAL_ONLY}" != "1" ] && mmseqs version || true

PY_BIN="$(command -v python3)"
TORCH_VER="$("$PY_BIN" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)')"
echo "[remote-lockbox] python=${PY_BIN} torch=${TORCH_VER}"
echo "torch==${TORCH_VER}" > /tmp/torch_pin.txt

if [ "${EVAL_ONLY}" = "1" ]; then
  echo "[remote-lockbox] installing Phase-3 evaluator packages (pinning torch==${TORCH_VER})..."
  "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
    "setuptools<81" wheel packaging ninja einops safetensors \
    "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
    scikit-learn scipy pandas click tqdm sentencepiece protobuf fair-esm peft
else
  echo "[remote-lockbox] installing unified generator + evaluator packages (pinning torch==${TORCH_VER})..."
  "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
    "setuptools<81" wheel packaging ninja einops safetensors \
    "transformers>=4.42,<4.49" tokenizers "accelerate<1.16" huggingface_hub \
    scikit-learn scipy pandas biopython click tqdm sentencepiece protobuf \
    fair-esm "biotite>=1.0.0,<2" peft fairscale omegaconf hydra-core pytorch-lightning torchmetrics ml-collections dm-tree opt_einsum rich wandb

  "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt \
    torch-geometric torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html || \
    "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation torch-geometric torch-scatter
fi

"$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "megablocks[gg]==0.7.0"
"$PY_BIN" -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
  MAX_JOBS=8 "$PY_BIN" -m pip install -q --no-cache-dir -c /tmp/torch_pin.txt --no-build-isolation "flash-attn==2.7.4.post1"

"$PY_BIN" -c "import torch; assert torch.__version__.startswith('2.5.1'), f'torch drifted to {torch.__version__}'"

LOCKBOX_DIR="/root/plm_lockbox/round2/lockbox_v44_regimes"

if [ "${EVAL_ONLY}" != "1" ]; then
  # Patch fair-esm Python 3.11 dataclass default_factory + biotite>=1.0 compatibility (before importing esm.inverse_folding)
  "$PY_BIN" - <<'PY'
import pathlib, re, esm
pat_cfg = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=\n]+?=\s*)([A-Za-z_][A-Za-z0-9_]*Config)\(\)\s*(#.*)?$", re.MULTILINE)
patched = 0
for p in pathlib.Path(esm.__file__).resolve().parent.rglob("*.py"):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    new_txt = pat_cfg.sub(lambda m: f"{m.group(1)}field(default_factory={m.group(2)}){m.group(3) or ''}", txt)
    if "from biotite.structure import filter_backbone" in new_txt:
        new_txt = new_txt.replace(
            "from biotite.structure import filter_backbone",
            "from biotite.structure import filter_peptide_backbone as filter_backbone",
        )
    if new_txt != txt:
        if "field(" in new_txt and "from dataclasses import" in new_txt and re.search(r"from dataclasses import[^\n]*\bfield\b", new_txt) is None:
            new_txt = re.sub(r"(from dataclasses import[^\n]+)", r"\1, field", new_txt, count=1)
        p.write_text(new_txt, encoding="utf-8")
        patched += 1
print(f"[remote-lockbox] patched {patched} fair-esm files for Python 3.11 + biotite>=1.0")
import esm.inverse_folding
print("[remote-lockbox] esm.inverse_folding import OK")
PY
fi

if [ ! -d /root/progen3 ]; then
  git clone --depth 1 https://github.com/Profluent-AI/progen3.git /root/progen3
fi
"$PY_BIN" -m pip install -q --no-deps -e /root/progen3

if [ "${EVAL_ONLY}" != "1" ]; then
  if [ ! -d /root/ProteinMPNN ]; then
    git clone --depth 1 https://github.com/dauparas/ProteinMPNN.git /root/ProteinMPNN
  fi

  # Unpack AFDB monomer PDBs BEFORE smoke gate so Biotite PDB loading is tested up front
  if [ -f "${LOCKBOX_DIR}/lockbox_afdb_pdbs.tar.gz" ] && [ ! -d "${LOCKBOX_DIR}/pdbs/inrange" ]; then
    echo "[remote-lockbox] extracting lockbox_afdb_pdbs.tar.gz..."
    tar -xzf "${LOCKBOX_DIR}/lockbox_afdb_pdbs.tar.gz" -C "${LOCKBOX_DIR}"
  fi

  # Patch vendored byprot for Python 3.11 dataclass default_factory + pytorch-lightning>=2.0 isolate_rng
  "$PY_BIN" - <<'PY'
import pathlib, re

byprot_root = pathlib.Path("/root/plm_lockbox/round2/repos_cache/dplm/src/byprot")
pat_field = re.compile(r"field\(\s*default\s*=\s*([A-Za-z_][A-Za-z0-9_]*Config)\(\)\s*\)")
pat_direct = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=\n]+?=\s*)([A-Za-z_][A-Za-z0-9_]*Config)\(\)\s*(#.*)?$", re.MULTILINE)
patched = 0
for p in byprot_root.rglob("*.py"):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    new_txt = pat_field.sub(r"field(default_factory=\1)", txt)
    new_txt = pat_direct.sub(lambda m: f"{m.group(1)}field(default_factory={m.group(2)}){m.group(3) or ''}", new_txt)
    if "from pytorch_lightning.utilities.seed import isolate_rng" in new_txt:
        new_txt = new_txt.replace(
            "from pytorch_lightning.utilities.seed import isolate_rng",
            "try:\n    from pytorch_lightning.utilities.seed import isolate_rng\nexcept ImportError:\n    from lightning_fabric.utilities.seed import isolate_rng",
        )
    if new_txt != txt:
        if "field(" in new_txt and "from dataclasses import" in new_txt and re.search(r"from dataclasses import[^\n]*\bfield\b", new_txt) is None:
            new_txt = re.sub(r"(from dataclasses import[^\n]+)", r"\1, field", new_txt, count=1)
        p.write_text(new_txt, encoding="utf-8")
        patched += 1
print(f"[remote-lockbox] patched {patched} byprot files for Python 3.11 + pytorch-lightning>=2.0")
PY
fi

echo "[remote-lockbox] running Phase 1 smoke-import gate (eval_only=${EVAL_ONLY})..."
EVAL_ONLY="${EVAL_ONLY}" "$PY_BIN" - <<'PY'
import glob, os, py_compile, sys
from pathlib import Path

eval_only = os.environ.get("EVAL_ONLY") == "1"
import torch, transformers, peft, safetensors, flash_attn, megablocks, esm
from progen3.modeling import ProGen3ForCausalLM
from progen3.batch_preparer import ProGen3BatchPreparer

# Actually execute _load_module on ALL 4 release inference scripts (catches @dataclass / import bugs up front!)
sys.path.insert(0, "/root/plm_lockbox/round2")
import eval_lockbox_v44_regimes as ev
rel_root = Path("/root/plm_lockbox/releases")
for tag, sub, script, cls in (
    ("esm2_3b", "proteinlens-esm2-3b-v44", "infer_proteinlens_esm2_3b.py", "ProteinLensESM2_3B"),
    ("esmc_600m", "proteinlens-esmc-600m-v44", "infer_proteinlens_esmc.py", "ProteinLensESMC"),
    ("esm2_650m", "proteinlens-esm2-650m-v44", "infer_proteinlens.py", "ProteinLensESM2"),
    ("progen3_3b", "proteinlens-progen3-3b-v44", "infer_proteinlens_progen3.py", "ProteinLensProGen3"),
):
    mod = ev._load_module(f"smoke_{tag}", rel_root / sub / script)
    assert hasattr(mod, cls), f"{script} missing {cls}"

if not eval_only:
    import rich, wandb, pytorch_lightning, torch_geometric, torch_scatter, esm.inverse_folding
    from progen3.generator import ProGen3Generator
    sys.path.insert(0, "/root/plm_lockbox/round2/repos_cache/dplm/src")
    import transformers.models.esm.modeling_esm as esm_mod
    import byprot.models.dplm.modules.dplm_modeling_esm as dplm_esm
    for k in dir(esm_mod):
        if not k.startswith("_"):
            setattr(dplm_esm, k, getattr(esm_mod, k))
    from byprot.models.dplm.dplm import DiffusionProteinLanguageModel
    sample_pdbs = sorted(glob.glob("/root/plm_lockbox/round2/lockbox_v44_regimes/pdbs/inrange/*.pdb"))
    assert sample_pdbs, "No staged inrange PDBs found!"
    struct = esm.inverse_folding.util.load_structure(sample_pdbs[0])
    coords, native_seq = esm.inverse_folding.util.extract_coords_from_structure(struct)
    assert len(coords) == len(native_seq) >= 50
    for p in ("/root/ProteinMPNN/protein_mpnn_run.py", "/root/ProteinMPNN/helper_scripts/parse_multiple_chains.py"):
        assert Path(p).is_file()
        py_compile.compile(p, doraise=True)

print(f"[remote-lockbox] Phase 1 smoke-import gate PASSED (eval_only={eval_only})")
PY

# Build temporary v4.4 active FASTA for post-generation MMseqs2 screening (only when generating)
V4_REF_FA="/tmp/v44_all_active_ref.fasta"
if [ "${EVAL_ONLY}" != "1" ] && [ ! -s "${V4_REF_FA}" ]; then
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

# Pre-stage fair-esm weights cleanly
echo "[remote-lockbox] staging fair-esm checkpoints..."
EVAL_ONLY="${EVAL_ONLY}" "$PY_BIN" - <<'PY'
import os, ssl, urllib.request, torch
ckpt = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(ckpt, exist_ok=True)
base = "https://dl.fbaipublicfiles.com/fair-esm"
files = {
    f"{base}/models/esm2_t36_3B_UR50D.pt": "esm2_t36_3B_UR50D.pt",
    f"{base}/regression/esm2_t36_3B_UR50D-contact-regression.pt": "esm2_t36_3B_UR50D-contact-regression.pt",
    f"{base}/models/esm2_t33_650M_UR50D.pt": "esm2_t33_650M_UR50D.pt",
    f"{base}/regression/esm2_t33_650M_UR50D-contact-regression.pt": "esm2_t33_650M_UR50D-contact-regression.pt",
}
if os.environ.get("EVAL_ONLY") != "1":
    files[f"{base}/models/esm_if1_gvp4_t16_142M_UR50.pt"] = "esm_if1_gvp4_t16_142M_UR50.pt"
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

if [ "${EVAL_ONLY}" != "1" ]; then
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
else
  echo "[remote-lockbox] === PHASE 2 SKIPPED (LOCKBOX_EVAL_ONLY=1; using staged generated_clean/ + scores_cache/) ==="
fi

echo "[remote-lockbox] === PHASE 3: Evaluating ALL 7 five-fold v4.4 arms + 5-Way SOTA (512 & 1022) ==="
"$PY_BIN" -u /root/plm_lockbox/round2/eval_lockbox_v44_regimes.py \
  --lockbox-dir "${LOCKBOX_DIR}" \
  --releases-dir /root/plm_lockbox/releases \
  --device cuda:0

touch /root/plm_lockbox/job.done
echo "[remote-lockbox] === ALL PHASES COMPLETE at $(date -u +%FT%TZ) ==="
