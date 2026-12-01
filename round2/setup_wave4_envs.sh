#!/usr/bin/env bash
# Provision isolated Python environments for Wave 4 generators on a fresh CUDA GPU host.
# Usage:
#   bash round2/setup_wave4_envs.sh            # install active Wave 4 envs (dplm2, poet2, progen3, dayhoff)
#   bash round2/setup_wave4_envs.sh lcplm      # install optional LC-PLM env when running deferred infill later
#   bash round2/setup_wave4_envs.sh <name>     # install only one family
set -euo pipefail

BASE_DIR="${BASE_DIR:-$HOME/plm_gen}"
ENV_ROOT="${ENV_ROOT:-$BASE_DIR/envs}"
REPO_ROOT="${REPO_ROOT:-$BASE_DIR/repos}"
INPUT_ROOT="${INPUT_ROOT:-$BASE_DIR/inputs}"
MAIN_PY="${MAIN_PY:-/venv/main/bin/python}"
CONDA_BIN="${CONDA_BIN:-$(command -v conda || command -v mamba || command -v micromamba || true)}"
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
TARGET="${1:-all}"

mkdir -p "$ENV_ROOT" "$REPO_ROOT" "$INPUT_ROOT"

if [ -z "$UV_BIN" ]; then
  echo "[SETUP] Installing uv for fast isolated Python venv management..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  UV_BIN="$(command -v uv)"
fi

MAX_JOBS="${MAX_JOBS:-8}"
export MAX_JOBS

setup_dplm2() {
  echo "=== [Env 1/5] Setting up DPLM-2 environment ($ENV_ROOT/dplm2_env) ==="
  if [ ! -d "$REPO_ROOT/dplm" ]; then
    git clone --depth 1 https://github.com/bytedance/dplm.git "$REPO_ROOT/dplm"
  fi
  python3 - <<PY
import pathlib, re
pat_def = re.compile(r"field\(\s*default\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\(\)\s*\)")
pat_cfg = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=\n]+?=\s*)([A-Za-z_][A-Za-z0-9_]*Config)\(\)\s*(#.*)?$", re.MULTILINE)
old_imp = "from transformers.models.esm.modeling_esm import *"
new_imp = "import transformers.models.esm.modeling_esm as _esm_m\nglobals().update({k: v for k, v in vars(_esm_m).items() if not k.startswith('__')})"
for root in [pathlib.Path("$REPO_ROOT/dplm/src/byprot"), pathlib.Path("$REPO_ROOT/dplm/vendor/openfold")]:
    if not root.exists():
        continue
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        new_txt = pat_def.sub(r"field(default_factory=\1)", txt)
        new_txt = pat_cfg.sub(lambda m: f"{m.group(1)}field(default_factory={m.group(2)}){m.group(3) or ''}", new_txt)
        if old_imp in new_txt:
            new_txt = new_txt.replace(old_imp, new_imp)
        if new_txt != txt:
            if "field(" in new_txt and "from dataclasses import" in new_txt and re.search(r"from dataclasses import[^\n]*\bfield\b", new_txt) is None:
                new_txt = re.sub(r"(from dataclasses import[^\n]+)", r"\1, field", new_txt, count=1)
            p.write_text(new_txt, encoding="utf-8")

# Patch Lightning >=2.5 strategy import & fair-esm 8M alias in fresh dplm clones (matching repos_cache/dplm)
bp_init = pathlib.Path("$REPO_ROOT/dplm/src/byprot/__init__.py")
if bp_init.exists():
    t = bp_init.read_text(encoding="utf-8")
    t2 = re.sub(r"^import byprot\.datamodules\b", "# import byprot.datamodules", t, flags=re.MULTILINE)
    t2 = re.sub(r"^import byprot\.tasks\b", "# import byprot.tasks", t2, flags=re.MULTILINE)
    if t2 != t:
        bp_init.write_text(t2, encoding="utf-8")

bp_uinit = pathlib.Path("$REPO_ROOT/dplm/src/byprot/utils/__init__.py")
if bp_uinit.exists():
    t = bp_uinit.read_text(encoding="utf-8")
    t2 = re.sub(r"^from \. import strategies\b", "# from . import strategies", t, flags=re.MULTILINE)
    if t2 != t:
        bp_uinit.write_text(t2, encoding="utf-8")

bp_dec = pathlib.Path("$REPO_ROOT/dplm/src/byprot/models/structok/modules/folding_utils/decoder.py")
if bp_dec.exists():
    t = bp_dec.read_text(encoding="utf-8")
    t2 = t.replace('"esm2_8M": partial(load_fn, "esm2_t6_8M_UR50D_500K"),', '"esm2_8M": partial(load_fn, "esm2_t6_8M_UR50D"),')
    if t2 != t:
        bp_dec.write_text(t2, encoding="utf-8")
PY
  "$UV_BIN" venv "$ENV_ROOT/dplm2_env" --python 3.11 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
    "setuptools<81" wheel packaging ninja \
    "torch==2.5.1" --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
    "torch==2.5.1" "transformers>=4.42,<4.49" "accelerate<1.16" peft omegaconf hydra-core lightning pytorch_lightning torchmetrics \
    einops fair-esm fairscale biopython biotite mdtraj ml-collections dm-tree opt_einsum \
    pandas scipy scikit-learn rich tqdm huggingface_hub datasets tmtools modelcif absl-py requests \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" \
    torch-geometric torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html || \
  "$UV_BIN" pip install --python "$ENV_ROOT/dplm2_env/bin/python" --no-build-isolation torch-geometric torch-scatter
  "$ENV_ROOT/dplm2_env/bin/python" - <<PY
import pathlib, re, esm
pat_cfg = re.compile(r"^(\s*[A-Za-z_][A-Za-z0-9_]*\s*:\s*[^=\n]+?=\s*)([A-Za-z_][A-Za-z0-9_]*Config)\(\)\s*(#.*)?$", re.MULTILINE)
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
PY
}

setup_poet2() {
  echo "=== [Env 2/5] Setting up PoET-2 isolated environment ($ENV_ROOT/poet2_env, custom flash-attn) ==="
  if [ ! -d "$REPO_ROOT/PoET-2" ]; then
    git clone --depth 1 https://github.com/OpenProteinAI/PoET-2.git "$REPO_ROOT/PoET-2"
  fi
  python3 - <<PY
import pathlib
p = pathlib.Path("$REPO_ROOT/PoET-2/src/poet_2/models/modules/embedding.py")
if p.exists():
    txt = p.read_text(encoding="utf-8")
    old = "    from flash_attn.layers.rotary import apply_rotary_emb\n\n    FLASH_ROTARY_AVAILABLE = False"
    new = "    from flash_attn.layers.rotary import apply_rotary_emb\n\n    FLASH_ROTARY_AVAILABLE = True"
    if old in txt:
        p.write_text(txt.replace(old, new, 1), encoding="utf-8")
PY
  mkdir -p "$INPUT_ROOT/poet2"
  if [ ! -f "$INPUT_ROOT/poet2/poet-2.ckpt" ]; then
    wget -c "https://zenodo.org/records/16815645/files/poet-2.ckpt?download=1" -O "$INPUT_ROOT/poet2/poet-2.ckpt"
  fi
  "$UV_BIN" venv "$ENV_ROOT/poet2_env" --python 3.10 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/poet2_env/bin/python" \
    "torch==2.6.0" "xformers==0.0.29.post3" \
    --extra-index-url https://download.pytorch.org/whl/cu118
  "$UV_BIN" pip install --python "$ENV_ROOT/poet2_env/bin/python" \
    "https://github.com/OpenProteinAI/flash-attention/releases/download/v2.6.3-alibi-as-bh-bias-16/flash_attn-2.6.3+cu118torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
    "numpy>=2.2.5,<3" "pydantic>=2.11.4,<3" "numba>=0.61.2,<0.62" "tqdm>=4.67.1,<5" "setuptools>=80.9.0,<81" \
    scipy requests
  "$UV_BIN" pip install --python "$ENV_ROOT/poet2_env/bin/python" --no-deps -e "$REPO_ROOT/PoET-2"
}

setup_progen3() {
  echo "=== [Env 3/5] Setting up ProGen3 environment ($ENV_ROOT/progen3_env) ==="
  if [ ! -d "$REPO_ROOT/progen3" ]; then
    git clone --depth 1 https://github.com/Profluent-AI/progen3.git "$REPO_ROOT/progen3"
  fi
  "$UV_BIN" venv "$ENV_ROOT/progen3_env" --python 3.11 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/progen3_env/bin/python" \
    "setuptools<81" wheel packaging ninja einops \
    "torch==2.5.1" "transformers>=4.42,<4.49" tokenizers accelerate tqdm pandas scipy biopython click \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/progen3_env/bin/python" --no-build-isolation \
    "megablocks[gg]==0.7.0"
  "$UV_BIN" pip install --python "$ENV_ROOT/progen3_env/bin/python" --no-deps \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
    MAX_JOBS="$MAX_JOBS" "$UV_BIN" pip install --python "$ENV_ROOT/progen3_env/bin/python" --no-build-isolation \
      "flash-attn==2.7.4.post1"
  "$UV_BIN" pip install --python "$ENV_ROOT/progen3_env/bin/python" --no-deps -e "$REPO_ROOT/progen3"
}

setup_dayhoff() {
  echo "=== [Env 4/5] Setting up Dayhoff environment ($ENV_ROOT/dayhoff_env) ==="
  "$UV_BIN" venv "$ENV_ROOT/dayhoff_env" --python 3.11 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/dayhoff_env/bin/python" \
    "setuptools<81" wheel packaging ninja einops \
    "torch==2.5.1" "transformers~=4.51.3" accelerate tqdm \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/dayhoff_env/bin/python" --no-deps \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" || \
    MAX_JOBS="$MAX_JOBS" "$UV_BIN" pip install --python "$ENV_ROOT/dayhoff_env/bin/python" --no-build-isolation \
      "flash-attn==2.7.4.post1"
  "$UV_BIN" pip install --python "$ENV_ROOT/dayhoff_env/bin/python" --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" \
    "https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
}

setup_lcplm() {
  echo "=== [Env 5/6] Setting up LC-PLM environment ($ENV_ROOT/lcplm_env) ==="
  "$UV_BIN" venv "$ENV_ROOT/lcplm_env" --python 3.11 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/lcplm_env/bin/python" \
    "setuptools<81" wheel packaging ninja einops \
    "torch==2.5.1" "transformers>=4.41,<4.49" tqdm \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/lcplm_env/bin/python" --no-deps \
    "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.5.0.post8/causal_conv1d-1.5.0.post8+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl" \
    "https://github.com/state-spaces/mamba/releases/download/v2.2.4/mamba_ssm-2.2.4+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
}

setup_esm3() {
  echo "=== [Env 6/6] Setting up ESM-3 Open environment ($ENV_ROOT/esm3_env) ==="
  "$UV_BIN" venv "$ENV_ROOT/esm3_env" --python 3.12 --clear
  "$UV_BIN" pip install --python "$ENV_ROOT/esm3_env/bin/python" \
    "setuptools<81" wheel packaging \
    "torch==2.5.1" "torchvision==0.20.1" \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/esm3_env/bin/python" \
    "torch==2.5.1" "torchvision==0.20.1" \
    "transformers>=4.42,<4.48.2" einops "biotite>=1.0.0,<2" msgpack-numpy \
    biopython scikit-learn scipy brotli attrs pandas cloudpathlib httpx tenacity \
    zstd ipywidgets py3dmol pydssp boto3 pygtrie dna_features_viewer ipython \
    huggingface_hub safetensors "accelerate<1.16" tqdm \
    --extra-index-url https://download.pytorch.org/whl/cu124
  "$UV_BIN" pip install --python "$ENV_ROOT/esm3_env/bin/python" --no-deps "esm==3.2.3"
}

case "$TARGET" in
  all)
    setup_dplm2
    setup_poet2
    setup_progen3
    setup_dayhoff
    ;;
  dplm2)   setup_dplm2 ;;
  poet2)   setup_poet2 ;;
  progen3) setup_progen3 ;;
  dayhoff) setup_dayhoff ;;
  lcplm)   setup_lcplm ;;
  esm3)    setup_esm3 ;;
  *)
    echo "Unknown target '$TARGET'. Use: all | dplm2 | poet2 | progen3 | dayhoff | lcplm | esm3"
    exit 2
    ;;
esac

echo "=== Wave 4 environment setup ($TARGET) complete ==="
