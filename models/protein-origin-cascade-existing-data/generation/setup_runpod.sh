#!/usr/bin/env bash
set -euo pipefail

# Run in a CUDA-enabled PyTorch image. Keep the image's CUDA-matched torch;
# SaProt's historical requirements file pins an older CUDA/PyTorch stack.
ROOT="${1:-/workspace/inverse_folding_refresh_20261213}"
mkdir -p "$ROOT"

if [ ! -d "$ROOT/ProteinMPNN/.git" ]; then
  git clone https://github.com/dauparas/ProteinMPNN.git "$ROOT/ProteinMPNN"
fi
git -C "$ROOT/ProteinMPNN" checkout 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57
if [ ! -d "$ROOT/SaProt/.git" ]; then
  git clone https://github.com/westlake-repl/SaProt.git "$ROOT/SaProt"
fi

python -m pip install --upgrade pip
python -m pip install \
  "huggingface_hub==0.25.2" "transformers==4.41.2" "tokenizers==0.19.1" "fair-esm==2.0.0" \
  "pytorch-lightning==2.5.5" "torchmetrics==1.6.3" "easydict==1.10" \
  "biopython==1.85" "scipy==1.14.1" "peft==0.10.0" "lmdb==1.5.1" \
  "pandas==2.2.3" "numpy==1.26.4" "requests" "protobuf>=3.20,<4"

if [ ! -x "$ROOT/SaProt/bin/foldseek" ]; then
  mkdir -p "$ROOT/.foldseek-download" "$ROOT/SaProt/bin"
  curl --proto '=https' -fsSL \
    https://github.com/steineggerlab/foldseek/releases/download/10-941cd33/foldseek-linux-avx2.tar.gz \
    -o "$ROOT/.foldseek-download/foldseek.tar.gz"
  tar -xzf "$ROOT/.foldseek-download/foldseek.tar.gz" -C "$ROOT/.foldseek-download"
  install -m 755 "$ROOT/.foldseek-download/foldseek/bin/foldseek" "$ROOT/SaProt/bin/foldseek"
fi

python - <<'PY'
import torch
assert torch.cuda.is_available(), 'CUDA is not visible to this container'
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'device', torch.cuda.get_device_name(0))
PY
test -x "$ROOT/SaProt/bin/foldseek"
"$ROOT/SaProt/bin/foldseek" version
echo "Ready at $ROOT"
