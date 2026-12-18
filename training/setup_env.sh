#!/usr/bin/env bash
# Create the training environment (.venv-train) on Linux, with or without an NVIDIA GPU.
#
#   training/setup_env.sh                 # CUDA 12.4 wheels with a GPU, CPU wheels without
#   CUDA=cu121 training/setup_env.sh      # other wheel index (cu118, cu121, cu124, cu126, cpu, ...)
#
# Uses uv if available (fast), otherwise python3 -m venv + pip. Creates .venv-train/ in the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3.11}"
VENV=.venv-train

if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  CUDA="${CUDA:-cu124}"
else
  # no NVIDIA GPU: the CPU build of PyTorch is ~10x smaller than the CUDA one
  CUDA="${CUDA:-cpu}"
  echo "No NVIDIA GPU found: installing the CPU build of PyTorch (training will be slow," \
       "see docs/user/02-training.md#training-on-a-cpu)." >&2
fi

if command -v uv >/dev/null; then
  uv venv --python "${PY#python}" "$VENV"
  PIP="uv pip install --python $VENV/bin/python"
else
  command -v "$PY" >/dev/null || PY=python3
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  PIP="$VENV/bin/python -m pip install"
fi

# torch from the chosen wheel index first, so the [train] extra does not pull another build
$PIP torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA}"
$PIP -e ".[train]"

"$VENV/bin/python" - <<'PY'
import torch, segmentation_models_pytorch as smp
print("torch", torch.__version__, "CUDA available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("segmentation_models_pytorch", smp.__version__)
PY
echo "Environment ready: source $VENV/bin/activate"
