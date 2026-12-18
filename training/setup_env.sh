#!/usr/bin/env bash
# Create the training environment (.venv-train) on Linux, with or without an NVIDIA GPU.
#
#   training/setup_env.sh                 # picks the PyTorch build that matches your driver
#   CUDA=cu126 training/setup_env.sh      # force a wheel index (cu118, cu126, cu128, cu130, cpu)
#   PYTHON=python3.12 training/setup_env.sh
#   FOR_GPU=1 training/setup_env.sh       # no GPU here, but training runs on GPU nodes later
#                                         # (HPC frontend): installs the cu126 build
#
# Uses uv if available (fast), otherwise python -m venv + pip. Creates .venv-train/ in the repo
# root; an existing .venv-train is reused (delete it to start from scratch).
set -euo pipefail
cd "$(dirname "$0")/.."
VENV=.venv-train

fail() {
  echo >&2
  echo "ERROR: $*" >&2
  echo "The environment in $VENV is incomplete. Fix the cause and run training/setup_env.sh again" >&2
  echo "(rm -rf $VENV first to start from scratch)." >&2
  exit 1
}

# --- which PyTorch build -------------------------------------------------------------------
# PyTorch wheels bring their own CUDA runtime; they only need a new-enough NVIDIA *driver*.
#   driver CUDA >= 13.0 -> cu130     driver CUDA 12.x -> cu126     11.x -> cu118 (Python <= 3.13)
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  drv_cuda=$(nvidia-smi | grep -o 'CUDA Version: *[0-9]*\.[0-9]*' | grep -o '[0-9]*\.[0-9]*' || true)
  major=${drv_cuda%%.*}
  if [[ -z "${CUDA:-}" ]]; then
    if   [[ "${major:-0}" -ge 13 ]]; then CUDA=cu130
    elif [[ "${major:-0}" -ge 12 ]]; then CUDA=cu126
    elif [[ "${major:-0}" -ge 11 ]]; then CUDA=cu118
    else fail "could not read the driver's CUDA version from nvidia-smi; set CUDA=cu126 (or cu118 for old drivers)"
    fi
  fi
  echo "Driver supports CUDA ${drv_cuda:-?}: using PyTorch wheels from index '$CUDA'"
elif [[ -n "${FOR_GPU:-}" ]]; then
  # e.g. an HPC frontend: no GPU here, the environment is used on GPU nodes
  CUDA="${CUDA:-cu126}"
  echo "No GPU here, FOR_GPU set: installing PyTorch from index '$CUDA' for the GPU nodes" \
       "(cu126 needs a driver with CUDA >= 12 there; check nvidia-smi on a GPU node," \
       "use CUDA=cu118 for CUDA 11 drivers)."
else
  # no NVIDIA GPU: the CPU build of PyTorch is ~10x smaller than the CUDA one
  CUDA="${CUDA:-cpu}"
  echo "No NVIDIA GPU found: installing the CPU build of PyTorch (training will be slow," \
       "see docs/user/02-training.md#training-on-a-cpu). For GPU nodes: FOR_GPU=1." >&2
fi

# --- which Python --------------------------------------------------------------------------
# 3.12 has the widest wheel support; uv downloads it if needed.
if command -v uv >/dev/null; then
  PYV="${PYTHON:-3.12}"
  [[ -x "$VENV/bin/python" ]] || uv venv --python "${PYV#python}" "$VENV" || fail "uv venv failed"
  PIP="uv pip install --python $VENV/bin/python"
else
  if [[ -z "${PYTHON:-}" ]]; then
    for p in python3.12 python3.13 python3.11 python3.14 python3.10 python3; do
      command -v "$p" >/dev/null && { PYTHON=$p; break; }
    done
  fi
  echo "Using $PYTHON ($("$PYTHON" -V 2>&1))"
  if [[ ! -x "$VENV/bin/python" ]]; then
    "$PYTHON" -m venv "$VENV" \
      || fail "could not create a venv. On Debian/Ubuntu: sudo apt install python3-venv (or install uv: https://docs.astral.sh/uv/)"
  fi
  "$VENV/bin/python" -m pip --version >/dev/null 2>&1 \
    || fail "$VENV has no pip (python3-venv missing?). rm -rf $VENV; sudo apt install python3-venv"
  "$VENV/bin/python" -m pip install --upgrade pip
  PIP="$VENV/bin/python -m pip install"
fi
echo "Environment Python: $("$VENV/bin/python" -V 2>&1)"

# --- packages ------------------------------------------------------------------------------
# torch from the chosen wheel index first, so the [train] extra does not pull another build
$PIP torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA}" \
  || fail "no PyTorch build in index '$CUDA' for $("$VENV/bin/python" -V 2>&1). Try another index (CUDA=cu126 / cu130 / cpu) or Python (PYTHON=python3.12)."
$PIP -e ".[train]" || fail "installing the training dependencies failed (see above)"

"$VENV/bin/python" - <<'PY' || fail "the installed packages do not import (see above)"
import torch, segmentation_models_pytorch as smp
print("torch", torch.__version__, "CUDA available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("segmentation_models_pytorch", smp.__version__)
import os, sysconfig
if torch.version.cuda and not torch.cuda.is_available() and not os.environ.get("FOR_GPU"):
    print("WARNING: this is a CUDA build of PyTorch but no GPU is usable; check the driver.")
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    print(f"NOTE: this Python has no development headers ({inc}/Python.h), so torch.compile\n"
          "      (Triton) cannot be used: training runs without it, somewhat slower. To enable\n"
          "      it, install python3-devel / python3-dev, or install uv and re-create the\n"
          "      environment (rm -rf .venv-train): curl -LsSf https://astral.sh/uv/install.sh | sh")
PY
echo
echo "Environment ready. Before running training scripts by hand:"
echo "    source $VENV/bin/activate"
