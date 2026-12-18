#!/usr/bin/env bash
# One-time setup ON THE BOARD (Metis Dev System / Portenta X8, Ubuntu 22.04 + Voyager SDK).
#
#   VOYAGER_VENV=~/voyager-sdk/venv bash board_setup.sh      (install_rtlsdr.sh must be next to it)
#
# - installs the RTL-SDR Blog driver (install_rtlsdr.sh)
# - installs the demo's Python dependencies into the Voyager SDK venv, including
#   onnxruntime so the CNN can also run on the board's CPU (--device cpu)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VOYAGER_VENV:-$HOME/voyager-sdk/venv}"

bash "$HERE/install_rtlsdr.sh"
sudo apt-get install -y rsync

echo "== Python packages in the Voyager venv ($VENV)"
[[ -x "$VENV/bin/python" ]] || { echo "Voyager venv not found at $VENV (set VOYAGER_VENV)" >&2; exit 1; }
"$VENV/bin/python" -m pip install "pyrtlsdr>=0.3.0" "pyzmq>=25" "fastapi>=0.110" "uvicorn[standard]>=0.29" "numpy>=1.24"
"$VENV/bin/python" -m pip install "onnxruntime>=1.17" \
  || echo "WARNING: onnxruntime not installed - only --device metis will work on the board"

echo "== checks"
"$VENV/bin/python" -c "import axelera.runtime; print('axelera.runtime OK')" || echo "WARNING: axelera.runtime not importable"
echo "Done. Log out and in again (plugdev group), then run deploy/deploy.sh from your PC."
