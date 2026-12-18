#!/usr/bin/env bash
# Compile models/mobilenet_final.onnx for the Metis -> models/rfi_unet/
#
# Two ways to get a Voyager SDK compiler environment (same version as the board!):
#
#   1. Native: you installed the Voyager SDK (./install.sh --all) and activated its venv:
#        source ~/voyager-sdk/venv/bin/activate
#        compile/compile.sh
#
#   2. Docker (e.g. on Ubuntu releases the SDK does not support):
#        VOYAGER_VERSION=v1.5 compile/compile.sh --docker
#      builds compile/Dockerfile once (image voyager-compiler:<version>) and runs in it.
#
# Extra arguments are passed to compile.py (see python compile/compile.py --help).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--docker" ]]; then
  shift
  VERSION="${VOYAGER_VERSION:?set VOYAGER_VERSION to the Voyager SDK version on the board, e.g. v1.5}"
  IMAGE="voyager-compiler:${VERSION}"
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Building $IMAGE (one-time, takes a while)..."
    docker build --build-arg VOYAGER_VERSION="$VERSION" -t "$IMAGE" compile/
  fi
  exec docker run --rm -it -v "$PWD":/work -w /work --user "$(id -u):$(id -g)" \
    -e HOME=/tmp "$IMAGE" python compile/compile.py "$@"
fi

if ! python -c "import axelera.compiler" 2>/dev/null; then
  echo "The Voyager SDK compiler is not importable. Activate the Voyager venv first" >&2
  echo "(source <voyager-sdk>/venv/bin/activate) or use: compile/compile.sh --docker" >&2
  exit 1
fi
for f in models/mobilenet_final.onnx models/calib_subset.npz; do
  [[ -f "$f" ]] || { echo "missing $f - copy the training artifacts into models/ first" >&2; exit 1; }
done
python compile/compile.py "$@"
