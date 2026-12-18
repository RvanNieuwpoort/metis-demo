#!/usr/bin/env bash
# Everything before training that needs internet but no GPU:
# environment -> dataset -> checks -> pretrained encoder weights -> calibration/replay subsets.
#
#   training/prepare.sh                  # part 1 of training/run_all.sh
#   FOR_GPU=1 training/prepare.sh        # HPC frontend without GPU; then: sbatch training/slurm/train.sbatch
#
# Environment variables: SKIP_SETUP=1 (reuse .venv-train), FOR_GPU, CUDA, PYTHON (see setup_env.sh),
# DATA_DIR (download directory, default data/), ART (output directory, default artifacts/).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_DIR="${DATA_DIR:-data}"
ART="${ART:-artifacts}"

[[ -n "${SKIP_SETUP:-}" ]] || training/setup_env.sh
[[ -x .venv-train/bin/python ]] || { echo "no .venv-train: run training/setup_env.sh" >&2; exit 1; }
source .venv-train/bin/activate

[[ -f "$DATA_DIR/dataset.pkl" ]] || training/download_dataset.sh "$DATA_DIR"

echo "== inspect dataset"
python training/inspect_dataset.py --data "$DATA_DIR/dataset.pkl"

echo "== pretrained encoder weights"
# downloaded into the Hugging Face cache (\$HF_HOME, default ~/.cache/huggingface), so GPU
# nodes without internet access can load them
(cd training && python -c "from model import build_model; build_model(pretrained=True); print('cached')")

echo "== calibration + replay subsets"
python training/make_subsets.py --data "$DATA_DIR/dataset.pkl" --out "$ART"

echo
echo "Preparation done. Next: training/train_job.sh here, or on a cluster:"
echo "    sbatch training/slurm/train.sbatch"
