#!/usr/bin/env bash
# Full training run on one machine: environment -> dataset -> train -> evaluate -> export.
#
#   training/run_all.sh                      # defaults (thesis recipe; batch size from GPU memory)
#   BATCH=24 training/run_all.sh             # force a batch size
#   SKIP_SETUP=1 training/run_all.sh         # environment already exists
#
# = training/prepare.sh (no GPU needed) + training/train_job.sh (GPU). On an HPC cluster run
# the first on the frontend and submit the second: see training/slurm/train.sbatch.
# Training resumes from checkpoints/last.pth if present (RESUME=none to start over).
#
# Result: artifacts/ with mobilenet_final.onnx, metrics.json, examples/,
# calib_subset.npz and replay_test.npz. Copy that directory to models/ on the
# machine where you compile (see docs/user/02-training.md).
set -euo pipefail
cd "$(dirname "$0")/.."
training/prepare.sh
training/train_job.sh
