#!/usr/bin/env bash
# Full training run on a GPU machine: environment -> dataset -> train -> evaluate -> export.
#
#   training/run_all.sh                      # defaults (thesis recipe, batch 96)
#   BATCH=24 training/run_all.sh             # smaller GPU
#   SKIP_SETUP=1 training/run_all.sh         # environment already exists
#
# Result: artifacts/ with mobilenet_final.onnx, metrics.json, examples/,
# calib_subset.npz and replay_test.npz. Copy that directory to models/ on the
# machine where you compile (see docs/user/02-training.md).
set -euo pipefail
cd "$(dirname "$0")/.."
BATCH="${BATCH:-96}"
WORKERS="${WORKERS:-2}"
EXTRA="${EXTRA:-}"

[[ -n "${SKIP_SETUP:-}" ]] || training/setup_env.sh
[[ -x .venv-train/bin/python ]] || { echo "no .venv-train: run training/setup_env.sh" >&2; exit 1; }
source .venv-train/bin/activate

[[ -f data/dataset.pkl ]] || training/download_dataset.sh data

echo "== 1/5 inspect dataset"
python training/inspect_dataset.py --data data/dataset.pkl
echo "== 2/5 train"
python training/train.py --data data/dataset.pkl --out checkpoints --batch-size "$BATCH" --workers "$WORKERS" $EXTRA
echo "== 3/5 evaluate"
python training/evaluate.py --checkpoint checkpoints/best.pth --data data/dataset.pkl --out artifacts
echo "== 4/5 export ONNX"
python training/export_onnx.py --checkpoint checkpoints/best.pth --out artifacts/mobilenet_final.onnx
echo "== 5/5 calibration + replay subsets"
python training/make_subsets.py --data data/dataset.pkl --out artifacts
cp checkpoints/best.pth checkpoints/train_log.csv artifacts/

echo
echo "Done. Artifacts:"
ls -la artifacts
cat artifacts/metrics.json
echo
echo "Next: copy artifacts/* into models/ on your compile machine, e.g."
echo "  rsync -av artifacts/ <you>@<pc>:<repo>/models/"
