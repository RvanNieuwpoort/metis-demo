#!/usr/bin/env bash
# The GPU part of training: train (resumable) -> evaluate -> export ONNX -> artifacts/.
# Needs training/prepare.sh first (environment, dataset, cached encoder weights, subsets).
#
#   training/train_job.sh                       # part 2 of training/run_all.sh
#   sbatch training/slurm/train.sbatch          # the same as a Slurm job
#
# Environment variables:
#   DATA        dataset pickle (default data/dataset.pkl)
#   BATCH       batch size (default: from GPU memory, 96 for >= 40 GB as in the thesis)
#   WORKERS     DataLoader workers (default: Slurm CPUs - 1, max 8; else 2)
#   PATIENCE    stop after this many epochs without improvement (default 5, as in the thesis);
#               0 = train all epochs. A higher value also continues a run that stopped early.
#   EXTRA       extra train.py flags, e.g. "--no-compile" or "--epochs 50"
#   RESUME      auto (default: continue from checkpoints/last.pth if present) or none
#   STAGE=1     copy the dataset to node-local disk ($SLURM_TMPDIR / $TMPDIR) first; faster
#               than reading it from a network file system during training
#   REQUIRE_GPU=1  stop if no CUDA GPU is usable (set by the Slurm script)
#   CKPT, ART   checkpoint and artifact directories (default checkpoints/, artifacts/)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-data/dataset.pkl}"
CKPT="${CKPT:-checkpoints}"
ART="${ART:-artifacts}"
EXTRA="${EXTRA:-}"
RESUME="${RESUME:-auto}"

[[ -x .venv-train/bin/python ]] || { echo "no .venv-train: run training/prepare.sh first" >&2; exit 1; }
source .venv-train/bin/activate
[[ -e "$DATA" ]] || { echo "dataset $DATA not found: run training/prepare.sh first" >&2; exit 1; }

echo "== preflight"
# GPU, its memory, and whether the encoder weights load without internet
GPU_GB=0; OFFLINE_OK=0
read -r GPU_GB OFFLINE_OK < <(cd training && python - <<'PY'
import os, sys, torch
os.environ["HF_HUB_OFFLINE"] = "1"
ok = 1
try:
    from model import build_model
    build_model(pretrained=True)
except Exception as e:  # noqa: BLE001
    ok = 0
    print(f"encoder weights not in the local cache ({type(e).__name__})", file=sys.stderr)
print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, GPU usable: "
      f"{torch.cuda.is_available()}", file=sys.stderr)
gb = 0
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory // 2**30
    print(f"GPU: {p.name}, {gb} GB", file=sys.stderr)
print(gb, ok)
PY
) || true
if [[ "$GPU_GB" == 0 ]]; then
  if [[ -n "${REQUIRE_GPU:-}" ]]; then
    echo "ERROR: no usable CUDA GPU. Did the job get one (--gres=gpu:1)? Was .venv-train set up" \
         "with a CUDA build (FOR_GPU=1 training/setup_env.sh)? Driver too old (try CUDA=cu118)?" >&2
    nvidia-smi >&2 2>/dev/null || echo "(nvidia-smi not available)" >&2
    exit 3
  fi
  echo "WARNING: no GPU, training on the CPU (slow; docs/user/02-training.md#training-on-a-cpu)" >&2
fi
if [[ "$OFFLINE_OK" == 1 ]]; then
  export HF_HUB_OFFLINE=1   # cached: never touch the network (compute nodes are often offline)
else
  echo "WARNING: encoder weights not cached; this needs internet now (run training/prepare.sh first)" >&2
fi

if [[ -z "${BATCH:-}" ]]; then
  if   (( GPU_GB >= 40 )); then BATCH=96
  elif (( GPU_GB >= 22 )); then BATCH=48
  elif (( GPU_GB >= 15 )); then BATCH=32
  elif (( GPU_GB >= 10 )); then BATCH=24
  elif (( GPU_GB >= 1 ));  then BATCH=16
  else BATCH=8
  fi
fi
if [[ -z "${WORKERS:-}" ]]; then
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    WORKERS=$(( SLURM_CPUS_PER_TASK - 1 )); (( WORKERS > 8 )) && WORKERS=8; (( WORKERS < 1 )) && WORKERS=1
  else
    WORKERS=2
  fi
fi
echo "batch size $BATCH, $WORKERS DataLoader workers, early-stopping patience ${PATIENCE:-5 (default)}"

if [[ -n "${STAGE:-}" ]]; then
  STAGE_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
  need=$(stat -L -c %s "$DATA")
  free=$(df --output=avail -B1 "$STAGE_DIR" | tail -1)
  if (( free > need + 2 * 2**30 )); then
    echo "== staging dataset to $STAGE_DIR"
    cp -L "$DATA" "$STAGE_DIR/rfi_dataset.pkl"
    DATA="$STAGE_DIR/rfi_dataset.pkl"
    trap 'rm -f "$STAGE_DIR/rfi_dataset.pkl"' EXIT   # do not leave 10 GB behind
  else
    echo "WARNING: not enough space in $STAGE_DIR to stage the dataset; reading it in place" >&2
  fi
fi

echo "== train"
train_flags=()
[[ "$RESUME" == none ]] || train_flags=(--resume "$RESUME")
[[ -z "${PATIENCE:-}" ]] || train_flags+=(--patience "$PATIENCE")
# shellcheck disable=SC2086  # EXTRA is a list of flags
python training/train.py --data "$DATA" --out "$CKPT" --batch-size "$BATCH" --workers "$WORKERS" \
  "${train_flags[@]}" $EXTRA
echo "== evaluate"
python training/evaluate.py --checkpoint "$CKPT/best.pth" --data "$DATA" --out "$ART"
echo "== export ONNX"
python training/export_onnx.py --checkpoint "$CKPT/best.pth" --out "$ART/mobilenet_final.onnx"
cp "$CKPT/best.pth" "$CKPT/train_log.csv" "$ART/"

echo
echo "Done. Artifacts:"
ls -la "$ART"
cat "$ART/metrics.json"
echo
echo "Next: copy $ART/* into models/ on your compile machine, e.g."
echo "  rsync -av $ART/ <you>@<pc>:<repo>/models/"
