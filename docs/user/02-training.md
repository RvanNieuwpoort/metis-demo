# 2. Training the model (on a GPU machine)

The segmentation model is trained on real LOFAR data. Training is best done on an **NVIDIA
GPU**: a workstation, a cluster node, or a cloud VM. A CPU also works but is much slower (see
[training on a CPU](#training-on-a-cpu)). Your laptop and the board only need the results,
which come to about 140 MB.

## Requirements

| | Minimum | Notes |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM | The thesis recipe uses batch size 96, which needs a large GPU (about 40 GB or more). Use `BATCH=16`–`32` on 8–24 GB cards. |
| RAM | 8 GB (16 GB comfortable) | The 10 GB dataset is memory-mapped: samples are read from disk as needed. More free RAM lets the OS cache more of it. `--in-memory` loads it all, the thesis way, and needs ~13 GB free. |
| Disk | 30 GB free, SSD | dataset 10 GB + checkpoints + environment. Under WSL, keep it in the Linux file system, not `/mnt/c`. |
| Software | Linux, NVIDIA driver, Python 3.10+, git, curl | `uv` is used if installed (faster) |

## One command

```bash
git clone <this repo> rfi-demo && cd rfi-demo
training/run_all.sh                 # or: BATCH=24 training/run_all.sh
```

`run_all.sh` runs these steps (each script also works on its own, see `--help`):

| Step | Script | Takes |
|---|---|---|
| Create `.venv-train` with CUDA PyTorch | `training/setup_env.sh` | ~5 min |
| Download `LOFAR_Full_RFI_dataset.pkl` (10 GB) from Zenodo, verify MD5 | `training/download_dataset.sh` | depends on your connection; resumes if interrupted |
| Check shapes and value ranges | `training/inspect_dataset.py` | seconds |
| Train | `training/train.py` | from roughly half an hour to several hours, depending on GPU and batch size. Early stopping usually ends it well before 110 epochs. |
| Evaluate on the hand-labelled test set | `training/evaluate.py` | ~2 min |
| Export to ONNX and check against PyTorch | `training/export_onnx.py` | <1 min |
| Write calibration and replay subsets | `training/make_subsets.py` | ~2 min |

Options:

```bash
CUDA=cu126 training/run_all.sh      # force a PyTorch wheel index (default: chosen from the driver's CUDA version)
PYTHON=python3.12 training/run_all.sh   # Python for .venv-train (default: 3.12 if available)
SKIP_SETUP=1 training/run_all.sh    # reuse an existing .venv-train
EXTRA="--no-compile" training/run_all.sh   # extra train.py flags, e.g. if torch.compile fails
```

Follow progress in the console, or in `checkpoints/train_log.csv` (one line per epoch with loss,
validation AUROC/AUPRC/F1 and seconds).

To interrupt and continue later:

```bash
source .venv-train/bin/activate
python training/train.py --resume checkpoints/epoch_012.pth --batch-size 24
```

## Training on a CPU

`train.py` uses the CPU automatically when there is no NVIDIA GPU. It works, but expect about
0.7 s per training image on a 4-core laptop. That is roughly 1–1.5 h per epoch, against minutes
on a GPU. A shorter schedule from the ImageNet-pretrained encoder gives a usable demo model in
about a day:

```bash
EXTRA="--no-compile --epochs 15 --warmup-epochs 2 --patience 3 --metric-bins 200" \
  BATCH=8 WORKERS=2 training/run_all.sh
```

Add `--limit 2000` to `EXTRA` to train on the first 2000 spectrograms only: about twice as fast,
at some cost in quality. Without an NVIDIA GPU, `setup_env.sh` installs the CPU build of
PyTorch, which is a much smaller download.

To run single steps by hand, activate the training environment first. The demo's `.venv` has
no PyTorch:

```bash
training/setup_env.sh                # once
source .venv-train/bin/activate
python training/train.py --no-compile --epochs 15 --warmup-epochs 2 --batch-size 8
```

## Result

`artifacts/` contains:

| File | Used for |
|---|---|
| `mobilenet_final.onnx` | compiling for the Metis; running the CNN on a CPU (`--device cpu`) |
| `calib_subset.npz` | int8 calibration during compilation (200 training spectrograms) |
| `replay_test.npz` | the demo's *replay* source (LOFAR data with expert ground truth), and model checks |
| `metrics.json` | AUROC / AUPRC / F1 on the validation and test halves |
| `examples/*.png` | input / ground truth / prediction examples, for a quick visual check |
| `best.pth`, `train_log.csv` | PyTorch checkpoint and training log (keep them for fine-tuning) |

A good model has a test F1 clearly above 0.5 and AUPRC close to the thesis values. Check the
examples: the predicted masks should look like the ground truth.

## Copy the results back

Copy the artifacts into `models/` of the repository on the machine where you compile (step 3),
for example your PC:

```bash
rsync -av <gpu-machine>:rfi-demo/artifacts/ models/
```

Next: [compile for the Metis](03-compiling.md).

Troubleshooting: [training problems](troubleshooting.md#training).
