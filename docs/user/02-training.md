# 2. Training the model (on a GPU machine)

The segmentation model is trained on real LOFAR data. Training needs an **NVIDIA GPU**. Use any
Linux machine that has one: a workstation, a cluster node, or a cloud VM. Your laptop and the
board only need the results, which come to about 140 MB.

## Requirements

| | Minimum | Notes |
|---|---|---|
| GPU | NVIDIA, 8 GB VRAM | The thesis recipe uses batch size 96, which needs a large GPU (about 40 GB or more). Use `BATCH=16`–`32` on 8–24 GB cards. |
| RAM | **32 GB** | The dataset is one 10 GB pickle that is loaded into memory |
| Disk | 30 GB free | dataset 10 GB + checkpoints + environment |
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
| Check RAM, shapes and value ranges | `training/inspect_dataset.py` | ~2 min (loads the pickle) |
| Train | `training/train.py` | from roughly half an hour to several hours, depending on GPU and batch size. Early stopping usually ends it well before 110 epochs. |
| Evaluate on the hand-labelled test set | `training/evaluate.py` | ~2 min |
| Export to ONNX and check against PyTorch | `training/export_onnx.py` | <1 min |
| Write calibration and replay subsets | `training/make_subsets.py` | ~2 min |

Options:

```bash
CUDA=cu121 training/run_all.sh      # PyTorch wheel index matching your CUDA driver (default cu124)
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
