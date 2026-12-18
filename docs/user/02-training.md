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

`run_all.sh` is two scripts in a row: **`training/prepare.sh`** needs internet but no GPU, and
**`training/train_job.sh`** needs the GPU. On an [HPC cluster](#on-an-hpc-cluster-slurm) you run
them separately. Together they do these steps (each script also works on its own, see `--help`):

| Step | Script | Takes |
|---|---|---|
| *prepare.sh:* | | |
| Create `.venv-train` with CUDA PyTorch | `training/setup_env.sh` | ~5 min |
| Download `LOFAR_Full_RFI_dataset.pkl` (10 GB) from Zenodo, verify MD5 | `training/download_dataset.sh` | depends on your connection; resumes if interrupted |
| Check shapes and value ranges | `training/inspect_dataset.py` | seconds |
| Download the ImageNet encoder weights into the cache | `training/model.py` | seconds |
| Write calibration and replay subsets | `training/make_subsets.py` | ~2 min |
| *train_job.sh:* | | |
| Train | `training/train.py` | from roughly half an hour to several hours, depending on GPU and batch size. Early stopping usually ends it well before 110 epochs. |
| Evaluate on the hand-labelled test set | `training/evaluate.py` | ~2 min |
| Export to ONNX and check against PyTorch | `training/export_onnx.py` | <1 min |

Options:

```bash
CUDA=cu126 training/run_all.sh      # force a PyTorch wheel index (default: chosen from the driver's CUDA version)
PYTHON=python3.12 training/run_all.sh   # Python for .venv-train (default: 3.12 if available)
SKIP_SETUP=1 training/run_all.sh    # reuse an existing .venv-train
EXTRA="--no-compile" training/run_all.sh   # extra train.py flags, e.g. if torch.compile fails
BATCH=24 training/run_all.sh        # batch size (default: from GPU memory, 96 on >= 40 GB as in the thesis)
RESUME=none training/run_all.sh     # start training over instead of continuing checkpoints/last.pth
PATIENCE=20 training/run_all.sh     # early stopping after 20 epochs without improvement (default 5); 0 = off
```

Follow progress in the console, or in `checkpoints/train_log.csv` (one line per epoch with loss,
validation AUROC/AUPRC/F1 and seconds).

**Interrupting is safe.** After every epoch the complete training state is saved in
`checkpoints/last.pth`. Run the same command again to continue where it stopped. When training
has finished, a new run skips straight to evaluation. To start over, use `RESUME=none` or delete
`checkpoints/`.

**Early stopping.** Training stops when the validation score (0.2·AUROC + 0.4·AUPRC + 0.4·F1)
has not improved for `PATIENCE` epochs (default 5, as in the thesis). The epoch scores are noisy,
so this can stop while the learning rate is still high, long before the 110 epochs. To give it
more time, use `PATIENCE=20`, or `PATIENCE=0` to train all epochs. A run that has already
stopped early does not have to start over: run it again with a higher `PATIENCE`, and it
continues from `checkpoints/last.pth` where it stopped, then evaluates and exports the new best
model.

By hand:

```bash
source .venv-train/bin/activate
python training/train.py --resume auto --batch-size 24      # or --resume checkpoints/epoch_012.pth
```

## On an HPC cluster (Slurm)

Typical setup: the login node (frontend) has internet but no GPU, and the GPU nodes have no
internet. Clone the repository on a shared file system (home or project directory) that both
can see.

**1. On the frontend**, from the repository root. This creates the environment with a CUDA
build of PyTorch, downloads the dataset, caches the encoder weights and writes the subsets:

```bash
FOR_GPU=1 training/prepare.sh
```

`FOR_GPU=1` is needed because the frontend has no GPU: without it you get the CPU build. The
default build (`cu126`) works on GPU nodes whose driver supports CUDA 12 or newer. Check
`nvidia-smi` on a GPU node, and use `FOR_GPU=1 CUDA=cu118` for CUDA 11 drivers. If the dataset
should go on a scratch file system, use `DATA_DIR=/scratch/$USER/rfi FOR_GPU=1 training/prepare.sh`
and pass `DATA=/scratch/$USER/rfi/dataset.pkl` when you submit.

**2. Adapt the job script** to your site, if needed: `training/slurm/train.sbatch` asks for 1 GPU,
8 CPUs and 4 hours (on an H100 an epoch takes about 35 s, so a full run is about an hour; if
time runs out, submitting again resumes from `last.pth`). Memory is the cluster's default: the
dataset is memory-mapped, so a few GB are enough. Add `--mem=32G` to cache the whole dataset in
RAM. The script uses partition `gpu_h100`: change that line to your cluster's GPU partition, or
override it with `sbatch --partition=...`. For an account, remove one `#` from that line, or pass
`--account` to `sbatch`.

**3. Submit** from the repository root:

```bash
sbatch training/slurm/train.sbatch
sbatch --partition=gpu --account=myproject --time=08:00:00 training/slurm/train.sbatch
STAGE=1 BATCH=48 sbatch training/slurm/train.sbatch    # variables of train_job.sh are passed on
PATIENCE=20 sbatch training/slurm/train.sbatch         # continue a run that stopped early
squeue --me                                            # state
tail -f slurm-rfi-train-<jobid>.out                    # progress
```

The job checks first that it really got a usable GPU, and stops with exit code 3 and an
explanation if not. It chooses the batch size from the GPU memory and the number of DataLoader
workers from `--cpus-per-task`. It loads the encoder weights from the cache, with no internet
needed. Then it trains, evaluates and exports to `artifacts/`, as `run_all.sh` does.

- **Time limit:** training saves its state after every epoch. Submit the same job again to
  continue. To queue the follow-up right away:
  `sbatch --dependency=afterany:<jobid> training/slurm/train.sbatch`. A job submitted after
  training finished only re-runs evaluation and export.
- **`STAGE=1`** copies the dataset to the node's local disk (`$SLURM_TMPDIR` or `$TMPDIR`)
  before training, and deletes it afterwards. The dataset is read at random during training,
  which is faster from a local disk than from a parallel file system.
- **`torch.compile`** (Triton) needs the Python development headers and a C compiler on the
  GPU node. If they are missing, training says so and runs without compilation, which is a bit
  slower but gives the same result. See [troubleshooting](troubleshooting.md) to enable it.
  `EXTRA="--no-compile"` skips the attempt.
- The Python environment, the Hugging Face cache (`~/.cache/huggingface`, or `$HF_HOME`) and
  the repository must be on file systems the GPU nodes can read.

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
