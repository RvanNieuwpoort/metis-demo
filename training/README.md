# Training kit

Trains the U-Net/MobileNetV2 RFI segmentation model on the LOFAR dataset, on any Linux machine
with an NVIDIA GPU. Full guide: [docs/user/02-training.md](../docs/user/02-training.md).
Model details: [docs/dev/model.md](../docs/dev/model.md).

```bash
git clone <this repo> rfi-demo && cd rfi-demo
training/run_all.sh            # one machine with a GPU (batch size chosen from GPU memory)
# -> artifacts/: mobilenet_final.onnx, calib_subset.npz, replay_test.npz, metrics.json, examples/

# HPC cluster: frontend (internet, no GPU), then a Slurm job on a GPU node
FOR_GPU=1 training/prepare.sh
sbatch training/slurm/train.sbatch     # resubmit to continue after a time limit
```

| Script | Purpose |
|---|---|
| `run_all.sh` | `prepare.sh` + `train_job.sh` |
| `prepare.sh` | the part without GPU: environment, dataset, checks, encoder weights, subsets |
| `train_job.sh` | the GPU part: preflight, (resumable) training, evaluation, ONNX export |
| `slurm/train.sbatch` | `train_job.sh` as a Slurm job (1 GPU, 8 CPUs, 4 h, default memory, partition gpu_h100; adapt partition/account) |
| `setup_env.sh` | `.venv-train` with CUDA PyTorch + `pip install -e .[train]` |
| `download_dataset.sh` | Zenodo 6724065 → `data/dataset.pkl` (10 GB, MD5-checked, resumable) |
| `inspect_dataset.py` | shapes, dB ranges, RFI fraction |
| `train.py` | training (thesis recipe); `--help` for all options |
| `evaluate.py` | AUROC/AUPRC/F1 on val/test halves, example PNGs |
| `export_onnx.py` | ONNX export + onnxruntime parity check |
| `make_subsets.py` | calibration subset (for compiling) and replay subset (for the demo) |
| `dataset.py`, `model.py` | shared code |
| `lazy_pickle.py` | memory-maps the arrays inside the dataset pickle, so training needs only a few GB of RAM (`--in-memory` to load it all instead) |
