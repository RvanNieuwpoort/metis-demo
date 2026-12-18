# Training kit

Trains the U-Net/MobileNetV2 RFI segmentation model on the LOFAR dataset, on any Linux machine
with an NVIDIA GPU. Full guide: [docs/user/02-training.md](../docs/user/02-training.md).
Model details: [docs/dev/model.md](../docs/dev/model.md).

```bash
git clone <this repo> rfi-demo && cd rfi-demo
training/run_all.sh            # BATCH=24 for GPUs with less than ~40 GB
# -> artifacts/: mobilenet_final.onnx, calib_subset.npz, replay_test.npz, metrics.json, examples/
```

| Script | Purpose |
|---|---|
| `setup_env.sh` | `.venv-train` with CUDA PyTorch + `pip install -e .[train]` |
| `download_dataset.sh` | Zenodo 6724065 → `data/dataset.pkl` (10 GB, MD5-checked, resumable) |
| `inspect_dataset.py` | shapes, dB ranges, RFI fraction |
| `train.py` | training (thesis recipe); `--help` for all options |
| `evaluate.py` | AUROC/AUPRC/F1 on val/test halves, example PNGs |
| `export_onnx.py` | ONNX export + onnxruntime parity check |
| `make_subsets.py` | calibration subset (for compiling) and replay subset (for the demo) |
| `dataset.py`, `model.py` | shared code |
| `lazy_pickle.py` | memory-maps the arrays inside the dataset pickle, so training needs only a few GB of RAM (`--in-memory` to load it all instead) |
