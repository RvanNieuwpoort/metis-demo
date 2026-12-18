# models/

Model files are not stored in git. Expected contents:

| File | From | Used by |
|---|---|---|
| `mobilenet_final.onnx` | `training/run_all.sh` (artifacts/) | `compile/compile.sh`; `--device cpu` (CNN on a CPU) |
| `calib_subset.npz` | `training/run_all.sh` | `compile/compile.sh` |
| `replay_test.npz` | `training/run_all.sh` | `--source replay`; `python -m rfi.segmenter` |
| `rfi_unet/model.json` + binaries | `compile/compile.sh` | `--device metis` (on the board) |

See [docs/user/02-training.md](../docs/user/02-training.md) and
[docs/user/03-compiling.md](../docs/user/03-compiling.md).
