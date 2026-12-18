#!/usr/bin/env python3
"""Quantise (int8) and compile the ONNX model for the Axelera Metis AIPU.

From ``compile_mobilenet_v2_to_axelera.py`` in the thesis code. Must run inside
an environment with the Voyager SDK compiler (``from axelera import compiler``),
of the **same Voyager version as the runtime on the board**. Use
``compile/compile.sh``, which sets that up.

Calibration uses ``calib_subset.npz`` (written by ``training/make_subsets.py``):
spectrograms already normalised to [-1, 1], so the 10 GB dataset is not needed here.

Example::

    python compile/compile.py --onnx models/mobilenet_final.onnx \\
        --calib models/calib_subset.npz --out models/rfi_unet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CalibDataset(Dataset):
    def __init__(self, x: np.ndarray):
        self.x = x

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i].astype(np.float32))  # (512, 512)


def transform(batch: torch.Tensor) -> np.ndarray:
    """DataLoader batch (1, 512, 512) -> model input (1, 1, 512, 512) float32."""
    return np.asarray(batch, dtype=np.float32).reshape(1, 1, 512, 512)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, default=Path("models/mobilenet_final.onnx"))
    ap.add_argument("--calib", type=Path, default=Path("models/calib_subset.npz"))
    ap.add_argument("--out", type=Path, default=Path("models/rfi_unet"))
    ap.add_argument("--num-calib", type=int, default=200, help="calibration samples to use")
    ap.add_argument("--aipu-cores", type=int, default=1, help="AIPU cores per model instance")
    ap.add_argument("--resources", type=float, default=0.25,
                    help="fraction of AIPU resources (thesis: 0.25 with 1 core)")
    a = ap.parse_args()

    from axelera import compiler
    from axelera.compiler import CompilerConfig

    x = np.load(a.calib)["x"][: a.num_calib]
    print(f"calibration samples: {x.shape}, range [{x.min():.2f}, {x.max():.2f}]")
    loader = DataLoader(CalibDataset(x), batch_size=1, shuffle=False)
    config = CompilerConfig(aipu_cores_used=a.aipu_cores, resources_used=a.resources)

    print("Quantising...", flush=True)
    quantized = compiler.quantize(model=str(a.onnx), calibration_dataset=loader, config=config,
                                  transform_fn=transform)
    print("Compiling...", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    compiler.compile(quantized, config, a.out)
    model_json = next(a.out.rglob("model.json"), None)
    print(f"Done: {model_json or a.out}")
    print("Copy this directory to the board (deploy/deploy.sh does that).")


if __name__ == "__main__":
    main()
