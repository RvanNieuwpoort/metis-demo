#!/usr/bin/env python3
"""Export a checkpoint to ONNX for the Voyager compiler, and check it against PyTorch.

From ``mobilenet_v2_onnx_export.py`` in the thesis code: fixed input
(1, 1, 512, 512) float32 named "input", output (1, 1, 512, 512) logits named
"output", opset 17, legacy TorchScript exporter.

Example::

    python training/export_onnx.py --checkpoint checkpoints/best.pth --out artifacts/mobilenet_final.onnx
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import _env  # noqa: F401,I001  (clear message when PyTorch is missing)
import numpy as np
import torch

from model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best.pth"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/mobilenet_final.onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tolerance", type=float, default=1e-3, help="max abs logit difference")
    a = ap.parse_args()

    model = load_checkpoint(a.checkpoint, map_location="cpu")
    dummy = torch.randn(1, 1, 512, 512)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    export_kw = dict(export_params=True, opset_version=a.opset, do_constant_folding=True,
                     input_names=["input"], output_names=["output"])
    try:
        # The legacy exporter is chosen on purpose: its graph is the one the Voyager compiler was
        # tested with in the thesis. Newer PyTorch warns that it is deprecated; that is expected.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*legacy TorchScript")
            torch.onnx.export(model, dummy, str(a.out), dynamo=False, **export_kw)
    except TypeError:  # torch < 2.5 has no 'dynamo' argument
        torch.onnx.export(model, dummy, str(a.out), **export_kw)
    print(f"exported {a.out}")

    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(str(a.out))
    so = ort.SessionOptions()
    # An explicit thread count stops onnxruntime from pinning threads to CPUs it may not use
    # (e.g. in a Slurm job), which logs "pthread_setaffinity_np failed" errors.
    so.intra_op_num_threads = len(os.sched_getaffinity(0))
    sess = ort.InferenceSession(str(a.out), so, providers=["CPUExecutionProvider"])
    x = np.clip(np.random.default_rng(0).normal(-0.6, 0.3, (1, 1, 512, 512)), -1, 1).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = sess.run(None, {"input": x})[0]
    diff = float(np.abs(ref - got).max())
    agree = float(((ref > 0) == (got > 0)).mean())
    print(f"onnxruntime vs torch: max |diff| {diff:.2e}, mask agreement {100 * agree:.3f}%")
    if diff > a.tolerance:
        raise SystemExit(f"ONNX output differs from PyTorch by {diff} > {a.tolerance}")


if __name__ == "__main__":
    main()
