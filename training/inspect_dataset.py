#!/usr/bin/env python3
"""Check the dataset pickle before spending hours on training.

Checks free RAM against the file size, loads the pickle, prints the structure,
shapes, dtypes, value ranges and the fraction of RFI pixels, and fails early
if it is not ``(X_train, y_train, X_test, y_test)`` with 512x512 images.

Example::

    python training/inspect_dataset.py --data data/dataset.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from dataset import DEFAULT_DATASET, load_dataset


def mem_available() -> int | None:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--skip-ram-check", action="store_true")
    ap.add_argument("--in-memory", action="store_true",
                    help="check loading everything into RAM (the default memory-maps the arrays)")
    a = ap.parse_args()

    size = a.data.stat().st_size
    avail = mem_available()
    print(f"{a.data}: {size / 1e9:.2f} GB; available RAM: "
          f"{avail / 1e9:.1f} GB" if avail else f"{a.data}: {size / 1e9:.2f} GB")
    # unpickling needs the arrays (~file size) plus DataLoader workers share them copy-on-write
    if a.in_memory and avail and not a.skip_ram_check and avail < 1.3 * size:
        sys.exit(f"not enough free RAM: need ~{1.3 * size / 1e9:.0f} GB to load the dataset "
                 "(use --skip-ram-check to try anyway, or leave out --in-memory)")

    data = load_dataset(a.data, in_memory=a.in_memory)
    names = ("X_train", "y_train", "X_test", "y_test")
    for n, arr in zip(names, data):
        print(f"{n:8s} shape {arr.shape} dtype {arr.dtype}", end="")
        if n.startswith("X"):
            sample = arr[: min(len(arr), 50)].astype(np.float64)
            db = 10 * np.log10(sample + 1e-8)
            print(f"  power min {sample.min():.3g} max {sample.max():.3g}; dB p1 "
                  f"{np.percentile(db, 1):.1f} p50 {np.percentile(db, 50):.1f} p99 "
                  f"{np.percentile(db, 99):.1f} (model window 43..90)")
        else:
            sample = np.asarray(arr[: min(len(arr), 50)], bool)
            print(f"  RFI fraction {sample.mean() * 100:.2f}% (first {len(sample)})")
        if arr.shape[1:3] != (512, 512):
            sys.exit(f"{n}: expected 512x512 images, got {arr.shape}")
    if len(data[0]) != len(data[1]) or len(data[2]) != len(data[3]):
        sys.exit("X/y length mismatch")
    print("dataset OK")


if __name__ == "__main__":
    main()
