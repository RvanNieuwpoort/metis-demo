#!/usr/bin/env python3
"""Write the small files the rest of the project needs, so the 10 GB pickle stays on the GPU machine.

- ``calib_subset.npz``: ``x`` float16 (N, 512, 512), N random training spectrograms,
  already normalised to the model input range [-1, 1]. Used by ``compile/compile.py``
  to calibrate int8 quantisation.
- ``replay_test.npz``: ``db`` float16 (M, 512, 512) in dB and ``mask`` uint8, the
  hand-labelled LOFAR test spectrograms. Used by the demo's "replay" source and
  by ``python -m rfi.segmenter`` to compare back-ends.

Example::

    python training/make_subsets.py --out artifacts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from dataset import DEFAULT_DATASET, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rfi.preprocess import normalize_power, power_to_db  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--in-memory", action="store_true", help="load the whole dataset into RAM")
    a = ap.parse_args()

    x_train, _, x_test, y_test = load_dataset(a.data, in_memory=a.in_memory)
    a.out.mkdir(parents=True, exist_ok=True)

    idx = np.sort(np.random.default_rng(a.seed).choice(len(x_train), min(a.n_calib, len(x_train)),
                                                       replace=False))
    calib = np.stack([normalize_power(np.asarray(x_train[i])[..., 0]) for i in idx]).astype(np.float16)
    np.savez_compressed(a.out / "calib_subset.npz", x=calib, idx=idx)
    print(f"calib_subset.npz: {calib.shape}")

    db = np.stack([power_to_db(np.asarray(x)[..., 0]) for x in x_test]).astype(np.float16)
    mask = np.stack([np.asarray(y)[..., 0] for y in y_test]).astype(np.uint8)
    np.savez_compressed(a.out / "replay_test.npz", db=db, mask=mask)
    print(f"replay_test.npz: {db.shape}, RFI {100 * mask.mean():.1f}%")


if __name__ == "__main__":
    main()
