"""LOFAR RFI dataset loading and the torch Dataset used for training/evaluation.

From ``RFI_Dataset.py`` in the thesis code (https://gitlab.com/nboom/bachelor-thesis).
The maths of the preprocessing lives in ``rfi/preprocess.py`` (numpy, shared
with the board); this file is the torch twin of it.

Dataset: ``LOFAR_Full_RFI_dataset.pkl`` from Zenodo record 6724065
(Mesarcik, Boonstra, van Nieuwpoort & Ranguelova 2022, CC BY 4.0), a pickled
tuple ``(X_train, y_train, X_test, y_test)`` with X float power
(N, 512, 512, 1) and y boolean masks (N, 512, 512, 1). Training masks are
AOFlagger output, test masks are expert hand labels.

Loading (:func:`load_dataset`): by default the arrays are **memory-mapped**
straight from the pickle (``lazy_pickle``), so training needs only a few GB of
RAM instead of ~13 GB; samples are read from disk as the DataLoader asks for
them. ``in_memory=True`` is the thesis behaviour (``pickle.load`` everything).
Splits and ``--limit`` are index views (:class:`IndexView`), so no data is copied.
"""

from __future__ import annotations

import pickle
import sys
from collections.abc import Sequence
from pathlib import Path

import _env  # noqa: F401,I001  (clear message when PyTorch is missing)
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root -> import rfi
import lazy_pickle  # noqa: E402  (training/ is on sys.path when the scripts run)
from rfi.preprocess import (  # noqa: E402
    INT8_MAX,
    INT8_MIN,
    MAX_INPUT_DB,
    MIN_INPUT_DB,
    THESIS_QUANT_SCALE,
    THESIS_QUANT_ZERO,
)

DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "data" / "dataset.pkl"


class RFIDataset(Dataset):
    """(power HxWx1, mask HxWx1) -> (x float32 1xHxW in [-1, 1], y long HxW).

    With ``fake_quant`` the input is passed through the int8 quantisation of
    the compiled model's input (quantisation-aware training), using the thesis'
    scale/zero point unless others are given.
    """

    def __init__(self, x_data, y_data, fake_quant: bool = False,
                 quant_scale: float = THESIS_QUANT_SCALE, quant_zero: int = THESIS_QUANT_ZERO):
        self.x = x_data
        self.y = y_data
        self.fake_quant = fake_quant
        self.quant_scale = quant_scale
        self.quant_zero = quant_zero

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx):
        x = torch.tensor(np.asarray(self.x[idx]), dtype=torch.float32)
        y = torch.tensor(np.asarray(self.y[idx], dtype=np.int64), dtype=torch.long)
        x = 10 * torch.log10(x + 1e-8)                      # power -> dB
        x = torch.clip(x, MIN_INPUT_DB, MAX_INPUT_DB)       # 43..90 dB window
        x = (x - MIN_INPUT_DB) / (MAX_INPUT_DB - MIN_INPUT_DB)
        x = x * 2 - 1.0                                     # -> [-1, 1]
        if x.ndim == 3:
            x = x.permute(2, 0, 1)                          # (H, W, 1) -> (1, H, W)
        else:
            x = x.unsqueeze(0)
        if self.fake_quant:
            x = torch.fake_quantize_per_tensor_affine(x, self.quant_scale, self.quant_zero,
                                                      INT8_MIN, INT8_MAX)
        if y.ndim == 3:
            y = y.squeeze(-1)
        return x, y


class IndexView(Sequence):
    """Rows ``indices`` of ``base`` without copying them (picklable: DataLoader workers get the
    indices and, for memory-mapped data, only a file reference)."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return IndexView(self.base, self.indices[i])
        return self.base[int(self.indices[i])]

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self),) + tuple(self.base.shape[1:])

    @property
    def dtype(self):
        return self.base.dtype


def head(arr, n: int) -> IndexView:
    """The first ``n`` rows of ``arr`` as a view (``--limit``)."""
    return IndexView(arr, np.arange(min(n, len(arr))))


def load_dataset(path: Path = DEFAULT_DATASET, in_memory: bool = False):
    """``(X_train, y_train, X_test, y_test)``, memory-mapped (default) or fully in RAM."""
    if in_memory:
        return load_pickle(path)
    try:
        data = lazy_pickle.load(path)
    except lazy_pickle.LazyLoadError as e:
        raise SystemExit(f"{path}: cannot memory-map this dataset ({e})") from None
    if not (isinstance(data, (tuple, list)) and len(data) == 4):
        raise ValueError(f"{path}: expected a 4-tuple (X_train, y_train, X_test, y_test)")
    print(f"{path}: memory-mapped, {sum(getattr(a, 'nbytes', 0) for a in data) / 1e9:.2f} GB "
          "on disk, read on demand", flush=True)
    return data


def load_pickle(path: Path = DEFAULT_DATASET):
    """Load ``(X_train, y_train, X_test, y_test)`` fully into RAM. Only load pickles you trust."""
    print(f"Loading {path} (this takes a while and ~10+ GB of RAM)...", flush=True)
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not (isinstance(data, (tuple, list)) and len(data) == 4):
        raise ValueError(f"{path}: expected a 4-tuple (X_train, y_train, X_test, y_test)")
    return data


def split_test(x_test, y_test):
    """Thesis split of the hand-labelled test set into validation and test halves (seed 42).

    Splits indices, not arrays: the same halves as ``train_test_split(x_test, y_test, ...)`` in
    the thesis, without copying the data.
    """
    i_val, i_te = train_test_split(np.arange(len(x_test)), test_size=0.5, random_state=42,
                                   shuffle=True)
    return ((IndexView(x_test, i_val), IndexView(y_test, i_val)),
            (IndexView(x_test, i_te), IndexView(y_test, i_te)))
