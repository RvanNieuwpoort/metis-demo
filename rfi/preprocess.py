"""Input preprocessing shared by training (``training/``) and inference (``rfi/``).

Originally ``RFI_Dataset.py`` and ``data_gen.py`` from the thesis code
(https://gitlab.com/nboom/bachelor-thesis, MIT, Nick Boom). This module is
numpy-only so the board does not need torch.

The model input is a 512x512 single-channel time-frequency image::

    power --10*log10--> dB --clip[43, 90]--> [0, 1] --*2-1--> [-1, 1]

The 43-90 dB window covers >99% of the LOFAR training data (see the thesis).
RTL-SDR power levels are far lower than LOFAR's, so RTL rows get an additive dB
offset (``RTL_LOFAR_DB_OFFSET``) before this mapping -- see
docs/dev/signal-processing.md.
"""

from __future__ import annotations

import numpy as np

SPECTROGRAM_SIZE = 512

# dB window of the model input (thesis: "covers > 99% of all data")
MIN_INPUT_DB = 43.0
MAX_INPUT_DB = 90.0

# int8 range of the AIPU input tensor
INT8_MIN = -128
INT8_MAX = 127

# Input quantisation of the thesis' compiled model (extracted with axmodeltool).
# Used for quantisation-aware training (fake quant) and as a *fallback* only:
# at runtime the real values are read from the compiled model.
THESIS_QUANT_SCALE = 0.007542249280959368
THESIS_QUANT_ZERO = 5

# RTL-SDR dB levels are much lower than LOFAR's; this brings them into range
# (thesis value for an RTL-SDR at gain 10 dB, PSD as in matplotlib.mlab.psd).
RTL_LOFAR_DB_OFFSET = 112.0

# Typical noise floor of the LOFAR training data: the median of the RFI-free pixels of the test
# split is 60.8 dB. Auto-level puts the receiver's noise floor here. Much lower floors (e.g. 52 dB
# with the smooth noise of heavily averaged RTL rows) look unlike anything in training, and the
# model then flags large parts of the background.
LOFAR_NOISE_FLOOR_DB = 61.0

EPS = 1e-8


def power_to_db(power: np.ndarray) -> np.ndarray:
    """Linear power -> dB, as in the thesis (``10*log10(p + 1e-8)``)."""
    return (10.0 * np.log10(np.asarray(power, dtype=np.float32) + EPS)).astype(np.float32)


def normalize_db(db: np.ndarray) -> np.ndarray:
    """dB -> model input in [-1, 1] (clip to [MIN_INPUT_DB, MAX_INPUT_DB], scale)."""
    x = np.clip(np.asarray(db, dtype=np.float32), MIN_INPUT_DB, MAX_INPUT_DB)
    x = (x - MIN_INPUT_DB) / (MAX_INPUT_DB - MIN_INPUT_DB)
    return (x * 2.0 - 1.0).astype(np.float32)


def normalize_power(power: np.ndarray) -> np.ndarray:
    """Linear power -> model input in [-1, 1]."""
    return normalize_db(power_to_db(power))


def db_to_display(db: np.ndarray) -> np.ndarray:
    """dB -> uint8 0..255 over the model's dB window (what you see is what the model sees)."""
    x = (np.clip(db, MIN_INPUT_DB, MAX_INPUT_DB) - MIN_INPUT_DB) / (MAX_INPUT_DB - MIN_INPUT_DB)
    return np.round(x * 255.0).astype(np.uint8)


def quantize(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Affine int8 quantisation ``q = clip(round(x/scale + zp), -128, 127)``."""
    q = np.round(np.asarray(x, dtype=np.float32) / scale + zero_point)
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Inverse of :func:`quantize`: ``x = (q - zp) * scale``."""
    return ((np.asarray(q, dtype=np.float32) - zero_point) * scale).astype(np.float32)


def fake_quantize(x: np.ndarray, scale: float = THESIS_QUANT_SCALE,
                  zero_point: int = THESIS_QUANT_ZERO) -> np.ndarray:
    """Quantise then dequantise (numpy twin of ``torch.fake_quantize_per_tensor_affine``)."""
    return dequantize(quantize(x, scale, zero_point), scale, zero_point)


def logit(p: float) -> float:
    """Probability threshold -> logit threshold (0.5 -> 0.0)."""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return float(np.log(p / (1.0 - p)))
