"""Signal processing: PSD estimation, DC-spike removal, sweep stitching and level control.

See docs/dev/signal-processing.md for the derivations and parameter choices.
"""

from __future__ import annotations

import numpy as np

from .preprocess import EPS, LOFAR_NOISE_FLOOR_DB

#: Sample-rate normalisation used by ``matplotlib.mlab.psd`` when no ``Fs`` is
#: given. The thesis computed RTL PSDs with ``mlab.psd(samples, NFFT=512)``
#: (i.e. Fs=2), and its ``RTL_LOFAR_DB_OFFSET`` (112 dB) is calibrated for that
#: scaling, so we keep it to stay compatible.
PSD_FS = 2.0

_window_cache: dict[int, tuple[np.ndarray, float]] = {}


def _hann(nfft: int) -> tuple[np.ndarray, float]:
    w = _window_cache.get(nfft)
    if w is None:
        win = np.hanning(nfft).astype(np.float32)
        w = (win, float((win**2).sum()))
        _window_cache[nfft] = w
    return w


def psd(samples: np.ndarray, nfft: int) -> np.ndarray:
    """Welch PSD of complex IQ samples, frequency-ordered from -fs/2 to +fs/2.

    Numerically equivalent to ``matplotlib.mlab.psd(samples, NFFT=nfft)`` (Hann
    window, no overlap, two-sided, scale_by_freq, Fs=2) without the matplotlib
    dependency. Trailing samples that do not fill a whole segment are dropped.

    Returns float32 linear power, shape (nfft,).
    """
    x = np.asarray(samples)
    nseg = len(x) // nfft
    if nseg == 0:
        raise ValueError(f"need at least {nfft} samples, got {len(x)}")
    win, wpow = _hann(nfft)
    segs = x[: nseg * nfft].reshape(nseg, nfft) * win
    spec = np.fft.fft(segs, axis=1)
    p = (spec.real**2 + spec.imag**2).mean(axis=0) / (wpow * PSD_FS)
    return np.fft.fftshift(p).astype(np.float32)


def psd_rows(samples: np.ndarray, nfft: int, avg: int) -> np.ndarray:
    """Split a block of IQ samples into consecutive rows of ``avg`` averaged FFT frames.

    Returns float32 array (n_rows, nfft), n_rows = len(samples) // (nfft*avg).
    """
    x = np.asarray(samples)
    per_row = nfft * avg
    n_rows = len(x) // per_row
    if n_rows == 0:
        return np.zeros((0, nfft), np.float32)
    win, wpow = _hann(nfft)
    segs = x[: n_rows * per_row].reshape(n_rows, avg, nfft) * win
    spec = np.fft.fft(segs, axis=2)
    p = (spec.real**2 + spec.imag**2).mean(axis=1) / (wpow * PSD_FS)
    return np.fft.fftshift(p, axes=1).astype(np.float32)


def fix_dc(power: np.ndarray, width: int = 1) -> np.ndarray:
    """Replace the centre (DC) bin(s) by the mean of their neighbours, in place.

    Zero-IF tuners such as the RTL-SDR show a spike at the tuned frequency that
    is an artefact, not RFI. Works on (nfft,) or (rows, nfft).
    """
    n = power.shape[-1]
    c = n // 2
    lo, hi = c - width, c + width + 1
    left = power[..., max(lo - 2, 0):lo]
    right = power[..., hi:hi + 2]
    fill = np.concatenate([left, right], axis=-1).mean(axis=-1, keepdims=True)
    power[..., lo:hi] = fill
    return power


def hop_centers(start_hz: float, stop_hz: float, sample_rate: float, keep: float) -> np.ndarray:
    """Centre frequencies so that the kept central parts of the hops tile [start, stop]."""
    step = sample_rate * keep
    n = int(np.ceil((stop_hz - start_hz) / step))
    return start_hz + step / 2 + step * np.arange(n)


def stitch_sweep(
    hops: list[tuple[float, np.ndarray]],
    sample_rate: float,
    keep: float,
    start_hz: float,
    stop_hz: float,
    nbins: int,
    how: str = "max",
) -> np.ndarray:
    """Combine per-hop PSDs into one row of ``nbins`` channels covering [start, stop).

    Each hop is a (centre_hz, psd) pair with psd frequency-ordered (-fs/2..fs/2).
    Only the central ``keep`` fraction of each hop is used. Fine channels are
    then rebinned into ``nbins`` output channels, either by ``max`` (default:
    a narrow carrier stays as bright as it is instead of being diluted by the
    ~90 noise channels around it) or ``mean`` (preserves noise statistics).

    Returns float32 linear power, shape (nbins,).
    """
    freqs, powers = [], []
    for fc, p in hops:
        n = len(p)
        f = fc + (np.arange(n) - n / 2) * (sample_rate / n)
        sel = np.abs(f - fc) <= keep * sample_rate / 2
        freqs.append(f[sel])
        powers.append(p[sel])
    f = np.concatenate(freqs)
    p = np.concatenate(powers).astype(np.float64)
    step = (stop_hz - start_hz) / nbins
    idx = np.floor((f - start_hz) / step).astype(np.int64)
    ok = (idx >= 0) & (idx < nbins)
    idx, p = idx[ok], p[ok]

    count = np.bincount(idx, minlength=nbins)
    if how == "max":
        out = np.full(nbins, -np.inf)
        np.maximum.at(out, idx, p)
    elif how == "mean":
        out = np.bincount(idx, weights=p, minlength=nbins) / np.maximum(count, 1)
    else:
        raise ValueError(f"unknown rebin method {how!r}")

    empty = count == 0
    if empty.any() and (~empty).any():
        x = np.arange(nbins)
        out[empty] = np.interp(x[empty], x[~empty], out[~empty])
    elif empty.all():
        out[:] = EPS
    return out.astype(np.float32)


class LevelControl:
    """dB offset for one mode, optionally adapted so the noise floor sits at a target level.

    The noise floor is estimated as the median of each row (RFI occupies a
    minority of channels), and smoothed with an exponential moving average so
    the offset does not jump with individual bursts.
    """

    def __init__(self, db_offset: float, auto_level: bool = False,
                 auto_target_db: float = LOFAR_NOISE_FLOOR_DB, alpha: float = 0.05):
        self.db_offset = float(db_offset)
        self.auto_level = bool(auto_level)
        self.auto_target_db = float(auto_target_db)
        self.alpha = alpha
        self._floor: float | None = None

    def update(self, db_offset=None, auto_level=None, auto_target_db=None) -> None:
        if db_offset is not None:
            self.db_offset = float(db_offset)
        if auto_level is not None:
            self.auto_level = bool(auto_level)
        if auto_target_db is not None:
            self.auto_target_db = float(auto_target_db)

    def reset(self) -> None:
        self._floor = None

    def apply(self, raw_db: np.ndarray) -> np.ndarray:
        """raw dB rows (n, nfft) -> model-domain dB rows."""
        if self.auto_level and raw_db.size:
            floor = float(np.median(raw_db))
            # first rows / big jumps (retune, gain change): snap instead of slowly converging
            if self._floor is None or abs(floor - self._floor) > 10:
                self._floor = floor
            else:
                self._floor += self.alpha * (floor - self._floor)
            self.db_offset = self.auto_target_db - self._floor
        return (raw_db + self.db_offset).astype(np.float32)
