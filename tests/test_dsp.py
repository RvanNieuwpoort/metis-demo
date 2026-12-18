import numpy as np
import pytest

from rfi import dsp


def reference_mlab_psd(x, nfft):
    """matplotlib.mlab.psd(x, NFFT=nfft) re-implemented literally (Fs=2, Hann, no overlap)."""
    win = np.hanning(nfft)
    segs = [x[i:i + nfft] for i in range(0, len(x) - nfft + 1, nfft)]
    p = np.mean([np.abs(np.fft.fft(win * s)) ** 2 for s in segs], axis=0)
    p /= (win ** 2).sum() * 2.0
    return np.fft.fftshift(p)


def test_psd_matches_mlab_definition():
    rng = np.random.default_rng(0)
    x = (rng.normal(size=8192) + 1j * rng.normal(size=8192)).astype(np.complex64)
    np.testing.assert_allclose(dsp.psd(x, 512), reference_mlab_psd(x, 512), rtol=1e-4)


def test_psd_rows_equals_psd_per_row():
    rng = np.random.default_rng(1)
    x = rng.normal(size=512 * 4 * 3) + 1j * rng.normal(size=512 * 4 * 3)
    rows = dsp.psd_rows(x, 512, 4)
    assert rows.shape == (3, 512)
    for r in range(3):
        np.testing.assert_allclose(rows[r], dsp.psd(x[r * 2048:(r + 1) * 2048], 512), rtol=1e-4)


def test_tone_lands_in_right_bin():
    fs, n = 2.4e6, 512
    f = 300e3
    t = np.arange(n * 8) / fs
    p = dsp.psd(np.exp(2j * np.pi * f * t), n)
    assert np.argmax(p) == n // 2 + round(f / (fs / n))


def test_fix_dc():
    p = np.ones(512, np.float32)
    p[256] = 1000
    dsp.fix_dc(p)
    assert p[256] == pytest.approx(1.0)


def test_hop_centers_cover_band():
    c = dsp.hop_centers(24e6, 240e6, 2.4e6, 0.75)
    step = 1.8e6
    assert c[0] - step / 2 == pytest.approx(24e6)
    assert c[-1] + step / 2 >= 240e6
    assert np.allclose(np.diff(c), step)


def test_stitch_sweep_max_keeps_narrow_carrier():
    fs, n, keep = 2.4e6, 512, 0.75
    centers = dsp.hop_centers(24e6, 240e6, fs, keep)
    hops = []
    for fc in centers:
        p = np.ones(n, np.float32)
        f = fc + (np.arange(n) - n / 2) * fs / n
        p[np.argmin(np.abs(f - 100.003e6))] = 1000.0 if abs(fc - 100e6) < fs * keep / 2 else 1.0
        hops.append((fc, p))
    out_max = dsp.stitch_sweep(hops, fs, keep, 24e6, 240e6, 512, "max")
    out_mean = dsp.stitch_sweep(hops, fs, keep, 24e6, 240e6, 512, "mean")
    b = int((100.003e6 - 24e6) // ((240e6 - 24e6) / 512))
    assert out_max[b] == pytest.approx(1000.0)
    assert out_mean[b] < 50  # diluted by ~90 noise channels
    assert np.all(np.isfinite(out_max)) and out_max.shape == (512,)


def test_level_control_auto():
    lv = dsp.LevelControl(0.0, auto_level=True, auto_target_db=55.0)
    out = lv.apply(np.full((4, 512), -60.0, np.float32))
    assert np.median(out) == pytest.approx(55.0)
    lv.update(auto_level=False, db_offset=10)
    assert np.median(lv.apply(np.zeros((1, 512)))) == pytest.approx(10.0)
