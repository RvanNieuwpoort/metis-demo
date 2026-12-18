import numpy as np

from rfi import preprocess as pp


def test_normalize_range():
    db = np.array([0, 43, 66.5, 90, 200], np.float32)
    np.testing.assert_allclose(pp.normalize_db(db), [-1, -1, 0, 1, 1], atol=1e-6)


def test_display_matches_normalize():
    db = np.linspace(30, 100, 50)
    disp = pp.db_to_display(db).astype(float) / 255 * 2 - 1
    np.testing.assert_allclose(disp, pp.normalize_db(db), atol=1 / 255 + 1e-6)


def test_quantize_roundtrip():
    s, z = pp.THESIS_QUANT_SCALE, pp.THESIS_QUANT_ZERO
    lo, hi = (pp.INT8_MIN - z) * s, (pp.INT8_MAX - z) * s  # representable range
    x = np.linspace(-1, 1, 101, dtype=np.float32)
    q = pp.quantize(x, s, z)
    assert q.dtype == np.int8
    back = pp.dequantize(q, s, z)
    inside = (x >= lo) & (x <= hi)
    assert np.abs(back - x)[inside].max() <= s / 2 + 1e-6
    # the thesis calibration saturates above ~0.92 (~87 dB): documented in docs/dev/model.md
    assert hi < 1.0
    np.testing.assert_allclose(back[x > hi], hi, atol=1e-6)


def test_logit():
    assert pp.logit(0.5) == 0.0
    assert pp.logit(0.9) > 0 > pp.logit(0.1)
