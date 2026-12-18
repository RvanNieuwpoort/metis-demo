"""training/lazy_pickle.py: memory-mapped unpickling of the dataset (numpy only, no torch)."""

import pickle
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
import lazy_pickle as lp  # noqa: E402

rng = np.random.default_rng(0)
X = rng.random((12, 256, 256, 1), dtype=np.float32)
Y = rng.random((12, 256, 256, 1)) > 0.9
F = np.asfortranarray(rng.random((300, 700)))


def dump(tmp_path, obj, protocol):
    p = tmp_path / f"d{protocol}.pkl"
    with open(p, "wb") as f:
        pickle.dump(obj, f, protocol=protocol)
    return p


@pytest.mark.parametrize("protocol", [3, 4, 5])
def test_arrays_are_mapped_and_equal(tmp_path, protocol):
    p = dump(tmp_path, (X, Y, [X[:2], F], np.arange(5), {"f": F}), protocol)
    tracemalloc.start()
    x, y, (x2, f), small, d = lp.load(p, min_mapped_bytes=64 * 1024)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 0.5e6, f"loading read the data ({peak / 1e6:.1f} MB)"
    assert isinstance(x, lp.MappedArray) and isinstance(y, lp.MappedArray)
    assert x.shape == X.shape and y.dtype == bool and len(x) == 12
    assert np.array_equal(x[3], X[3]) and np.array_equal(y[[1, 5]], Y[[1, 5]])
    assert np.array_equal(np.asarray(x), X) and np.array_equal(np.asarray(f), F)
    assert np.array_equal(np.asarray(x2), X[:2]) and np.array_equal(np.asarray(d["f"]), F)
    assert isinstance(small, np.ndarray) and np.array_equal(small, np.arange(5))
    assert sum(1 for _ in x) == 12


def test_mapped_array_pickles_as_reference(tmp_path):
    x = lp.load(dump(tmp_path, (X,), 4))[0]
    _ = x[0]  # open the map
    blob = pickle.dumps(x)
    assert len(blob) < 1000
    assert np.array_equal(pickle.loads(blob)[7], X[7])


def test_protocol2_is_refused(tmp_path):
    with pytest.raises(lp.LazyLoadError, match="--in-memory"):
        lp.load(dump(tmp_path, (X,), 2))


def test_non_numpy_objects_are_refused(tmp_path):
    with pytest.raises(lp.LazyLoadError, match="unexpected object"):
        lp.load(dump(tmp_path, (X, Path("x")), 4))


def test_truncated_file_is_detected(tmp_path):
    p = dump(tmp_path, (X,), 4)
    p.write_bytes(p.read_bytes()[: 1000])
    with pytest.raises(Exception):
        np.asarray(lp.load(p)[0])
