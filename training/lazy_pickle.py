"""Open a pickle of numpy arrays *without loading the array data*: memory-mapped arrays.

The LOFAR dataset is a ~10 GB pickle of ``(X_train, y_train, X_test, y_test)``. A
normal ``pickle.load`` needs all of it in RAM, plus copies in DataLoader workers.
In pickle protocols 3-5, numpy stores each array as one contiguous block of raw
bytes in the file (BINBYTES / BINBYTES8 / BYTEARRAY8 opcodes). This module walks
the pickle with Python's pure-Python unpickler, and instead of reading those blocks
it records their file offset and skips them. Each array becomes a
:class:`MappedArray`: a read-only ``np.memmap`` onto the pickle file itself.

- no conversion step and no extra disk space; works on the original download;
- RAM use is a few MB plus whatever the OS page cache keeps (reclaimable);
- :class:`MappedArray` pickles as (path, offset, shape, dtype) only, so DataLoader
  workers -- also with the ``spawn``/``forkserver`` start methods -- re-open the map
  instead of receiving a copy of the data.

Only classes from ``numpy`` are allowed in the pickle (anything else raises
:class:`LazyLoadError`), so this is also stricter than plain ``pickle.load``.
Protocol 0-2 pickles store array bytes as latin-1 *text*, which cannot be mapped;
they raise :class:`LazyLoadError` too (use ``--in-memory`` for those).
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from struct import unpack

import numpy as np

#: raw-bytes blocks at least this large are mapped instead of read
MIN_MAPPED_BYTES = 1 << 20

_RECONSTRUCT = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct")}
_FROMBUFFER = {("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer")}


class LazyLoadError(Exception):
    """The pickle cannot be memory-mapped (format or content not supported)."""


class MappedArray:
    """Read-only, lazily opened memory map of one array stored inside a file.

    Behaves like a read-only ndarray for indexing (``a[i]``, ``a[2:5]``, ``a[[1, 7]]``),
    ``len``, ``shape``, ``dtype``, iteration and ``np.asarray`` (the latter loads it all).
    """

    def __init__(self, path: str | Path, offset: int, shape: tuple[int, ...], dtype,
                 order: str = "C"):
        self.path = str(path)
        self.offset = int(offset)
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.order = order
        self._map: np.memmap | None = None

    @property
    def map(self) -> np.ndarray:
        if self._map is None:
            if self.nbytes == 0:
                self._map = np.empty(self.shape, self.dtype, order=self.order)
            else:
                self._map = np.memmap(self.path, dtype=self.dtype, mode="r", offset=self.offset,
                                      shape=self.shape, order=self.order)
        return self._map

    # pickle as a reference, never as data (DataLoader workers re-open the map)
    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_map"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._map = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx):
        return np.asarray(self.map[idx])  # a view for int/slice, a copy for fancy indexing

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __array__(self, dtype=None, copy=None):
        a = np.array(self.map) if copy else np.asarray(self.map)
        return a if dtype is None else a.astype(dtype, copy=False)

    def __repr__(self) -> str:
        return (f"MappedArray({Path(self.path).name}@{self.offset}, shape={self.shape}, "
                f"dtype={self.dtype})")


class _Blob:
    """A raw-bytes block left in the file: where it is and how long."""

    def __init__(self, offset: int, length: int):
        self.offset, self.length = offset, length


class _ArrayStub:
    """Stands in for an ndarray during unpickling; resolved to MappedArray/ndarray afterwards."""

    def __init__(self, shape=(0,), dtype=None, order="C", data=None):
        self.shape, self.dtype, self.order, self.data = tuple(shape), dtype, order, data

    def __setstate__(self, state):  # ndarray.__setstate__ format (protocol <= 4)
        if len(state) == 5:
            _version, shape, dtype, is_fortran, data = state
        else:
            shape, dtype, is_fortran, data = state
        if dtype is not None and np.dtype(dtype).hasobject:
            raise LazyLoadError("object arrays cannot be memory-mapped")
        self.shape, self.dtype, self.order, self.data = tuple(shape), dtype, "F" if is_fortran else "C", data


def _reconstruct(_cls, _shape, _typecode):
    return _ArrayStub()


def _frombuffer(buf, dtype, shape, order):
    return _ArrayStub(shape, dtype, order, buf)


class _LazyUnpickler(pickle._Unpickler):  # the pure-Python unpickler: overridable opcodes
    dispatch = dict(pickle._Unpickler.dispatch)

    def __init__(self, f: io.BufferedReader, min_bytes: int):
        super().__init__(f)
        self._f = f
        self._min = min_bytes

    def _in_frame(self) -> bool:
        fr = self._unframer.current_frame
        if fr is None:
            return False
        pos = fr.tell()
        end = fr.seek(0, io.SEEK_END)
        fr.seek(pos)
        return pos < end

    def _raw(self, n: int):
        """Skip a large unframed block (returns a _Blob) or read it normally."""
        if n >= self._min and not self._in_frame():
            self._unframer.current_frame = None
            off = self._f.tell()
            self._f.seek(n, io.SEEK_CUR)
            return _Blob(off, n)
        return self.read(n)

    def load_binbytes(self):
        n, = unpack("<I", self.read(4))
        self.append(self._raw(n))
    dispatch[pickle.BINBYTES[0]] = load_binbytes

    def load_binbytes8(self):
        n, = unpack("<Q", self.read(8))
        self.append(self._raw(n))
    dispatch[pickle.BINBYTES8[0]] = load_binbytes8

    def load_bytearray8(self):
        n, = unpack("<Q", self.read(8))
        b = self._raw(n)
        self.append(b if isinstance(b, _Blob) else bytearray(b))
    dispatch[pickle.BYTEARRAY8[0]] = load_bytearray8

    def load_readonly_buffer(self):
        if not isinstance(self.stack[-1], _Blob):
            super().load_readonly_buffer()
    dispatch[pickle.READONLY_BUFFER[0]] = load_readonly_buffer

    def load_binunicode(self):
        n, = unpack("<I", self.read(4))
        if n >= self._min:
            raise LazyLoadError("array data is stored as text (pickle protocol 0-2); it cannot "
                                "be memory-mapped. Use --in-memory")
        self.append(str(self.read(n), "utf-8", "surrogatepass"))
    dispatch[pickle.BINUNICODE[0]] = load_binunicode

    def find_class(self, module, name):
        if (module, name) in _RECONSTRUCT:
            return _reconstruct
        if (module, name) in _FROMBUFFER:
            return _frombuffer
        if module == "numpy" or module.startswith("numpy."):
            return super().find_class(module, name)
        if (module, name) == ("_codecs", "encode"):
            raise LazyLoadError("array data is stored as text (pickle protocol 0-2); it cannot "
                                "be memory-mapped. Use --in-memory")
        raise LazyLoadError(f"unexpected object {module}.{name} in the pickle; only numpy "
                            "arrays can be memory-mapped. Use --in-memory")


def _resolve(obj, path: str):
    if isinstance(obj, _ArrayStub):
        dtype = np.dtype(obj.dtype)
        if isinstance(obj.data, _Blob):
            expected = int(np.prod(obj.shape)) * dtype.itemsize
            if obj.data.length != expected:
                raise LazyLoadError(f"array of {obj.shape} {dtype} has {obj.data.length} bytes, "
                                    f"expected {expected}")
            return MappedArray(path, obj.data.offset, obj.shape, dtype, obj.order)
        if obj.data is None:  # e.g. a 0-size array
            return np.empty(obj.shape, dtype, order=obj.order)
        if isinstance(obj.data, str):
            raise LazyLoadError("array data stored as text (pickle protocol 0-2); use --in-memory")
        return np.frombuffer(bytes(obj.data), dtype).reshape(obj.shape, order=obj.order).copy()
    if isinstance(obj, tuple):
        return tuple(_resolve(o, path) for o in obj)
    if isinstance(obj, list):
        return [_resolve(o, path) for o in obj]
    if isinstance(obj, dict):
        return {k: _resolve(v, path) for k, v in obj.items()}
    if isinstance(obj, _Blob):
        raise LazyLoadError("large raw bytes that are not an array; use --in-memory")
    return obj


def load(path: str | Path, min_mapped_bytes: int = MIN_MAPPED_BYTES):
    """Unpickle ``path`` with every large numpy array memory-mapped (read-only)."""
    path = Path(path).resolve()
    with open(path, "rb") as f:
        obj = _LazyUnpickler(f, min_mapped_bytes).load()
    return _resolve(obj, str(path))
